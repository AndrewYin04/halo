"""Submit the guard jobs to Hugging Face Jobs: the port of ``modal run modal_jobs/{train,eval,evalsh}.py``.

    export GUARD_HF_STATE_DIR=/path/outside/the/repository        # or --state-dir; job records and the spend log
    python hf_jobs/launch.py smoke --image vllm --run smoke-vllm
    python hf_jobs/launch.py train --method grpo-offline --dataset data/grpo.jsonl --run grpo-a \
        --config configs/offline-grpo-wc-lr4e-5-gptoss20b-lora.yaml --overrides save_steps=208,eval_steps=208
    python hf_jobs/launch.py merge --run grpo-a --base vol:/checkpoints/dpo-r6-ser/merged
    python hf_jobs/launch.py evalarm --run grpo-a --arm vol:/checkpoints/grpo-a/merged \
        --tooleval-items data/tooleval/items.jsonl --probes-items data/tooleval/probes.jsonl
    python hf_jobs/launch.py heldout --run heldout-a --arm base --arm vol:/checkpoints/grpo-a/merged
    python hf_jobs/launch.py general --run general-a --arm vol:/checkpoints/grpo-a/merged --items data/general/items.jsonl
    python hf_jobs/launch.py sample --merged vol:/checkpoints/dpo-r6-ser/merged --plan plan.json --run pilot
    python hf_jobs/launch.py devscreen --merged vol:/checkpoints/dpo-r6-ser/merged \
        --adapter a50=vol:/checkpoints/grpo-a/output/checkpoint-50 --plan dev-plan.json --run dev-a
    python hf_jobs/launch.py devscreen --baseline blend=vol:/checkpoints/blend/merged --plan dev-plan.json \\
        --adapter a50=vol:/checkpoints/blend/merged+vol:/checkpoints/grpo-a/output/checkpoint-50 \\
        --tooleval-items data/tooleval/items.jsonl --general-items data/devgeneral/items.jsonl --run dev-b
    python hf_jobs/launch.py evalsh --models base,vol:/checkpoints/grpo-a/merged --size quick --seeds 13 --run evalsh-a
    python hf_jobs/launch.py finish --run grpo-a          # wait for a --detach job, log the spend, fetch its files
    python hf_jobs/launch.py budget                       # the credit, the meter and what may still be submitted

Every submitting command takes ``--dry-run`` (print the resolved job and the ``hf jobs run`` line, submit
nothing), ``--detach`` (return after the submission), ``--flavor``, ``--timeout`` and ``--run``.

What a submission does, in order: exports the pushed commit with ``git archive`` (``--code worktree`` takes the
uncommitted tree: for ``smoke``, for ``merge --discard-weights`` and for any ``--dry-run``); resolves the job from
that export (a ``train`` config is read from the export, not from the work tree); writes ``job.json`` and the
job's input files to ``<state>/jobs/<run>/job``; then, holding ``<state>/submit.lock`` so that two launchers
cannot both spend the same headroom: reads the credit balance, the jobs meter and the running jobs and refuses
when the job's worst case (timeout x price) would leave less than the reserve (``guard_hf_lib.check_budget``) or
a job of this name still runs; appends the reading to ``<state>/spend.jsonl``; runs ``hf jobs run --detach``
with a flavor, a timeout, a 30-minute scheduling timeout and one attempt, without any secret; writes the job id,
the command line and the commit to ``<state>/jobs/<run>/record.json``. Then it waits for the job, appends the
reading after it and fetches the run's small files from the bucket (with ``--detach``: ``finish --run`` does).

Paths written ``vol:/checkpoints/...`` are folders of the private bucket, which keeps the Modal Volume's layout;
they are mounted read-only at ``/mnt/halo/checkpoints/...``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent / "modal_jobs", _HERE.parent):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_hf_lib as hlib  # noqa: E402
import guard_modal_lib as lib  # noqa: E402

from guard.datafiles import check_data_file, label_path  # noqa: E402

REPO_ROOT = lib.REPO_ROOT
GUARD_REL = Path(hlib.ENTRY_REL).parts[0]        # this package's directory in the repository export
STATE_ENV = "GUARD_HF_STATE_DIR"
POLL_S = 20

#: launcher kind -> (container kind, image, default flavor, default timeout)
KINDS = {
    "smoke": ("smoke", "vllm", "cpu-basic", "15m"),
    "train": ("train", "hopper", "h200", "4h"),
    "merge": ("merge", "hopper", "cpu-xl", "1h"),
    "sample": ("serve", "vllm", "h200", "2h"),
    "devscreen": ("serve", "vllm", "h200", "3h"),
    "evalarm": ("serve", "vllm", "h200", "2h"),
    "heldout": ("serve", "vllm", "h200", "3h"),
    "general": ("serve", "vllm", "h200", "4h"),
    "evalsh": ("evalsh", "vllm", "h200", "2h"),
}


def worktree_allowed(args: argparse.Namespace) -> bool:
    """The uncommitted work tree may run where nothing it writes is evaluated, shipped or reported: a smoke job,
    a merge that keeps only its hashes, and any dry run."""
    return bool(args.dry_run or args.kind == "smoke" or (args.kind == "merge" and args.discard_weights))


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


@dataclass
class Prepared:
    """One job, resolved: what `submit` stages, budgets and runs."""
    kind: str
    run: str
    job: dict[str, Any]
    volumes: list[hlib.Volume]
    env: dict[str, str]
    sync_dirs: list[str]
    sync_files: list[str]
    stage: list[tuple[Path, str]]            # (local file, path relative to the job directory)
    must_be_empty: list[str]                 # bucket folders the run would write: refused when they hold files
    image: str | None = None                 # replaces the kind's default image


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _run_cli(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=3600, check=False)


def find_hf() -> str:
    """The ``hf`` command: $GUARD_HF_CLI, the one beside this interpreter, else the one on PATH."""
    cand = os.environ.get("GUARD_HF_CLI") or str(Path(sys.executable).parent / "hf")
    return cand if Path(cand).is_file() else (shutil.which("hf") or "hf")


def read_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from huggingface_hub import get_token  # noqa: PLC0415 - only the launcher's machine needs the hub client
        token = get_token()
    if not token:
        raise SystemExit("no Hugging Face token: set HF_TOKEN or run `hf auth login`")
    return token


def state_dir(args: argparse.Namespace) -> Path:
    raw = args.state_dir or os.environ.get(STATE_ENV)
    if not raw:
        raise SystemExit(f"give --state-dir or set {STATE_ENV}: where job records and the spend log are kept")
    state = Path(raw).expanduser().resolve()
    if state == REPO_ROOT or REPO_ROOT in state.parents or hlib.halo_checkout() in [state, *state.parents]:
        raise SystemExit(f"state directory {state} is inside the repository: keep job records elsewhere")
    state.mkdir(parents=True, exist_ok=True)
    return state


def _fail(exc: Exception) -> SystemExit:
    return SystemExit(str(exc))


# --- staging -------------------------------------------------------------------------------------------------------
def _staged_items(local: str, prepared_stage: list[tuple[Path, str]]) -> str:
    """Stage an items file under its hash; returns its path in the container."""
    src = Path(local).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"items file {local}: no such file")
    rel = f"items/items-{lib.sha256_file(src)[:16]}{src.suffix or '.jsonl'}"
    if (src, rel) not in prepared_stage:
        prepared_stage.append((src, rel))
    return f"{hlib.JOB_MOUNT}/{rel}"


def _mounts(args: argparse.Namespace, vol_paths: list[str]) -> list[hlib.Volume]:
    repo_mounts = [hlib.parse_repo_mount(m) for m in (getattr(args, "mount_repo", None) or [])]
    return hlib.read_mounts(vol_paths, repo_mounts)


def _serve_prepared(args: argparse.Namespace, servers: list[dict[str, Any]],
                    stage: list[tuple[Path, str]], staged_into_root: dict[str, str] | None = None) -> Prepared:
    run = lib.check_run_name(args.run or lib.default_run_name(args.kind))
    for srv in servers:
        if not srv["steps"]:
            raise SystemExit(f"server {srv['label'] or srv['served_models']} has nothing to run")
    record = f"jobs/{run}/run.json"
    sync_dirs = [f"jobs/{run}", *hlib.sync_paths_of(servers)]
    volumes = _mounts(args, [p for srv in servers for p in hlib.server_vol_paths(srv)])
    job = {"kind": "serve", "launcher_kind": args.kind, "run": run, "record": record, "servers": servers,
           "stage": staged_into_root or {}, "echo_logs": bool(args.echo_logs)}
    outs = [s["out"] for srv in servers for s in srv["steps"]]
    if len(set(outs)) != len(outs):
        raise SystemExit("two steps write the same file: give the arms distinct labels")
    return Prepared(kind=args.kind, run=run, job=job, volumes=volumes, env=dict(hlib.SERVE_ENV),
                    sync_dirs=sync_dirs, sync_files=[], stage=stage,
                    must_be_empty=[f"jobs/{run}", *outs])


def _arms(args: argparse.Namespace) -> list[tuple[str, dict[str, Any], str]]:
    arms = [hlib.parse_arm(a) for a in args.arm]
    labels = [a[0] for a in arms]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"--arm labels {labels} are not distinct: write LABEL=SPEC")
    return arms


def _load_plan(path: str) -> list[dict[str, Any]]:
    try:
        return hlib.check_sample_plan(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--plan {path}: {exc}") from None


def prepare_evalarm(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """One arm's gate job: ``guard.eval`` at each effort and seed, then (with items files) the tool eval and the
    probes on a second server with the longer context; ``--sample-plan`` adds ``guard.sample`` runs on one arm."""
    seeds, efforts = hlib.parse_seeds(args.seeds), hlib.parse_efforts(args.efforts)
    extra = hlib.extra_args(args.extra, hlib.EVAL_OWN_FLAGS)
    stage: list[tuple[Path, str]] = []
    servers = []
    arms = _arms(args)
    heldout = args.kind == "heldout"
    plan = _load_plan(args.sample_plan) if getattr(args, "sample_plan", None) else None
    sample_arm = (getattr(args, "sample_arm", None) or arms[-1][0]) if plan else None
    if plan and sample_arm not in [a[0] for a in arms]:
        raise SystemExit(f"--sample-arm {sample_arm}: not an --arm label")
    for label, srv, model in arms:
        name = args.run if len(arms) == 1 else f"{args.run}-{label}"
        srv["steps"] = hlib.eval_steps(run=name, model=model, seeds=seeds, efforts=efforts,
                                       split="fresh" if heldout else "eval", gsm8k_n=args.gsm8k_n, extra=extra,
                                       concurrency=args.concurrency)
        if label == sample_arm:
            srv["steps"] += hlib.sample_steps(plan, [model], folder=args.run, concurrency=args.concurrency)
        servers.append(srv)
        tool_files = [] if heldout else [("tooleval", args.tooleval_items), ("probes", args.probes_items)]
        tool_steps = []
        for prefix, items in tool_files:
            if items:
                tool_steps += hlib.general_steps(run=f"{prefix}-{name}", module="tooleval",
                                                 items=_staged_items(items, stage), model=model,
                                                 seeds=hlib.parse_seeds(args.tool_seeds), concurrency=args.concurrency)
        if tool_steps:
            long = json.loads(json.dumps(srv))
            long.update({"max_model_len": hlib.GENERAL_MAX_MODEL_LEN, "label": f"{label}-tools", "steps": tool_steps})
            servers.append(long)
    return _serve_prepared(args, servers, stage)


def prepare_general(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """``guard.general run`` (or ``guard.tooleval run``) per arm and seed, on a server with the longer context."""
    extra = hlib.extra_args(args.extra, hlib.GENERAL_OWN_FLAGS)
    if hlib.general_max_tokens(extra) + hlib.GENERAL_PROMPT_HEADROOM > args.max_model_len:
        raise SystemExit(f"--max-tokens {hlib.general_max_tokens(extra)} + {hlib.GENERAL_PROMPT_HEADROOM} prompt "
                         f"tokens exceeds --max-model-len {args.max_model_len}; vLLM would refuse every request")
    stage: list[tuple[Path, str]] = []
    items = _staged_items(args.items, stage)
    servers = []
    arms = _arms(args)
    for label, srv, model in arms:
        srv["max_model_len"] = args.max_model_len
        srv["steps"] = hlib.general_steps(run=args.run if len(arms) == 1 else f"{args.run}-{label}",
                                          module=args.module, items=items, model=model,
                                          seeds=hlib.parse_seeds(args.seeds), extra=extra,
                                          concurrency=args.concurrency)
        servers.append(srv)
    return _serve_prepared(args, servers, stage)


def prepare_sample(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """``guard.sample`` runs against one server. ``sample`` draws from one served model into ``samples/``;
    ``devscreen`` serves every ``--adapter`` over the merged model and draws the plan from each."""
    adapters = dict(hlib.parse_adapter(a) for a in args.adapter)
    if len(adapters) != len(args.adapter):
        raise SystemExit("--adapter names are not distinct: write NAME=vol:/...")
    srv = hlib.server(merged=hlib.vol_path(args.merged) if args.merged else None, adapters=adapters,
                      label=args.run)
    plan = _load_plan(args.plan)
    if args.kind == "devscreen":
        if not adapters:
            raise SystemExit("devscreen needs at least one --adapter")
        models = [*([hlib.MERGED_NAME] if args.include_merged else []), *adapters]
        folder = args.run
    else:
        models = [args.model or srv["served_models"][-1]]
        folder = ""
    unknown = [m for m in models if m not in srv["served_models"]]
    if unknown:
        raise SystemExit(f"models {unknown} are not served (serving {srv['served_models']})")
    srv["steps"] = hlib.sample_steps(plan, models, folder=folder, concurrency=args.concurrency)
    stage: list[tuple[Path, str]] = []
    into_root = {}
    for f in args.stage or []:
        src = Path(f).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"--stage {f}: no such file")
        stage.append((src, f"stage/{src.name}"))
        into_root[f"{hlib.JOB_MOUNT}/stage/{src.name}"] = "/".join(p for p in ("samples", folder, src.name) if p)
    return _serve_prepared(args, [srv], stage, into_root)


def _screen_models(args: argparse.Namespace) -> list[tuple[str, str, str | None]]:
    """The models of a dev screen with tool or general items, as (label, merged bucket path, adapter bucket path
    or None), baselines first. ``--adapter NAME=vol:/merged+vol:/adapter`` names the adapter's own base; without
    ``+`` the base is ``--merged``. ``--baseline NAME=vol:/merged`` is a merged model with no adapter."""
    models: list[tuple[str, str, str | None]] = []
    for text in args.baseline:
        label, sep, spec = text.partition("=")
        if not sep or "+" in spec:
            raise SystemExit(f"--baseline {text!r}: write NAME=vol:/checkpoints/<run>/merged")
        models.append((hlib.parse_adapter(f"{label}={spec}")[0], hlib.vol_path(spec), None))
    for text in args.adapter:
        head, plus, adapter = text.partition("+")
        if plus:
            label, sep, base = head.partition("=")
            if not sep:
                raise SystemExit(f"--adapter {text!r}: write NAME=vol:/merged+vol:/adapter")
            models.append((hlib.parse_adapter(f"{label}={adapter}")[0], hlib.vol_path(base), hlib.vol_path(adapter)))
        else:
            if not args.merged:
                raise SystemExit(f"--adapter {text!r}: give --merged, or the adapter's base as "
                                 "NAME=vol:/merged+vol:/adapter")
            label, path = hlib.parse_adapter(text)
            models.append((label, hlib.vol_path(args.merged), path))
    labels = [m[0] for m in models]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"--adapter and --baseline names {labels} are not distinct")
    return models


def prepare_devscreen(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """A dev screen. Without ``--baseline``, ``--tooleval-items``, ``--general-items`` or an adapter that names
    its own base it is :func:`prepare_sample`. With any of them, one job serves every model named: per merged
    base one server with the guard context runs the sample plan for each of its models (files
    ``samples/<run>/<label>/``), then, when items files are given, a server with the longer context runs
    ``guard.general`` on the general items (``evals/devgen-<run>-<label>/``, ``--general-efforts``,
    ``--general-seeds``) and ``guard.tooleval`` (``evals/tooleval-<run>-<label>/``, every effort,
    ``--tool-seeds``)."""
    own_base = any("+" in a for a in args.adapter)
    if not (args.baseline or args.tooleval_items or args.general_items or own_base):
        return prepare_sample(args, code)
    if args.include_merged or args.stage:
        raise SystemExit("--include-merged and --stage belong to the plain dev screen: name a merged model with "
                         "--baseline NAME=vol:/...")
    models = _screen_models(args)
    if not models:
        raise SystemExit("devscreen needs at least one --adapter or --baseline")
    plan = _load_plan(args.plan)
    general_extra = ["--efforts", ",".join(hlib.parse_efforts(args.general_efforts))]
    stage: list[tuple[Path, str]] = []
    tool_items = _staged_items(args.tooleval_items, stage) if args.tooleval_items else None
    general_items = _staged_items(args.general_items, stage) if args.general_items else None
    servers = []
    for k, base in enumerate(dict.fromkeys(m[1] for m in models)):
        mine = [m for m in models if m[1] == base]
        adapters = {label: adapter for label, _, adapter in mine if adapter}
        served = [(label, label if adapter else hlib.MERGED_NAME) for label, _, adapter in mine]
        srv = hlib.server(merged=base, adapters=adapters, label=f"{args.run}-b{k}")
        for label, model in served:
            srv["steps"] += hlib.sample_steps(plan, [model], folder=f"{args.run}/{label}",
                                              concurrency=args.concurrency)
        servers.append(srv)
        if not (tool_items or general_items):
            continue
        long = hlib.server(merged=base, adapters=adapters, max_model_len=hlib.GENERAL_MAX_MODEL_LEN,
                           label=f"{args.run}-b{k}-long")
        for label, model in served:
            if general_items:
                long["steps"] += hlib.general_steps(run=f"devgen-{args.run}-{label}", module="general",
                                                    items=general_items, model=model,
                                                    seeds=hlib.parse_seeds(args.general_seeds), extra=general_extra,
                                                    concurrency=args.concurrency)
            if tool_items:
                long["steps"] += hlib.general_steps(run=f"tooleval-{args.run}-{label}", module="tooleval",
                                                    items=tool_items, model=model,
                                                    seeds=hlib.parse_seeds(args.tool_seeds),
                                                    concurrency=args.concurrency)
        servers.append(long)
    return _serve_prepared(args, servers, stage)


def _rows(path: Path) -> int:
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def local_render_check(dataset: Path, cfg: dict[str, Any], method: str) -> dict[str, Any]:
    """``guard.render_check`` on the data file, here, against the resolved config's length limits: a file the
    container would refuse is refused before a GPU is paid for."""
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "render_check.json"
        argv = lib.render_check_argv(str(dataset), str(report_path), python=sys.executable)
        p = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=3600, check=False)
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    problems = lib.length_problems(report, cfg, method) if report else [
        f"guard.render_check wrote no report (exit {p.returncode}): {p.stderr.strip()[-300:]}"]
    files = report.get("files") or [{}]
    return {"rc": p.returncode, "problems": problems, "token_count_method": report.get("token_count_method"),
            "tokens": files[0].get("tokens"), "suggested_lengths": files[0].get("suggested_lengths")}


def prepare_train(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """Resolve the config as ``modal_jobs/train.py`` does, from the code the job runs; check that the data file
    is training data that was compared with the eval items, and that it fits the config; stage it under its
    hash with its label, row metadata and stats."""
    if args.method not in lib.METHODS:
        raise SystemExit(f"--method {args.method!r}: one of {sorted(lib.METHODS)}")
    flavor = args.flavor or KINDS["train"][2]
    if flavor not in hlib.FLAVOR_GPU:
        raise SystemExit(f"train needs a GPU flavor ({sorted(hlib.FLAVOR_GPU)}), not {flavor}")
    gpu = hlib.FLAVOR_GPU[flavor]
    m = lib.METHODS[args.method]
    run = lib.check_run_name(args.run or lib.default_run_name(args.method))
    lay = lib.RunLayout(run)
    local = Path(args.dataset).expanduser().resolve()
    if not local.is_file():
        raise SystemExit(f"--dataset {args.dataset}: no such file")
    problems = check_data_file(local)
    if problems:
        raise SystemExit(f"{local}: " + "; ".join(problems[:10]))
    label = json.loads(label_path(local).read_text(encoding="utf-8"))
    rows = _rows(local)
    stem = local.name[:-len(".jsonl")] if local.name.endswith(".jsonl") else local.name
    stats_file = Path(args.stats).expanduser().resolve() if args.stats else local.with_name(f"{stem}.stats.json")
    try:
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stats = None
    problems = (hlib.training_label_problems(label, args.method, local.name)
                + hlib.training_stats_problems(stats, file_name=local.name, rows=rows))
    rowmeta = local.with_name(f"{stem}.rowmeta.jsonl")
    if rowmeta.is_file():
        meta_label = label_path(rowmeta)
        meta_kind = json.loads(meta_label.read_text(encoding="utf-8")).get("kind") if meta_label.is_file() else None
        if meta_kind != f"{label.get('kind')}-rowmeta":
            problems.append(f"{rowmeta.name}: label kind {meta_kind!r}, not {label.get('kind')}-rowmeta")
        if _rows(rowmeta) != rows:
            problems.append(f"{rowmeta.name} holds {_rows(rowmeta)} rows, the data file {rows}")
    elif m.data_format == "grpo":
        problems.append(f"no {rowmeta.name} beside the file: the mask check compares token counts by reply shape "
                        "with it")
    if problems:
        raise SystemExit(f"refusing {local} as training input: " + "; ".join(problems))
    digest = lib.sha256_file(local)
    name = lib.dataset_volume_path(local, digest).rsplit("/", 1)[1]
    staged_stem = name[:-len(".jsonl")] if name.endswith(".jsonl") else name
    stage = [(local, f"datasets/{name}"), (label_path(local), f"datasets/{label_path(name).name}"),
             (stats_file, f"datasets/{staged_stem}.stats.json")]
    if rowmeta.is_file():
        stage += [(rowmeta, f"datasets/{staged_stem}.rowmeta.jsonl"),
                  (label_path(rowmeta), f"datasets/{staged_stem}.rowmeta.label.json")]
    sidecars = [rel.rsplit("/", 1)[1] for _, rel in stage[1:]]
    pairs = [lib.parse_override(kv) for kv in args.overrides.split(",") if kv.strip()]
    try:
        config = hlib.config_rel(args.config, m.config)
        base = hlib.load_config_text(hlib.code_file(code["dir"], f"{GUARD_REL}/{config}").decode("utf-8"), config)
        cfg = lib.resolve_config(base, dataset=f"{lib.VOL}/datasets/{name}",
                                 output_dir=lay.output_dir, gpu=gpu, sinks=args.sinks or None,
                                 model=args.model or None, model_revision=args.model_revision or None,
                                 overrides=pairs)
    except (ValueError, RuntimeError) as exc:
        raise _fail(exc) from exc
    patch_halo = False
    if lib.needs_halo_patches(cfg):
        in_code, patch_problems = hlib.advantage_in_code(code["dir"])
        if patch_problems:
            raise SystemExit(f"the code this job runs ({Path(code['dir']).name}): " + "; ".join(patch_problems))
        if not in_code and not args.patch_halo:
            raise SystemExit(f"advantage_method {cfg['advantage_method']!r} is not in the code this job runs "
                             f"({Path(code['dir']).name}): commit it in the fork, or pass --patch-halo to apply "
                             "guard_modal_lib.HALO_PATCHES in the container (recorded in run.json)")
        patch_halo = not in_code
    render = local_render_check(local, cfg, args.method)
    if render["problems"] and not args.skip_length_check:
        raise SystemExit(f"refusing to submit: {local.name} does not fit {config}: " + "; ".join(render["problems"]))
    model = str(cfg.get("model_name_or_path") or "")
    vol_paths = [model[len(lib.VOL):]] if model.startswith(f"{lib.VOL}/") else []
    job = {
        "kind": "train", "run": run, "method": args.method, "gpu": gpu,
        "sinks": "reset" if cfg["reset_sinks"] else "live", "config": cfg, "config_source": config,
        "cli_overrides": [["max_steps", int(args.max_steps)]] if args.max_steps > 0 else [],
        "dataset_file": f"{hlib.JOB_MOUNT}/datasets/{name}", "dataset_sidecars": sidecars,
        "rowmeta": f"{staged_stem}.rowmeta.jsonl" if rowmeta.is_file() else None,
        "dataset_sha256": digest, "dataset_rows": rows, "dataset_label": label,
        "dataset_dedup": stats["dedup"], "local_render_check": render, "patch_halo": patch_halo,
        "skip_length_check": bool(args.skip_length_check), "echo_logs": bool(args.echo_logs),
    }
    return Prepared(kind="train", run=run, job=job, volumes=_mounts(args, vol_paths), env=dict(hlib.TRAIN_ENV),
                    sync_dirs=[f"checkpoints/{run}"], sync_files=[rel for _, rel in stage], stage=stage,
                    must_be_empty=[f"checkpoints/{run}"])


def prepare_merge(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """Merge a run's adapter into its base. ``--adapter`` names another adapter folder; ``--base`` mounts the
    merged model the adapter was trained on; ``--expect-manifest`` compares the result's sha256 with a list."""
    run = lib.check_run_name(args.run)
    adapter = hlib.vol_path(args.adapter) if args.adapter else f"/checkpoints/{run}/output"
    vol_paths = [adapter, *([hlib.vol_path(args.base)] if args.base else [])]
    stage: list[tuple[Path, str]] = []
    job: dict[str, Any] = {"kind": "merge", "run": run, "adapter": f"{lib.VOL}{adapter}" if args.adapter else "",
                           "base_revision": args.base_revision, "echo_logs": bool(args.echo_logs),
                           "require_match": bool(args.require_match)}
    if args.expect_manifest:
        src = Path(args.expect_manifest).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"--expect-manifest {args.expect_manifest}: no such file")
        stage.append((src, "expect/merged.sha256"))
        job["expect_manifest"] = f"{hlib.JOB_MOUNT}/expect/merged.sha256"
    base = f"checkpoints/{run}"
    return Prepared(kind="merge", run=run, job=job, volumes=_mounts(args, vol_paths), env=dict(hlib.TRAIN_ENV),
                    sync_dirs=[] if args.discard_weights else [f"{base}/merged"],
                    sync_files=[f"{base}/merge.json", f"{base}/merge.log", f"{base}/merged.sha256"], stage=stage,
                    must_be_empty=[f"{base}/merged"])


def prepare_evalsh(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """``scripts/eval.sh`` unchanged in the vLLM image; a ``vol:`` model entry is a merged folder of the bucket."""
    run = lib.check_run_name(args.run or lib.default_run_name("evalsh"))
    models, vol_paths = [], []
    for entry in args.models.split(","):
        if entry.startswith("vol:"):
            vol_paths.append(hlib.vol_path(entry))
            models.append(f"{lib.VOL}{hlib.vol_path(entry)}")
        else:
            models.append(entry)
    job = {"kind": "evalsh", "run": run, "models": ",".join(models), "size": args.size, "seeds": args.seeds,
           "efforts": args.efforts, "echo_logs": bool(args.echo_logs)}
    return Prepared(kind="evalsh", run=run, job=job, volumes=_mounts(args, vol_paths), env=dict(hlib.SERVE_ENV),
                    sync_dirs=[f"evalsh/{run}"], sync_files=[f"evalsh/{run}.log", f"evalsh/{run}.job.json"],
                    stage=[], must_be_empty=[f"evalsh/{run}"])


def prepare_smoke(args: argparse.Namespace, code: dict[str, Any]) -> Prepared:
    """What an image holds on this platform; optional render check, sha256 of mounted folders and a hold."""
    run = lib.check_run_name(args.run or lib.default_run_name("smoke"))
    stage: list[tuple[Path, str]] = []
    job: dict[str, Any] = {"kind": "smoke", "run": run, "hold_s": args.hold_s, "weights_mb": args.weights_mb,
                           "sha256": {}, "ensure_pyarrow": bool(args.ensure_pyarrow)}
    if args.render_check:
        src = Path(args.render_check).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"--render-check {args.render_check}: no such file")
        stage.append((src, f"data/{src.name}"))
        job["render_check"] = f"{hlib.JOB_MOUNT}/data/{src.name}"
    vol_paths = []
    for spec in args.sha256 or []:
        name, sep, path = spec.partition("=")
        if not sep or not name.replace("-", "").replace("_", "").isalnum():
            raise SystemExit(f"--sha256 {spec!r}: NAME=vol:/path")
        vol_paths.append(hlib.vol_path(path))
        job["sha256"][name] = f"{lib.VOL}{hlib.vol_path(path)}"
    return Prepared(kind="smoke", run=run, job=job, volumes=_mounts(args, vol_paths),
                    env=dict(hlib.SERVE_ENV if args.image == "vllm" else hlib.BASE_ENV),
                    sync_dirs=[f"smoke/{run}"], sync_files=[], stage=stage, must_be_empty=[f"smoke/{run}"],
                    image=lib.IMAGES.get(args.image, args.image))


PREPARE = {"smoke": prepare_smoke, "train": prepare_train, "merge": prepare_merge, "sample": prepare_sample,
           "devscreen": prepare_devscreen, "evalarm": prepare_evalarm, "heldout": prepare_evalarm,
           "general": prepare_general, "evalsh": prepare_evalsh}


# --- submission ------------------------------------------------------------------------------------------------------
def prepare_code(args: argparse.Namespace, state: Path) -> dict[str, Any]:
    """Export the code a job runs; returns its directory, commit and whether it is the uncommitted tree."""
    repo = hlib.halo_checkout()
    info = lib.git_info(repo)
    commit = info["commit"]
    if not commit:
        raise SystemExit(f"{repo}: no commit")
    if args.code == "worktree":
        if not worktree_allowed(args):
            raise SystemExit("--code worktree is for smoke, for merge --discard-weights and for --dry-run: "
                             f"this {args.kind} job runs a pushed commit")
        directory, tree = hlib.export_worktree(repo, commit, state)
        return {"dir": str(directory), "commit": commit, "dirty": True, "tree_sha256": tree,
                "branch": info["branch"], "worktree_dirty": info["dirty"]}
    if not hlib.commit_is_pushed(repo, commit):
        raise SystemExit(f"commit {commit[:12]} is on no remote branch: push it first (jobs run a pushed commit)")
    try:
        directory = hlib.export_commit(repo, commit, state)
    except RuntimeError as exc:
        raise _fail(exc) from exc
    return {"dir": str(directory), "commit": commit, "dirty": False, "branch": info["branch"],
            "worktree_dirty": info["dirty"]}


def stage_job(prepared: Prepared, job_dir: Path) -> None:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True)
    for src, rel in prepared.stage:
        target = job_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    (job_dir / "job.json").write_text(json.dumps(prepared.job, indent=2, default=str) + "\n", encoding="utf-8")


def bucket_problems(prepared: Prepared, readers: hlib.Readers) -> list[str]:
    """Missing inputs and occupied outputs in the bucket."""
    if readers.bucket_files is None:
        return []
    probs = []
    for rel in hlib.bucket_paths_needed(prepared.volumes):
        if readers.bucket_files(rel) == 0:
            probs.append(f"bucket folder {rel} is empty or missing: the job would mount nothing there")
    for rel in prepared.must_be_empty:
        if readers.bucket_files(rel) > 0:
            probs.append(f"bucket folder {rel} already holds files: pick another --run")
    return probs


@contextlib.contextmanager
def submit_lock(state: Path) -> Iterator[None]:
    """One submission at a time per state directory: the budget reading and the submission it allows must not
    interleave with another launcher's, or both would count the same headroom."""
    with open(state / "submit.lock", "a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _adopt(record: dict[str, Any], run: str, readers: hlib.Readers) -> dict[str, Any] | None:
    """The job a submission of ``run`` left on the account although its id never reached this launcher (the
    command failed after the job was created, or the launcher died). None when there is none; raises when the
    account holds several, or cannot be read."""
    found = hlib.jobs_of_run(readers.jobs(), run, since_epoch=float(record["submit_started_epoch"]) - 120)
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} jobs named {run} on the account ({', '.join(str(j.get('id')) for j in found)}): "
                           "cancel the ones that should not run")
    return found[0] if found else None


def submit(args: argparse.Namespace, prepared: Prepared, *, code: dict[str, Any], readers: hlib.Readers,
           runner: Runner, hf: str, now: Callable[[], float] = time.time) -> dict[str, Any]:
    """Stage, budget, submit and record one job. Returns the record (with ``dry_run`` true, nothing is submitted
    and nothing is written to the spend log)."""
    state = state_dir(args)
    container_kind, image_key, flavor_default, timeout_default = KINDS[prepared.kind]
    flavor = args.flavor or flavor_default
    try:
        timeout_s = hlib.parse_duration(args.timeout or timeout_default)
    except ValueError as exc:
        raise _fail(exc) from exc
    image = prepared.image or lib.IMAGES[image_key]
    run_dir = state / ("dry-run" if args.dry_run else "jobs") / prepared.run
    record_path = run_dir / "record.json"
    if not args.dry_run and record_path.is_file():
        raise SystemExit(f"{record_path} exists: run {prepared.run} was submitted already; pick another --run "
                         f"(or: finish --run {prepared.run})")

    prepared.job.update({"sync": [*prepared.sync_dirs, *prepared.sync_files],
                         "git": {"commit": code["commit"], "dirty": code["dirty"], "branch": code.get("branch"),
                                 "tree_sha256": code.get("tree_sha256"),
                                 "worktree_dirty": code.get("worktree_dirty")},
                         "local_command": lib.shell_line(["python", "hf_jobs/launch.py", *sys.argv[1:]])})
    volumes = [hlib.local_volume(code["dir"], hlib.CODE_MOUNT), hlib.local_volume(run_dir / "job", hlib.JOB_MOUNT),
               hlib.bucket_volume("", hlib.MIRROR_MOUNT, read_only=False), *prepared.volumes]
    try:
        hlib.check_sync_paths(prepared.job["sync"], prepared.volumes)
    except ValueError as exc:
        raise _fail(exc) from exc
    env = {**prepared.env, "GUARD_REPO_COMMIT": code["commit"], "GUARD_REPO_DIRTY": "1" if code["dirty"] else "0",
           "GUARD_HF_SUBMITTED_EPOCH": str(int(now()))}
    stage_job(prepared, run_dir / "job")
    try:
        argv = hlib.jobs_run_argv(name=prepared.run, image=image, flavor=flavor, timeout_s=timeout_s,
                                  kind=container_kind, env=env, volumes=volumes,
                                  labels={"kind": prepared.kind}, hf=hf, dry_run=args.dry_run)
    except ValueError as exc:
        raise _fail(exc) from exc

    def decide() -> tuple[hlib.Budget, dict[str, Any], list[str], dict[str, Any]]:
        budget, readings = hlib.read_budget(readers, flavor=flavor, timeout_s=timeout_s)
        problems = bucket_problems(prepared, readers)
        problems += [f"job {j['id']} named {prepared.run} is {j['stage']} on the account: wait for it or cancel it "
                     f"(hf jobs cancel {j['id']})" for j in budget.active_jobs if j.get("name") == prepared.run]
        return budget, readings, problems, {
            "run": prepared.run, "kind": prepared.kind, "container_kind": container_kind, "image": image,
            "flavor": flavor, "timeout_s": timeout_s, "worst_case_usd": budget.job_worst_usd, "code": code,
            "argv": argv, "command": lib.shell_line(argv), "sync_dirs": prepared.sync_dirs,
            "sync_files": prepared.sync_files, "budget": budget.as_dict(), "bucket_problems": problems,
            "bucket": hlib.BUCKET, "job_dir": str(run_dir / "job"),
        }

    if args.dry_run:
        _, _, _, record = decide()
        p = runner(argv)
        record.update({"dry_run": True, "job": prepared.job, "hf_dry_run_rc": p.returncode,
                       "hf_dry_run": (p.stdout + p.stderr).strip().splitlines()})
        return record

    def log_submitted(record: dict[str, Any], job_id: str, **extra: Any) -> None:
        record.pop("pending", None)
        record_path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        hlib.append_jsonl(state / "spend.jsonl", hlib.spend_row("submitted", prepared.run, {}, job_id=job_id,
                                                                 flavor=flavor, timeout_s=timeout_s,
                                                                 worst_case_usd=record["worst_case_usd"], **extra))

    with submit_lock(state):
        if record_path.is_file():           # another launcher took this run while this one waited for the lock
            raise SystemExit(f"{record_path} exists: run {prepared.run} was submitted already; pick another --run")
        budget, readings, problems, record = decide()
        if not budget.ok:
            hlib.append_jsonl(state / "spend.jsonl", hlib.spend_row("refused", prepared.run, readings, budget=budget))
            raise SystemExit("refusing to submit: " + "; ".join(budget.reasons))
        if problems:
            raise SystemExit("refusing to submit: " + "; ".join(problems))
        hlib.append_jsonl(state / "spend.jsonl", hlib.spend_row("before", prepared.run, readings, budget=budget,
                                                                 flavor=flavor, timeout_s=timeout_s))
        # Written before the command runs: if this launcher dies now, the run cannot be submitted a second time,
        # and `finish --run` finds the job by its name.
        record.update({"pending": True, "submit_started_epoch": int(now())})
        record_path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        p = runner(argv)
        (run_dir / "submit.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr, encoding="utf-8")
        try:
            if p.returncode != 0:
                raise ValueError(f"hf jobs run exited {p.returncode}")
            ids = hlib.parse_submit_output(p.stdout)
        except ValueError as exc:
            # The command can fail after the platform created the job (a dropped connection): look for it.
            try:
                orphan = _adopt(record, prepared.run, readers)
            except RuntimeError as lookup:
                raise SystemExit(f"{exc}; see {run_dir / 'submit.log'}. Whether a job was created is unknown "
                                 f"({lookup}): the run stays recorded as pending; run `finish --run {prepared.run}` "
                                 "when the account can be read") from exc
            if orphan is None:
                record_path.unlink()
                raise SystemExit(f"{exc}; no job named {prepared.run} was created; see {run_dir / 'submit.log'}\n"
                                 f"{p.stderr[-2000:]}") from exc
            ids = {"id": str(orphan["id"]), "url": f"{hlib.ENDPOINT}/jobs/{hlib.namespace_of()}/{orphan['id']}"}
            record["adopted"] = f"{exc}; the job was found on the account by its name"
        record.update({"job_id": ids["id"], "url": ids["url"],
                       "submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now()))})
        log_submitted(record, ids["id"], **({"adopted": True} if "adopted" in record else {}))
    return record


def finish(state: Path, run: str, *, readers: hlib.Readers, runner: Runner, hf: str,
           sleep: Callable[[float], None] = time.sleep, fetch: bool = True) -> dict[str, Any]:
    """Wait for a submitted job, append the reading after it to the spend log, fetch the run's small files."""
    record_path = state / "jobs" / run / "record.json"
    if not record_path.is_file():
        raise SystemExit(f"no record of run {run} under {state / 'jobs'}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if readers.job is None:
        raise SystemExit("no job reader")
    if record.get("pending"):
        # the launcher stopped between the submission and its record: the job, if any, carries the run's name
        orphan = _adopt(record, run, readers)
        if orphan is None:
            raise SystemExit(f"run {run} is recorded as pending and no job named {run} is on the account: remove "
                             f"{record_path} to submit it again")
        record.pop("pending")
        record.update({"job_id": str(orphan["id"]), "adopted": "found on the account by its name",
                       "url": f"{hlib.ENDPOINT}/jobs/{hlib.namespace_of()}/{orphan['id']}"})
        record_path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        hlib.append_jsonl(state / "spend.jsonl",
                          hlib.spend_row("submitted", run, {}, job_id=record["job_id"], flavor=record["flavor"],
                                         timeout_s=record["timeout_s"], worst_case_usd=record["worst_case_usd"],
                                         adopted=True))
    while True:
        info = readers.job(record["job_id"])
        stage = hlib.job_stage(info)
        if stage in hlib.TERMINAL_STAGES:
            break
        sleep(POLL_S)
    if "after" not in record:
        # A stopped job runs on for the kill grace, and the meter follows by some seconds.
        sleep(20 if stage == "COMPLETED" else hlib.KILL_GRACE_S + 20)
        readings = {"balance": readers.balance(), "usage": readers.usage()}
        usage = readings["usage"].get("usage") or readings["usage"]
        mine = next((j for j in usage.get("jobDetails") or [] if j.get("jobId") == record["job_id"]), None)
        cost = round(float(mine["totalCostMicroUsd"]) / 1e6, 6) if mine else None
        record["after"] = {"stage": stage, "message": (info.get("status") or {}).get("message"),
                           "durations": info.get("durations"), "billed_minutes": (mine or {}).get("totalMinutes"),
                           "cost_usd": cost, "balance_usd": readings["balance"].get("balance_usd")}
        hlib.append_jsonl(state / "spend.jsonl",
                          hlib.spend_row("after", run, readings, job_id=record["job_id"], stage=stage,
                                         cost_usd=cost, billed_minutes=(mine or {}).get("totalMinutes")))
        record_path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    if fetch:
        record["fetched"] = fetch_run(state, record, runner=runner, hf=hf)
    return record


def fetch_run(state: Path, record: dict[str, Any], *, runner: Runner, hf: str) -> dict[str, Any]:
    """Copy the run's files from the bucket to ``<state>/jobs/<run>/out`` (weights excluded)."""
    out = state / "jobs" / record["run"] / "out"
    bucket = record.get("bucket") or hlib.BUCKET
    result: dict[str, Any] = {"dir": str(out), "failed": []}
    for rel in record.get("sync_dirs") or []:
        (out / rel).mkdir(parents=True, exist_ok=True)
        p = runner([hf, "buckets", "sync", f"hf://buckets/{bucket}/{rel}", str(out / rel),
                    "--exclude", "*.safetensors", "--exclude", "*.bin", "--exclude", "*.pt", "--quiet"])
        if p.returncode != 0:
            result["failed"].append(rel)
    for rel in record.get("sync_files") or []:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        p = runner([hf, "buckets", "cp", f"hf://buckets/{bucket}/{rel}", str(out / rel), "--quiet"])
        if p.returncode != 0:
            result["failed"].append(rel)
    return result


# --- command line ----------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python hf_jobs/launch.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", default=None, help=f"job records and the spend log (default: ${STATE_ENV})")
    sub = ap.add_subparsers(dest="kind", required=True)

    def job_parser(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        _, image, flavor, timeout = KINDS[name]
        p.add_argument("--run", default="" if name != "merge" else None, required=name == "merge",
                       help="run name (bucket folders and the job record carry it)")
        p.add_argument("--flavor", default=None, choices=sorted(hlib.FLAVOR_USD_PER_HOUR),
                       help=f"default {flavor}")
        p.add_argument("--timeout", default=None, help=f"e.g. 90m, 3h (default {timeout})")
        p.add_argument("--code", choices=["commit", "worktree"], default="commit",
                       help="commit: git archive of the pushed HEAD (default); worktree: the uncommitted tree, "
                            "for smoke, merge --discard-weights and --dry-run only")
        p.add_argument("--dry-run", action="store_true", help="print the resolved job; submit nothing")
        p.add_argument("--detach", action="store_true", help="return after the submission (then: finish --run)")
        p.add_argument("--echo-logs", action="store_true",
                       help="also write the commands' output to the job log (default: log files only)")
        p.add_argument("--mount-repo", action="append", default=[], metavar="ORG/NAME[@COMMIT]=/mnt/halo/PATH",
                       help="mount a private Hub model repository read-only at that path (repeatable)")
        return p

    def serve_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--concurrency", type=int, default=64)

    p = job_parser("smoke", "report what an image holds; optional render check, hashes of mounts, a hold")
    p.add_argument("--image", default="vllm", help="hopper, vllm, blackwell or an image reference (default vllm)")
    p.add_argument("--render-check", default=None, metavar="FILE", help="run guard.render_check on this data file")
    p.add_argument("--sha256", action="append", default=[], metavar="NAME=vol:/PATH",
                   help="mount this bucket folder and write the sha256 of its files (repeatable)")
    p.add_argument("--ensure-pyarrow", action="store_true",
                   help="install pyarrow when the image lacks it (as serve jobs do) and import guard.general")
    p.add_argument("--hold-s", type=int, default=0, help="then keep writing tick files for this many seconds")
    p.add_argument("--weights-mb", type=int, default=0, help="during the hold, write a weights file of this size")

    p = job_parser("train", "halo launch sft | preference/dpo | grpo/offline on one GPU")
    p.add_argument("--method", required=True, choices=sorted(lib.METHODS))
    p.add_argument("--dataset", required=True,
                   help="local data file written by guard.build, with its label, stats and row metadata files")
    p.add_argument("--config", default=None, metavar="configs/NAME.yaml",
                   help="a config of this package (default: the method's own); read from the code the job runs")
    p.add_argument("--stats", default=None, metavar="FILE", help="guard.build stats (default <dataset stem>.stats.json)")
    p.add_argument("--patch-halo", action="store_true",
                   help="apply guard_modal_lib.HALO_PATCHES in the container when the code lacks the config's "
                        "advantage method (default: refuse)")
    p.add_argument("--sinks", default="", choices=["", "reset", "live"])
    p.add_argument("--model", default="", help="vol:/checkpoints/<run>/merged or a Hub repository id")
    p.add_argument("--model-revision", default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--overrides", default="", help="comma-separated key=value config overrides (scalars)")
    p.add_argument("--skip-length-check", action="store_true")

    p = job_parser("merge", "merge a run's adapter into its base (CPU)")
    p.add_argument("--adapter", default="", help="vol:/... adapter folder (default: the run's newest checkpoint)")
    p.add_argument("--base", default="", help="vol:/checkpoints/<run>/merged the adapter was trained on")
    p.add_argument("--base-revision", default=lib.MODEL_REVISION)
    p.add_argument("--expect-manifest", default=None, metavar="FILE",
                   help="sha256sum list of the expected merged files; the comparison is recorded")
    p.add_argument("--require-match", action="store_true", help="fail the job when the manifest differs")
    p.add_argument("--discard-weights", action="store_true", help="keep only merge.json and the sha256 list")

    for name, text in (("evalarm", "guard.eval on the eval split per arm, effort and seed; tool eval and probes"),
                       ("heldout", "guard.eval on the fresh split per arm, effort and seed")):
        p = job_parser(name, text)
        serve_args(p)
        p.add_argument("--arm", action="append", required=True, metavar="[LABEL=]SPEC",
                       help="base | vol:/.../merged | vol:/.../merged+vol:/.../adapter (repeatable)")
        p.add_argument("--seeds", default="16,17,18" if name == "heldout" else "0,1,2")
        p.add_argument("--efforts", default="low,medium,high")
        p.add_argument("--gsm8k-n", type=int, default=1319 if name == "heldout" else 500)
        p.add_argument("--extra", default="", help="further guard.eval flags")
        if name == "evalarm":
            p.add_argument("--tooleval-items", default=None, metavar="FILE")
            p.add_argument("--probes-items", default=None, metavar="FILE")
            p.add_argument("--tool-seeds", default="0,1,2")
            p.add_argument("--sample-plan", default=None, metavar="FILE",
                           help="also run this guard.sample plan on one arm's server")
            p.add_argument("--sample-arm", default=None, metavar="LABEL", help="default: the last arm")

    p = job_parser("general", "guard.general run (or guard.tooleval run) per arm and seed")
    serve_args(p)
    p.add_argument("--arm", action="append", required=True, metavar="[LABEL=]SPEC")
    p.add_argument("--items", required=True, help="items file written by `python -m guard.<module> prepare`")
    p.add_argument("--module", default="general", choices=list(lib.GENERAL_MODULES))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--extra", default="", help='further run flags, e.g. "--efforts low,medium,high"')
    p.add_argument("--max-model-len", type=int, default=hlib.GENERAL_MAX_MODEL_LEN)

    for name, text in (("sample", "guard.sample runs (train split) against one served model"),
                       ("devscreen", "guard.sample runs against every adapter served over one merged model")):
        p = job_parser(name, text)
        serve_args(p)
        p.add_argument("--merged", default="", help="vol:/checkpoints/<run>/merged (default: the base)")
        p.add_argument("--adapter", action="append", default=[], metavar="[NAME=]vol:/PATH")
        p.add_argument("--plan", required=True, metavar="FILE",
                       help='JSON list of {"out", "seed", "n_items", "samples"[, "reasoning_effort", "max_tokens", '
                            '"source", "extra"]}')
        p.add_argument("--stage", action="append", default=[], metavar="FILE",
                       help="a file to put beside the sample files (e.g. a call-pair prefix file)")
        if name == "sample":
            p.add_argument("--model", default="", help="served name to sample (default: the last one served)")
        else:
            p.add_argument("--include-merged", action="store_true", help="also sample the merged model itself")
            p.add_argument("--baseline", action="append", default=[], metavar="NAME=vol:/PATH",
                           help="a merged model screened with no adapter (repeatable); an --adapter may name "
                                "its own base as NAME=vol:/merged+vol:/adapter")
            p.add_argument("--tooleval-items", default=None, metavar="FILE",
                           help="also run guard.tooleval on these items for every model")
            p.add_argument("--tool-seeds", default="0,1,2")
            p.add_argument("--general-items", default=None, metavar="FILE",
                           help="also run guard.general on these items (e.g. guard.devgeneral's) for every model")
            p.add_argument("--general-efforts", default="high")
            p.add_argument("--general-seeds", default="0")

    p = job_parser("evalsh", "scripts/eval.sh unchanged in the vLLM image")
    p.add_argument("--models", default="base,ours")
    p.add_argument("--size", default="quick", choices=["quick", "full"])
    p.add_argument("--seeds", default="13")
    p.add_argument("--efforts", default="medium")

    p = sub.add_parser("finish", help="wait for a job, log the spend after it, fetch its files")
    p.add_argument("--run", required=True)
    p.add_argument("--no-fetch", action="store_true")
    sub.add_parser("budget", help="print the credit, the meter, running jobs and each flavor's headroom")
    return ap


def main(argv: list[str] | None = None, *, readers: hlib.Readers | None = None, runner: Runner | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    args = build_parser().parse_args(argv)
    hf = find_hf()
    runner = runner or _run_cli
    if readers is None:
        readers = hlib.hub_readers(hf, read_token())
    try:
        if args.kind == "budget":
            budget, readings = hlib.read_budget(readers, flavor="cpu-basic", timeout_s=60)
            # what a job may still cost: the reserve rule, and nothing at all once the stop line is reached
            free = budget.balance_usd - budget.active_worst_usd - hlib.RESERVE_USD
            if budget.spent_usd >= hlib.STOP_SPENT_USD:
                free = 0.0
            prices = hlib.merge_prices(readers.prices())
            say(json.dumps({"balance_usd": budget.balance_usd, "spent_usd": budget.spent_usd,
                            "active_jobs": list(budget.active_jobs), "active_worst_usd": budget.active_worst_usd,
                            "reserve_usd": hlib.RESERVE_USD, "stop_spent_usd": hlib.STOP_SPENT_USD,
                            "usd_before_stop_line": round(max(hlib.STOP_SPENT_USD - budget.spent_usd, 0.0), 6),
                            "usage": readings["usage"],
                            "hours_before_refusal": {f: round(max(free, 0.0) / prices[f], 2)
                                                     for f in hlib.FLAVOR_USD_PER_HOUR}}, indent=2))
            return 0
        if args.kind == "finish":
            record = finish(state_dir(args), lib.check_run_name(args.run), readers=readers, runner=runner, hf=hf,
                            sleep=sleep, fetch=not args.no_fetch)
            say(json.dumps({k: record.get(k) for k in ("run", "job_id", "url", "after", "fetched")}, indent=2))
            return 0 if record["after"]["stage"] == "COMPLETED" else 1
        code = prepare_code(args, state_dir(args))
        try:
            prepared = PREPARE[args.kind](args, code)
        except ValueError as exc:
            raise _fail(exc) from exc
        record = submit(args, prepared, code=code, readers=readers, runner=runner, hf=hf)
        if args.dry_run:
            say(json.dumps(record, indent=2, default=str))
            return 0 if record["hf_dry_run_rc"] == 0 else 1
        say(json.dumps({k: record[k] for k in ("run", "kind", "job_id", "url", "flavor", "timeout_s",
                                               "worst_case_usd", "command")}, indent=2))
        if args.detach:
            say(f"then: python hf_jobs/launch.py finish --run {record['run']}")
            return 0
        record = finish(state_dir(args), record["run"], readers=readers, runner=runner, hf=hf, sleep=sleep)
        say(json.dumps({k: record.get(k) for k in ("run", "job_id", "after", "fetched")}, indent=2))
        return 0 if record["after"]["stage"] == "COMPLETED" else 1
    except RuntimeError as exc:
        raise SystemExit(f"{exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
