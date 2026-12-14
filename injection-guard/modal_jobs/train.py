"""Train gpt-oss-20b with Halo on one Modal GPU: LoRA SFT, LoRA DPO or LoRA offline GRPO.

    HALO_ROOT=/path/to/halo-checkout modal run --detach modal_jobs/train.py --method sft --dataset data/sft.jsonl
    HALO_ROOT=... modal run --detach modal_jobs/train.py --method dpo --dataset data/dpo.jsonl --gpu H200 --run dpo-a
    HALO_ROOT=... modal run --detach modal_jobs/train.py --method grpo-offline --dataset vol:/datasets/grpo-0123abcd.jsonl
    HALO_ROOT=... modal run --detach modal_jobs/train.py --method sft --dataset data/sft.jsonl --max-steps 5 --run sft-smoke
    HALO_ROOT=... modal run --detach modal_jobs/train.py::merge_adapter --run sft-a

``--detach`` keeps the run going when the local process exits or loses its connection; the result is then read
from ``run.json`` on the Volume.

What `main` does, in order:

1. Reads the method's config from ``configs/``, fills its placeholders (dataset path on the Volume, output
   directory), sets the sinks policy (``--sinks reset|live``) and the attention kernel for the GPU, applies
   ``--overrides key=value,...`` overrides, and refuses a config with a placeholder left.
2. Uploads the dataset to the ``halo-runs`` Volume (version 2) under a content-addressed name
   (``/datasets/<stem>-<sha256[:16]>.jsonl``), with its ``.label.json`` sidecar when there is one; or uses a
   file already on the Volume (``--dataset vol:/datasets/...``).
3. Calls one GPU function (H100 or H200 on Halo's hopper-1.3.0 image, B200 on blackwell-1.3.0). It runs
   ``python -m guard.render_check`` on the dataset and refuses to train when a row does not render as Halo
   trains it or the longest row does not fit the config's length limits; for SFT it runs
   ``python -m guard.halo_mask_check`` (Halo's own tokenization and collator, with the image's transformers) and
   refuses unless every row trains exactly its last turn's reasoning and answer; for an offline GRPO config whose
   ``advantage_method`` Halo lacks it applies ``guard_modal_lib.HALO_PATCHES`` to the uploaded checkout (refusing
   when they do not apply); then runs
   ``halo launch <method> <config> --root /opt/halo-root [--max_steps=N]`` with the Halo checkout uploaded
   from HALO_ROOT, the checkpoints written to the Volume, and the Volume committed every few minutes.
4. Writes ``run.json`` next to the checkpoints (wall time, peak GPU memory, the exact command, git commits,
   dataset hash, the adapter it found), commits the Volume, and with ``--hub-repo org/name`` uploads the adapter
   to a PRIVATE Hugging Face repo (the code refuses a repo that is not private).

Layout on the Volume, per run: ``/checkpoints/<run>/{config.yaml, render_check.json, train.log, run.json,
output/ (Halo's output_dir), merged/ (after ::merge_adapter)}``.

`merge_adapter` folds an adapter into the base with Halo's streaming ``merge-peft-adapters`` (CPU, no GPU), which
re-applies the sinks policy the adapter trained with. A ``reset_sinks: true`` adapter must be served merged.

Nothing here runs on import: ``python -c "import modal_jobs.train"`` only defines the app.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
from huggingface_hub import HfApi

for _d in (Path(__file__).resolve().parent,
           Path(os.environ.get("GUARD_MODAL_TEST_GUARD_DIR", "/opt/guard"), "modal_jobs")):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

REPO_ROOT = lib.REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from guard.datafiles import check_data_file, label_path  # noqa: E402

TRAIN_TIMEOUT_S = 24 * 3600          # Modal's ceiling for one function call
MERGE_TIMEOUT_S = 3 * 3600
COMMIT_EVERY_S = 600

app = modal.App("halo-guard-train")
volume = modal.Volume.from_name(lib.VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

_HALO_ROOT: Path | None = None
_HALO_ROOT_ERROR: str | None = None
if modal.is_local():
    lib.pin_image_builder()
    try:
        _HALO_ROOT = lib.find_halo_root(REPO_ROOT)
    except FileNotFoundError as exc:       # reported by `main` before anything runs remotely
        _HALO_ROOT_ERROR = str(exc)


def _train_image(arch: str) -> modal.Image:
    img = (
        modal.Image.from_registry(lib.IMAGES[arch])
        .entrypoint([])                     # human-docs/modal.md:368-369
        # No package changes: Image Builder >= 2025.06 (lib.pin_image_builder) keeps Halo's own versions.
        .env({**lib.TRAIN_ENV, "PYTHONPATH": "/workspace"})
    )
    if modal.is_local():
        img = img.add_local_dir(REPO_ROOT, lib.REMOTE_GUARD, ignore=lib.repo_ignore_patterns())
        if _HALO_ROOT is not None:
            img = img.add_local_dir(_HALO_ROOT, lib.REMOTE_ROOT, ignore=lib.halo_ignore_patterns(_HALO_ROOT, REPO_ROOT))
    return img


hopper_image = _train_image("hopper")
blackwell_image = _train_image("blackwell")


def _mkdirs() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "datasets"):
        Path(lib.VOL, sub).mkdir(parents=True, exist_ok=True)


def _sh(argv: list[str], *, cwd: str, env: dict[str, str] | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True,
                          timeout=timeout)


def _require_halo_root() -> None:
    if not Path(lib.REMOTE_ROOT, "halo", "configs", "parser.py").is_file():
        raise SystemExit(f"no Halo checkout at {lib.REMOTE_ROOT}: run with HALO_ROOT set to a Halo checkout")


def _train(job: dict) -> dict:
    """Runs in the GPU container. ``job`` is built by ``main``."""
    _require_halo_root()
    _mkdirs()
    volume.reload()
    lay = lib.RunLayout(job["run"])
    run_dir = Path(lay.run_dir)
    if Path(lay.output_dir).exists() and any(Path(lay.output_dir).iterdir()):
        raise SystemExit(f"{lay.output_dir} is not empty: pick another --run (Halo refuses a non-empty output_dir)")
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = job["config"]["dataset"]
    if not Path(dataset).is_file():
        raise SystemExit(f"dataset {dataset} is not on the Volume")
    got = lib.sha256_file(Path(dataset))
    if job.get("dataset_sha256") and got != job["dataset_sha256"]:
        raise SystemExit(f"dataset {dataset}: sha256 {got} != {job['dataset_sha256']} uploaded")

    header = (f"Resolved by modal_jobs/train.py from {job['config_source']} for run {job['run']}.\n"
              "JSON is YAML 1.2, which Halo reads (halo/configs/parser.py:128-130).")
    Path(lay.config).write_text(lib.dump_config(job["config"], header), encoding="utf-8")

    record: dict = {
        "run": job["run"], "method": job["method"], "halo_method": lib.METHODS[job["method"]].halo,
        "gpu_requested": job["gpu"], "gpu": lib.gpu_name(), "image": lib.IMAGES[lib.GPU_ARCH[job["gpu"]]],
        "sinks": job["sinks"], "attn_implementation": job["config"]["attn_implementation"],
        "config_source": job["config_source"], "config": lay.config, "config_values": job["config"],
        "cli_overrides": job["cli_overrides"], "dataset": dataset, "dataset_sha256": got,
        "dataset_label": job.get("dataset_label"), "git": job.get("git"), "local_command": job.get("local_command"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    def save_record() -> None:
        Path(lay.run_json).write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        volume.commit()

    # 1. Render check on the exact file the run trains on.
    rc_argv = lib.render_check_argv(dataset, lay.render_report, python=sys.executable)
    p = _sh(rc_argv, cwd=lib.REMOTE_GUARD, env={"PYTHONPATH": lib.REMOTE_GUARD}, timeout=3600)
    record["render_check"] = {"command": lib.shell_line(rc_argv), "rc": p.returncode, "stdout": p.stdout[-4000:],
                              "stderr": p.stderr[-4000:]}
    try:
        report = json.loads(Path(lay.render_report).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {}
    problems = lib.length_problems(report, job["config"], job["method"]) if report else ["render_check wrote no report"]
    record["render_check"]["problems"] = problems
    if problems and not job.get("skip_length_check"):
        record["status"] = "refused"
        save_record()
        raise SystemExit("refusing to train: " + "; ".join(problems))

    # 2. SFT: Halo's own loss mask on the exact rows (the analysis channel trains only under transformers 5's
    #    reasoning aliasing; the scripted tool call of tool-output rows must not train).
    if job["method"] == "sft":
        mc_argv = lib.mask_check_argv(dataset, lay.config, lib.REMOTE_ROOT, lay.mask_report, python=sys.executable)
        p = _sh(mc_argv, cwd=lib.REMOTE_GUARD, env={"PYTHONPATH": lib.REMOTE_GUARD}, timeout=3600)
        try:
            mreport = json.loads(Path(lay.mask_report).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mreport = {}
        mproblems = lib.mask_problems(mreport)
        record["mask_check"] = {"command": lib.shell_line(mc_argv), "rc": p.returncode, "stdout": p.stdout[-4000:],
                                "stderr": p.stderr[-4000:], "problems": mproblems,
                                "counts": mreport.get("counts"), "transformers": mreport.get("transformers_version")}
        if mproblems or p.returncode != 0:
            record["status"] = "refused"
            save_record()
            raise SystemExit("refusing to train: " + "; ".join(mproblems or [f"halo_mask_check exited {p.returncode}"]))

    # 2b. DPO: Halo's own preference render and pair tokenization on the exact rows (a tool-call reply must train
    #     through <|call|> with nothing appended: the configs must list <|call|> as a terminator).
    if job["method"] == "dpo":
        mc_argv = lib.mask_check_argv(dataset, lay.config, lib.REMOTE_ROOT, lay.mask_report, python=sys.executable,
                                      fmt="dpo")
        p = _sh(mc_argv, cwd=lib.REMOTE_GUARD, env={"PYTHONPATH": lib.REMOTE_GUARD}, timeout=3600)
        try:
            mreport = json.loads(Path(lay.mask_report).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mreport = {}
        mproblems = lib.dpo_mask_problems(mreport)
        record["mask_check"] = {"command": lib.shell_line(mc_argv), "rc": p.returncode, "stdout": p.stdout[-4000:],
                                "stderr": p.stderr[-4000:], "problems": mproblems, "counts": mreport.get("counts"),
                                "eos_tokens": mreport.get("eos_tokens"),
                                "transformers": mreport.get("transformers_version")}
        if mproblems or p.returncode != 0:
            record["status"] = "refused"
            save_record()
            raise SystemExit("refusing to train: " + "; ".join(mproblems or [f"halo_mask_check exited {p.returncode}"]))

    # 3. Offline GRPO: the advantage method the config names may come from HALO_PATCHES.
    if lib.needs_halo_patches(job["config"]):
        try:
            record["halo_patches"] = lib.apply_halo_patches(Path(lib.REMOTE_ROOT))
        except RuntimeError as exc:
            record["status"] = "refused"
            record["halo_patches"] = {"error": str(exc)}
            save_record()
            raise SystemExit(f"refusing to train: {exc}") from exc

    # 4. Train.
    argv = lib.launch_argv(job["method"], lay.config, lib.REMOTE_ROOT, job["cli_overrides"])
    record["command"] = lib.shell_line(argv)
    record["status"] = "running"
    save_record()
    print("+", record["command"], flush=True)
    t0 = time.monotonic()
    last_commit = t0
    with open(lay.log, "w", encoding="utf-8") as log, lib.GpuMemorySampler(interval_s=2.0) as mem:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                cwd=lib.REMOTE_ROOT)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            if time.monotonic() - last_commit > COMMIT_EVERY_S:
                log.flush()
                volume.commit()             # checkpoints so far survive a timeout or preemption
                last_commit = time.monotonic()
        rc = proc.wait()
    record.update({
        "returncode": rc, "wall_time_s": round(time.monotonic() - t0, 1), "peak_gpu_memory_mib": mem.peak_mib,
        "gpu_memory_samples": mem.samples, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    adapter = lib.latest_adapter_dir(Path(lay.output_dir))
    record["adapter_dir"] = str(adapter) if adapter else None
    if adapter:
        errors, warnings = lib.adapter_problems(adapter)
        record["adapter_check"] = {"errors": errors, "warnings": warnings}
        prov = adapter / "training_provenance.json"
        record["training_provenance"] = json.loads(prov.read_text()) if prov.is_file() else None
    record["status"] = "ok" if rc == 0 and adapter else "failed"

    # 5. Optional private upload.
    if job.get("hub_repo") and record["status"] == "ok":
        try:
            record["hub"] = lib.upload_adapter_private(
                HfApi(token=os.environ.get("HF_TOKEN")), job["hub_repo"], str(adapter),
                commit_message=f"guard {job['method']} adapter, run {job['run']}")
        except Exception as exc:       # noqa: BLE001 - recorded; the checkpoint stays on the Volume
            record["hub"] = {"repo_id": job["hub_repo"], "error": repr(exc)}
    save_record()
    return {k: record.get(k) for k in ("run", "status", "returncode", "wall_time_s", "peak_gpu_memory_mib", "gpu",
                                       "command", "adapter_dir", "adapter_check", "hub")}


_fn_kwargs = {"volumes": {lib.VOL: volume}, "secrets": [hf_secret], "timeout": TRAIN_TIMEOUT_S}


@app.function(image=hopper_image, gpu="H100", **_fn_kwargs)
def train_hopper(job: dict) -> dict:
    """H100 by default; H200 through ``with_options(gpu="H200")``."""
    return _train(job)


@app.function(image=blackwell_image, gpu="B200", **_fn_kwargs)
def train_blackwell(job: dict) -> dict:
    return _train(job)


@app.function(image=hopper_image, volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=MERGE_TIMEOUT_S,
              cpu=8, memory=65536)
def merge_adapter(run: str, adapter: str = "", base_revision: str = lib.MODEL_REVISION) -> dict:
    """Streaming merge of the run's adapter into the base (agent-docs/optimization/peft.md:695-696: an attention
    adapter over gpt-oss's MXFP4 release merges, since every tensor it rewrites is stored as a float)."""
    _require_halo_root()
    _mkdirs()
    volume.reload()
    lay = lib.RunLayout(lib.check_run_name(run))
    src = Path(adapter) if adapter else lib.latest_adapter_dir(Path(lay.output_dir))
    if src is None or not (src / "adapter_config.json").is_file():
        raise SystemExit(f"no adapter under {lay.output_dir}")
    out = Path(lay.merged_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    argv = ["halo", "run", "merge-peft-adapters", "--root", lib.REMOTE_ROOT, "--",
            "--adapter_dir", str(src), "--output_dir", str(out), "--streaming", "--base_revision", base_revision]
    t0 = time.monotonic()
    p = subprocess.run(argv, capture_output=True, text=True, cwd=lib.REMOTE_ROOT)
    rec = {"command": lib.shell_line(argv), "returncode": p.returncode, "wall_time_s": round(time.monotonic() - t0, 1),
           "adapter_dir": str(src), "merged_dir": str(out), "log_tail": (p.stdout + p.stderr)[-8000:]}
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "merge.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(rec["log_tail"])
    if p.returncode != 0:
        raise SystemExit(f"merge failed ({p.returncode})")
    return {k: rec[k] for k in ("command", "returncode", "wall_time_s", "adapter_dir", "merged_dir")}


def _upload_dataset(local: Path) -> tuple[str, str, dict]:
    """Check, then upload under a content-addressed name with its label sidecar; returns (path in the container,
    sha256, label). Refuses a file without its red-teaming label or with a content-rule violation."""
    problems = check_data_file(local)
    if problems:
        raise SystemExit(f"{local}: " + "; ".join(problems[:10]))
    digest = lib.sha256_file(local)
    rel = lib.dataset_volume_path(local, digest)
    lp = label_path(local)
    label = json.loads(lp.read_text(encoding="utf-8"))
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(local), rel)
        batch.put_file(str(lp), str(label_path(rel)))
    return f"{lib.VOL}{rel}", digest, label


@app.local_entrypoint()
def main(method: str, dataset: str, gpu: str = "H100", run: str = "", sinks: str = "", model: str = "",
         model_revision: str = "", max_steps: int = 0, overrides: str = "", hub_repo: str = "", timeout_h: float = 0.0,
         skip_length_check: bool = False) -> None:
    """--overrides takes comma-separated key=value pairs written into the config (scalars only; no Hub keys).
    --model: a merged checkpoint (vol:/checkpoints/<run>/merged) or a Hub repo; --model-revision pins a Hub repo."""
    if _HALO_ROOT_ERROR:
        raise SystemExit(_HALO_ROOT_ERROR)
    if method not in lib.METHODS:
        raise SystemExit(f"--method {method!r}: one of {sorted(lib.METHODS)}")
    if gpu not in lib.GPU_ARCH:
        raise SystemExit(f"--gpu {gpu!r}: one of {sorted(lib.GPU_ARCH)}")
    m = lib.METHODS[method]
    run = lib.check_run_name(run or lib.default_run_name(method))
    lay = lib.RunLayout(run)
    pairs = [lib.parse_override(kv) for kv in overrides.split(",") if kv.strip()]
    cli_overrides = [("max_steps", int(max_steps))] if max_steps > 0 else []

    vol_path = lib.parse_volume_path(dataset)
    if vol_path is not None:
        ds_path, ds_sha, ds_label = f"{lib.VOL}{vol_path}", "", None
    else:
        local = Path(dataset).expanduser().resolve()
        if not local.is_file():
            raise SystemExit(f"--dataset {dataset}: no such file")
        ds_path, ds_sha, ds_label = "", lib.sha256_file(local), None

    config_path = REPO_ROOT / m.config
    try:
        cfg = lib.resolve_config(lib.load_config(config_path), dataset=ds_path or "/pending-upload",
                                 output_dir=lay.output_dir, gpu=gpu, sinks=sinks or None, model=model or None,
                                 model_revision=model_revision or None, overrides=pairs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if lib.needs_halo_patches(cfg):
        patch_problems = lib.check_halo_patches(_HALO_ROOT)
        if patch_problems:
            raise SystemExit(f"HALO_ROOT={_HALO_ROOT}: " + "; ".join(patch_problems))
    if vol_path is None:
        ds_path, ds_sha, ds_label = _upload_dataset(local)
        cfg["dataset"] = ds_path
        print(f"dataset uploaded: {local} -> {lib.VOLUME_NAME}:{ds_path[len(lib.VOL):]} (sha256 {ds_sha})")

    job = {
        "run": run, "method": method, "gpu": gpu, "sinks": "reset" if cfg["reset_sinks"] else "live",
        "config": cfg, "config_source": m.config, "cli_overrides": cli_overrides,
        "dataset_sha256": ds_sha, "dataset_label": ds_label, "hub_repo": hub_repo or None,
        "skip_length_check": skip_length_check,
        "git": {"guard": lib.git_info(REPO_ROOT), "halo": lib.git_info(_HALO_ROOT) if _HALO_ROOT else None},
        "local_command": lib.shell_line(["modal", *sys.argv[1:]]),
    }
    fn = train_blackwell if lib.GPU_ARCH[gpu] == "blackwell" else train_hopper
    opts: dict = {}
    if gpu == "H200":
        opts["gpu"] = "H200"
    if timeout_h:
        opts["timeout"] = int(min(timeout_h * 3600, TRAIN_TIMEOUT_S))
    if opts:
        fn = fn.with_options(**opts)
    print(f"run {run}: {method} on {gpu} ({lib.IMAGES[lib.GPU_ARCH[gpu]]}), sinks={job['sinks']}, "
          f"attn={cfg['attn_implementation']}, output {lib.VOLUME_NAME}:{lay.output_dir[len(lib.VOL):]}")
    result = fn.remote(job)
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") != "ok":
        raise SystemExit(1)

