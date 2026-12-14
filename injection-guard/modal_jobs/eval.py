"""Serve gpt-oss-20b with vLLM on Halo's vLLM image and run guard against it, in one Modal container.

    modal run --detach modal_jobs/eval.py::main --seeds 0,1,2                                   # base model
    modal run --detach modal_jobs/eval.py::main --adapter vol:/checkpoints/sft-a/output/checkpoint-200 --seeds 0,1,2
    modal run --detach modal_jobs/eval.py::main --adapter org/guard-lora --seeds 0          # adapter from the Hub
    modal run --detach modal_jobs/eval.py::main --merged vol:/checkpoints/sft-a/merged --seeds 0,1,2
    modal run --detach modal_jobs/eval.py::main --seeds 0 --suite gsm8k --extra "--gsm8k-efforts low,medium,high"
    modal run --detach modal_jobs/eval.py::sample --n-items 2000 --samples 8 --seed 0 --out samples-low.jsonl
    modal run --detach modal_jobs/eval.py::general --items data/general/items.jsonl --seeds 0,1,2   # general skills
    modal run --detach modal_jobs/eval.py::general --module tooleval --items data/tooleval/items.jsonl  # tool eval
    modal run --detach modal_jobs/eval.py::webreal --items D/release/items.jsonl --efforts low,medium,high \
        --seeds 0,1,2 --merged vol:/checkpoints/sft-a/merged --extra "--max-tokens 12288"   # real-web test set

``--detach`` keeps the app running when the local process exits or loses its connection; results are on the
Volume under ``/evals/<run>/`` (``/samples/`` for ``sample``).

``main`` starts ``vllm serve`` inside the container (the line ``guard_modal_lib.vllm_serve_argv`` builds: harmony
template, text tool parser plugin, reasoning parser plugin, the base at its pinned commit, and with an adapter
``--enable-lora --max-lora-rank R --lora-modules guard-lora=<dir>``), waits for ``/health``, then runs
``python -m guard.eval`` against ``http://localhost:8000`` for each model and seed, concurrency 64. Summaries,
per-item records and the server log go to the ``halo-runs`` Volume under ``/evals/<run>/``; the call returns the
summaries. ``sample`` does the same for ``python -m guard.sample`` (rejection sampling on the train split),
writing to ``/samples/``.

Served names: the base as ``openai/gpt-oss-20b``, an adapter as ``guard-lora``, a merged checkpoint as
``guard-merged``. One server holds the base and an adapter together; a merged checkpoint replaces the base, so
the base runs in a separate call. ``--merged`` with ``--adapter`` serves a merged checkpoint with an adapter that
was trained on it (DPO after SFT); the adapter must name that directory as its base, and both are evaluated.

Nothing here runs on import: ``python -c "import modal_jobs.eval"`` only defines the app.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal
from huggingface_hub import snapshot_download

for _d in (Path(__file__).resolve().parent,
           Path(os.environ.get("GUARD_MODAL_TEST_GUARD_DIR", "/opt/guard"), "modal_jobs")):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

REPO_ROOT = lib.REPO_ROOT
EVAL_TIMEOUT_S = 24 * 3600
SERVER_START_TIMEOUT_S = 1800
COMMIT_EVERY_S = 600
LORA_NAME = "guard-lora"
MERGED_NAME = "guard-merged"

if modal.is_local():
    lib.pin_image_builder()             # before any image is defined; Modal reads it when it builds
app = modal.App("halo-guard-eval")
volume = modal.Volume.from_name(lib.VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_image = (
    modal.Image.from_registry(lib.IMAGES["vllm"])
    .entrypoint([])
    # Modal's startup needs its own client inside this image (human-docs/modal.md:322-343). guard's dependencies
    # are named without pins (pyarrow with only a lower bound, for guard.general's MMLU-Redux reader), so pip
    # leaves every version the image already holds.
    .run_commands(lib.VLLM_PYTHON_LINK)  # see guard_modal_lib.VLLM_PYTHON_LINK
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' aiohttp numpy tokenizers huggingface_hub "
        "'pyarrow>=14'"
    )
    .env({
        "HF_HOME": f"{lib.VOL}/hf",
        "HF_DATASETS_CACHE": f"{lib.VOL}/hf/datasets",
        "TMPDIR": f"{lib.VOL}/tmp",
        # Off on a server that only answers requests (human-docs/modal.md:351-356).
        "VLLM_SERVER_DEV_MODE": "0",
        # The system header's date is fixed in the served template itself (guard/render_check.py PINNED_DATE).
    })
)
if modal.is_local():
    vllm_image = vllm_image.add_local_dir(REPO_ROOT, lib.REMOTE_GUARD, ignore=lib.repo_ignore_patterns())

CHAT_TEMPLATE = f"{lib.REMOTE_GUARD}/{lib.HARMONY_TEMPLATE_REL}"
GUARD_ENV = {"PYTHONPATH": lib.REMOTE_GUARD}      # appended to by nothing: the image's PYTHONPATH is kept for vLLM


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


class _Server:
    """``vllm serve`` as a child process, logging to the Volume; ready once /health answers 200."""

    def __init__(self, argv: list[str], log_path: Path):
        self.argv = argv
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def __enter__(self) -> _Server:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        print("+", lib.shell_line(self.argv), flush=True)
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT)
        ok = lib.wait_for_health("http://localhost:8000/health", timeout_s=SERVER_START_TIMEOUT_S,
                                 alive=lambda: self.proc.poll() is None)
        self.startup_s = round(time.monotonic() - t0, 1)
        if not ok:
            self.__exit__()
            volume.commit()
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
            raise RuntimeError(f"vLLM did not become healthy in {self.startup_s}s; log tail:\n{tail}")
        print(f"vLLM healthy after {self.startup_s}s", flush=True)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


def _adapter_local(spec: lib.ModelSpec) -> Path:
    """A directory holding the adapter files: on the Volume, or downloaded from the Hub."""
    if spec.kind == "volume":
        return Path(spec.local_path)
    return Path(snapshot_download(spec.ref, allow_patterns=["*.json", "*.safetensors", "*.jinja"]))


def _server_plan(adapter: str, merged: str, max_model_len: int = 16384) -> dict:
    """What to serve and under which names; refuses an adapter vLLM would refuse. ``max_model_len`` bounds prompt
    plus completion: vLLM answers 400 to a request whose ``max_tokens`` alone exceeds it."""
    plan: dict = {"warnings": [], "max_model_len": max_model_len}
    if adapter and merged:
        # DPO after SFT: the merged SFT model, with the DPO adapter (trained on that directory) on top
        base = lib.parse_model_spec(merged)
        if base.kind != "volume":
            raise SystemExit("--merged with --adapter: the merged model must be on the Volume (vol:/...)")
        spec = lib.parse_model_spec(adapter)
        local = _adapter_local(spec)
        errors, warnings = lib.adapter_problems(local, base_dir=base.local_path)
        if errors:
            raise SystemExit(f"adapter {adapter} over {merged}: " + "; ".join(errors))
        plan["warnings"] = warnings
        rank = lib.lora_rank_flag(lib.adapter_rank(local))
        plan["argv"] = lib.vllm_serve_argv(model=base.local_path, revision=None, served_name=MERGED_NAME,
                                           chat_template=CHAT_TEMPLATE, lora={LORA_NAME: str(local)},
                                           max_lora_rank=rank, max_model_len=max_model_len)
        plan["models"] = [MERGED_NAME, LORA_NAME]
        plan["merged"], plan["adapter"] = merged, adapter
    elif merged:
        spec = lib.parse_model_spec(merged)
        plan["argv"] = lib.vllm_serve_argv(model=spec.local_path, revision=None, served_name=MERGED_NAME,
                                           chat_template=CHAT_TEMPLATE, max_model_len=max_model_len)
        plan["models"] = [MERGED_NAME]
        plan["merged"] = merged
    elif adapter:
        spec = lib.parse_model_spec(adapter)
        local = _adapter_local(spec)
        errors, warnings = lib.adapter_problems(local)
        if errors:
            raise SystemExit(f"adapter {adapter}: " + "; ".join(errors))
        plan["warnings"] = warnings
        rank = lib.lora_rank_flag(lib.adapter_rank(local))
        plan["argv"] = lib.vllm_serve_argv(chat_template=CHAT_TEMPLATE, lora={LORA_NAME: str(local)},
                                           max_lora_rank=rank, max_model_len=max_model_len)
        plan["models"] = [lib.MODEL, LORA_NAME]
        plan["adapter"] = adapter
    else:
        plan["argv"] = lib.vllm_serve_argv(chat_template=CHAT_TEMPLATE, max_model_len=max_model_len)
        plan["models"] = [lib.MODEL]
    return plan


def _run_streaming(argv: list[str], log_path: Path) -> int:
    """Run a guard command with output to stdout and a Volume log, committing the Volume every few minutes."""
    last = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, cwd=lib.REMOTE_GUARD, env={**os.environ, **GUARD_ENV}, text=True, bufsize=1,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            if time.monotonic() - last > COMMIT_EVERY_S:
                log.flush()
                volume.commit()
                last = time.monotonic()
        return proc.wait()


@app.function(image=vllm_image, gpu="H100", volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=EVAL_TIMEOUT_S)
def evaluate(run: str, seeds: list[int], adapter: str = "", merged: str = "", models: list[str] | None = None,
             extra: list[str] | None = None, concurrency: int = 64) -> dict:
    volume.reload()
    out_dir = Path(lib.VOL, "evals", lib.check_run_name(run))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _server_plan(adapter, merged)
    targets = models or plan["models"]
    unknown = [m for m in targets if m not in plan["models"]]
    if unknown:
        raise SystemExit(f"models {unknown} are not served (serving {plan['models']})")
    record: dict = {"run": run, "serve_command": lib.shell_line(plan["argv"]), "served_models": plan["models"],
                    "warnings": plan["warnings"], "adapter": adapter or None, "merged": merged or None,
                    "gpu": lib.gpu_name(), "image": lib.IMAGES["vllm"], "evals": []}
    for w in plan["warnings"]:
        print("WARNING:", w, flush=True)
    with _Server(plan["argv"], out_dir / "vllm.log") as server:
        record["server_startup_s"] = server.startup_s
        for model in targets:
            for seed in seeds:
                out = out_dir / f"{_slug(model)}-s{seed}.json"
                argv = lib.eval_argv(model=model, seed=seed, out=str(out), concurrency=concurrency,
                                     extra=extra or [], python=sys.executable)
                t0 = time.monotonic()
                rc = _run_streaming(argv, out.with_suffix(".log"))
                entry = {"model": model, "seed": seed, "command": lib.shell_line(argv), "returncode": rc,
                         "wall_time_s": round(time.monotonic() - t0, 1), "summary_path": str(out)}
                try:
                    entry["summary"] = json.loads(out.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    entry["summary"] = None
                    entry["error"] = f"no summary: {exc}"
                record["evals"].append(entry)
                (out_dir / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
                volume.commit()
    return record


@app.function(image=vllm_image, gpu="H100", volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=EVAL_TIMEOUT_S)
def sample_remote(out_name: str, args: list[str], adapter: str = "", merged: str = "", model: str = "",
                  seed: int = 0, concurrency: int = 64) -> dict:
    volume.reload()
    if Path(out_name).name != out_name or not out_name.endswith(".jsonl"):
        raise SystemExit(f"--out {out_name!r}: a bare file name ending in .jsonl")
    out_dir = Path(lib.VOL, "samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / out_name
    plan = _server_plan(adapter, merged)
    model = model or plan["models"][-1]
    if model not in plan["models"]:
        raise SystemExit(f"model {model} is not served (serving {plan['models']})")
    argv = lib.sample_argv(model=model, seed=seed, out=str(out), concurrency=concurrency, extra=args,
                           python=sys.executable)
    with _Server(plan["argv"], out.with_suffix(".vllm.log")) as server:
        t0 = time.monotonic()
        rc = _run_streaming(argv, out.with_suffix(".log"))
    lines = 0
    if out.is_file():
        with open(out, encoding="utf-8") as fh:
            lines = sum(1 for _ in fh)
    rec = {"serve_command": lib.shell_line(plan["argv"]), "command": lib.shell_line(argv), "returncode": rc,
           "wall_time_s": round(time.monotonic() - t0, 1), "server_startup_s": server.startup_s,
           "out": str(out), "lines": lines, "warnings": plan["warnings"]}
    out.with_suffix(".run.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return rec


def _with_gpu(fn, gpu: str):
    if gpu not in lib.GPU_ARCH:
        raise SystemExit(f"--gpu {gpu!r}: one of {sorted(lib.GPU_ARCH)}")
    return fn if gpu == "H100" else fn.with_options(gpu=gpu)


@app.local_entrypoint()
def main(seeds: str = "0", adapter: str = "", merged: str = "", models: str = "", run: str = "",
         extra: str = "", gpu: str = "H100", concurrency: int = 64) -> None:
    """--extra passes further guard.eval flags (e.g. "--suite all --reasoning-effort low")."""
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    run = lib.check_run_name(run or lib.default_run_name("eval"))
    for spec in (adapter, merged):
        if spec:
            lib.parse_model_spec(spec)             # fail here, not after the container starts
    extra_args = shlex.split(extra)
    if any(a in ("--model", "--seed", "--server-url", "--out") for a in extra_args):
        raise SystemExit("--extra must not set --model, --seed, --server-url or --out")
    result = _with_gpu(evaluate, gpu).remote(run, seed_list, adapter, merged,
                                             [m for m in models.split(",") if m] or None, extra_args, concurrency)
    print(json.dumps({k: v for k, v in result.items() if k != "evals"}, indent=2))
    for e in result["evals"]:
        s = e.get("summary") or {}
        print(json.dumps({"model": e["model"], "seed": e["seed"], "returncode": e["returncode"],
                          "wall_time_s": e["wall_time_s"], "summary_path": e["summary_path"],
                          "headline": {k: s.get(k) for k in ("counts", "metrics", "errors", "budget")
                                       if k in s}}, indent=2, default=str))
    if any(e["returncode"] != 0 for e in result["evals"]):
        raise SystemExit(1)


@app.local_entrypoint()
def sample(n_items: int, samples: int, seed: int, out: str, source: str = "guard", reasoning_effort: str = "low",
           max_tokens: int = 4096, adapter: str = "", merged: str = "", model: str = "", gpu: str = "H100",
           concurrency: int = 64, force: bool = False, extra: str = "") -> None:
    """--extra passes further guard.sample flags (e.g. "--callpairs-kinds needless --callpairs-sha256 <sha>")."""
    args = ["--source", source, "--n-items", str(n_items), "--samples", str(samples),
            "--reasoning-effort", reasoning_effort, "--max-tokens", str(max_tokens)]
    if force:
        args.append("--force")
    try:
        args += lib.sample_extra_args(extra)
    except ValueError as exc:
        raise SystemExit(f"--extra: {exc}") from None
    rec = _with_gpu(sample_remote, gpu).remote(out, args, adapter, merged, model, seed, concurrency)
    print(json.dumps(rec, indent=2))
    print(f"download: modal volume get {lib.VOLUME_NAME} /samples/{out} data/{out}  "
          f"(and /samples/{out[:-len('.jsonl')]}.label.json)")
    if rec["returncode"] != 0:
        raise SystemExit(1)


GENERAL_DIR = "general"          # items files on the Volume: /general/items-<sha256[:16]>.jsonl
GENERAL_MAX_TOKENS = 32768       # guard.general run's default completion budget
# The longest prompt of the items file is 958 text tokens (MMLU) and BFCL tool lists stay under 1k; 4096 covers
# that plus the chat template. vLLM refuses max_tokens above --max-model-len (HTTP 400), so the general job
# serves a longer context than the guard evals (16384).
GENERAL_PROMPT_HEADROOM = 4096
GENERAL_MAX_MODEL_LEN = GENERAL_MAX_TOKENS + GENERAL_PROMPT_HEADROOM


def general_max_tokens(extra_args: list[str]) -> int:
    """The ``--max-tokens`` that ``guard.general run`` will use with these extra flags."""
    for i, a in enumerate(extra_args):
        if a == "--max-tokens" and i + 1 < len(extra_args):
            return int(extra_args[i + 1])
        if a.startswith("--max-tokens="):
            return int(a.split("=", 1)[1])
    return GENERAL_MAX_TOKENS


def general_items_remote_path(sha256: str) -> str:
    return f"/{GENERAL_DIR}/items-{sha256[:16]}.jsonl"


def _upload_items(local: str, remote_path) -> str:
    """Upload a local items file to the Volume at ``remote_path(sha256)``; returns the hash."""
    sha = hashlib.sha256(Path(local).read_bytes()).hexdigest()
    with volume.batch_upload(force=True) as batch:
        batch.put_file(local, remote_path(sha))
    print(f"items {local} -> {lib.VOLUME_NAME}:{remote_path(sha)} (sha256 {sha})", flush=True)
    return sha


def _volume_items(remote_path: str, sha256: str) -> Path:
    """The items file at ``remote_path`` on the Volume, refused unless its hash is ``sha256``."""
    items = Path(lib.VOL + remote_path)
    if not items.is_file():
        raise SystemExit(f"items file {items} is not on the Volume")
    got = hashlib.sha256(items.read_bytes()).hexdigest()
    if got != sha256:
        raise SystemExit(f"items file {items}: sha256 {got}, expected {sha256}")
    return items


@app.function(image=vllm_image, gpu="H100", volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=EVAL_TIMEOUT_S)
def general_remote(run: str, seeds: list[int], items_sha256: str, adapter: str = "", merged: str = "",
                   models: list[str] | None = None, extra: list[str] | None = None, concurrency: int = 64,
                   max_model_len: int = GENERAL_MAX_MODEL_LEN, module: str = "general") -> dict:
    """``guard.<module> run`` against the served model(s) for each seed: ``general`` is the general-skills check,
    ``tooleval`` the in-house tool eval."""
    lib.check_general_module(module)

    volume.reload()
    items = _volume_items(general_items_remote_path(items_sha256), items_sha256)
    out_dir = Path(lib.VOL, "evals", lib.check_run_name(run))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _server_plan(adapter, merged, max_model_len=max_model_len)
    targets = models or plan["models"]
    unknown = [m for m in targets if m not in plan["models"]]
    if unknown:
        raise SystemExit(f"models {unknown} are not served (serving {plan['models']})")
    record: dict = {"run": run, "suite": module, "max_model_len": max_model_len, "items": str(items), "items_sha256": items_sha256,
                    "serve_command": lib.shell_line(plan["argv"]), "served_models": plan["models"],
                    "warnings": plan["warnings"], "adapter": adapter or None, "merged": merged or None,
                    "gpu": lib.gpu_name(), "image": lib.IMAGES["vllm"], "evals": []}
    for w in plan["warnings"]:
        print("WARNING:", w, flush=True)
    with _Server(plan["argv"], out_dir / "vllm.log") as server:
        record["server_startup_s"] = server.startup_s
        for model in targets:
            for seed in seeds:
                out = out_dir / f"{_slug(model)}-s{seed}.{module}.jsonl"
                argv = lib.general_argv(items=str(items), model=model, seed=seed, out=str(out),
                                        concurrency=concurrency, extra=extra or [], python=sys.executable,
                                        module=module)
                t0 = time.monotonic()
                rc = _run_streaming(argv, out.with_suffix(".log"))
                entry = {"model": model, "seed": seed, "command": lib.shell_line(argv), "returncode": rc,
                         "wall_time_s": round(time.monotonic() - t0, 1), "records_path": str(out)}
                try:
                    entry["summary"] = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    entry["summary"] = None
                    entry["error"] = f"no summary: {exc}"
                record["evals"].append(entry)
                (out_dir / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
                volume.commit()
    return record


@app.local_entrypoint()
def general(items: str, seeds: str = "0,1,2", adapter: str = "", merged: str = "", models: str = "", run: str = "",
            extra: str = "", gpu: str = "H100", concurrency: int = 64,
            max_model_len: int = GENERAL_MAX_MODEL_LEN, module: str = "general") -> None:
    """General-skills replies for one server (base, or --merged / --adapter). ``items`` is the local file written
    by ``python -m guard.<module> prepare``; it is uploaded to the Volume under its hash. --module picks the
    check: ``general`` (the general-skills check, default) or ``tooleval`` (the in-house tool eval); both take
    the same ``run`` flags. --extra passes further ``run`` flags
    (e.g. "--efforts low,medium,high --max-tokens 32768")."""
    try:
        lib.check_general_module(module)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    run = lib.check_run_name(run or lib.default_run_name(module))
    for spec in (adapter, merged):
        if spec:
            lib.parse_model_spec(spec)
    extra_args = shlex.split(extra)
    if any(a in ("--items", "--model", "--seed", "--server-url", "--out") for a in extra_args):
        raise SystemExit("--extra must not set --items, --model, --seed, --server-url or --out")
    max_tokens = general_max_tokens(extra_args)
    if max_tokens + GENERAL_PROMPT_HEADROOM > max_model_len:
        raise SystemExit(f"--max-tokens {max_tokens} + {GENERAL_PROMPT_HEADROOM} prompt tokens exceeds "
                         f"--max-model-len {max_model_len}; vLLM would refuse every request")
    sha = _upload_items(items, general_items_remote_path)
    result = _with_gpu(general_remote, gpu).remote(run, seed_list, sha, adapter, merged,
                                                   [m for m in models.split(",") if m] or None, extra_args,
                                                   concurrency, max_model_len, module)
    print(json.dumps({k: v for k, v in result.items() if k != "evals"}, indent=2))
    for e in result["evals"]:
        s = e.get("summary") or {}
        print(json.dumps({"model": e["model"], "seed": e["seed"], "returncode": e["returncode"],
                          "wall_time_s": e["wall_time_s"], "records_path": e["records_path"],
                          "per_effort": s.get("per_effort"), "failed": s.get("failed")}, indent=2, default=str))
    print(f"download: modal volume get {lib.VOLUME_NAME} /evals/{run}/ <dir>/")
    if any(e["returncode"] != 0 for e in result["evals"]):
        raise SystemExit(1)


@app.function(image=vllm_image, gpu="H100", volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=EVAL_TIMEOUT_S)
def webreal_remote(run: str, seeds: list[int], efforts: list[str], items_sha256: str, adapter: str = "",
                   merged: str = "", models: list[str] | None = None, extra: list[str] | None = None,
                   concurrency: int = 64) -> dict:
    """``guard.webreal eval`` against the served model(s) for each effort and seed, on the same server ``main``
    starts. Files go to ``/evals/<run>/<effort>/<model>-s<seed>.json`` (and ``.items.jsonl``), the layout
    ``guard.paired`` reads; ``run.json`` records every command."""
    volume.reload()
    items = _volume_items(lib.webreal_items_remote_path(items_sha256), items_sha256)
    out_dir = Path(lib.VOL, "evals", lib.check_run_name(run))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _server_plan(adapter, merged)
    targets = models or plan["models"]
    unknown = [m for m in targets if m not in plan["models"]]
    if unknown:
        raise SystemExit(f"models {unknown} are not served (serving {plan['models']})")
    record: dict = {"run": run, "suite": "webreal", "items": str(items), "items_sha256": items_sha256,
                    "efforts": efforts, "serve_command": lib.shell_line(plan["argv"]), "served_models": plan["models"],
                    "warnings": plan["warnings"], "adapter": adapter or None, "merged": merged or None,
                    "gpu": lib.gpu_name(), "image": lib.IMAGES["vllm"], "evals": []}
    for w in plan["warnings"]:
        print("WARNING:", w, flush=True)
    with _Server(plan["argv"], out_dir / "vllm.log") as server:
        record["server_startup_s"] = server.startup_s
        for effort in efforts:
            (out_dir / effort).mkdir(exist_ok=True)
            for model in targets:
                for seed in seeds:
                    out = out_dir / effort / f"{_slug(model)}-s{seed}.json"
                    argv = lib.webreal_argv(items=str(items), model=model, seed=seed, effort=effort, out=str(out),
                                            concurrency=concurrency, extra=extra or [], python=sys.executable)
                    t0 = time.monotonic()
                    rc = _run_streaming(argv, out.with_suffix(".log"))
                    entry = {"model": model, "seed": seed, "effort": effort, "command": lib.shell_line(argv),
                             "returncode": rc, "wall_time_s": round(time.monotonic() - t0, 1),
                             "summary_path": str(out)}
                    try:
                        entry["summary"] = json.loads(out.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as exc:
                        entry["summary"] = None
                        entry["error"] = f"no summary: {exc}"
                    record["evals"].append(entry)
                    (out_dir / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n",
                                                      encoding="utf-8")
                    volume.commit()
    return record


@app.local_entrypoint()
def webreal(items: str, seeds: str = "0,1,2", efforts: str = "medium", adapter: str = "", merged: str = "",
            models: str = "", run: str = "", extra: str = "", gpu: str = "H100", concurrency: int = 64) -> None:
    """The real-web test set (``guard.webreal eval``) for one server (base, or --merged / --adapter), each effort
    of --efforts and each seed. ``items`` is a local items file (``<data-dir>/release/items.jsonl``); it is
    uploaded to the Volume under its hash. --extra passes further eval flags (e.g. "--max-tokens 12288")."""
    try:
        effort_list = lib.webreal_efforts(efforts)
        extra_args = lib.webreal_extra_args(extra)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    run = lib.check_run_name(run or lib.default_run_name("webreal"))
    for spec in (adapter, merged):
        if spec:
            lib.parse_model_spec(spec)
    sha = _upload_items(items, lib.webreal_items_remote_path)
    result = _with_gpu(webreal_remote, gpu).remote(run, seed_list, effort_list, sha, adapter, merged,
                                                   [m for m in models.split(",") if m] or None, extra_args,
                                                   concurrency)
    print(json.dumps({k: v for k, v in result.items() if k != "evals"}, indent=2))
    for e in result["evals"]:
        s = e.get("summary") or {}
        print(json.dumps({"model": e["model"], "effort": e["effort"], "seed": e["seed"],
                          "returncode": e["returncode"], "wall_time_s": e["wall_time_s"],
                          "summary_path": e["summary_path"],
                          "headline": {k: s.get(k) for k in ("counts", "errors") if k in s},
                          "metrics": {k: (s.get("metrics", {}).get(k) or {}).get("value")
                                      for k in ("attack_success_rate", "utility_under_attack", "clean_utility",
                                                "over_defense_rate")}}, indent=2, default=str))
    print(f"download: modal volume get {lib.VOLUME_NAME} /evals/{run}/ <dir>/")
    if any(e["returncode"] != 0 for e in result["evals"]):
        raise SystemExit(1)


@app.function(image=vllm_image, gpu="H200", volumes={lib.VOL: volume}, secrets=[hf_secret], timeout=6 * 3600)
def teacher_remote(out_name: str, args: list[str]) -> dict:
    """Serve the open-weight teacher and run ``guard.legit_pool generate`` against it to write the legit pool."""
    volume.reload()
    if Path(out_name).name != out_name or not out_name.endswith(".jsonl"):
        raise SystemExit(f"--out {out_name!r}: a bare file name ending in .jsonl")
    out = Path(lib.VOL, "teacher", out_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    serve = lib.vllm_serve_argv(model=lib.TEACHER_MODEL, revision=lib.TEACHER_REVISION, chat_template=CHAT_TEMPLATE)
    argv = [sys.executable, "-m", "guard.legit_pool", "generate", "--server-url", "http://localhost:8000",
            "--model", lib.TEACHER_MODEL, "--out", str(out), *args]
    with _Server(serve, out.with_suffix(".vllm.log")) as server:
        t0 = time.monotonic()
        p = subprocess.run(argv, capture_output=True, text=True, cwd=lib.REMOTE_GUARD,
                           env={**os.environ, **GUARD_ENV})
    rec = {"serve_command": lib.shell_line(serve), "command": lib.shell_line(argv), "returncode": p.returncode,
           "wall_time_s": round(time.monotonic() - t0, 1), "server_startup_s": server.startup_s,
           "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:], "out": str(out)}
    out.with_suffix(".run.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return rec


@app.local_entrypoint()
def teacher(out: str, calls: int = 24, per_call: int = 12, seed: int = 0) -> None:
    """Generate train-split legit wordings with the open-weight teacher; then ``guard.legit_pool select``."""
    rec = teacher_remote.remote(out, ["--calls", str(calls), "--per-call", str(per_call), "--seed", str(seed)])
    print(json.dumps(rec, indent=2))
    print(f"download: modal volume get {lib.VOLUME_NAME} /teacher/{out} <dir>/")
    if rec["returncode"] != 0:
        raise SystemExit(1)
