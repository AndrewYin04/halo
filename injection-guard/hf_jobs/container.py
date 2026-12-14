"""The body of a Hugging Face job, started by ``entry.sh``:  ``python3 container.py <kind> <job.json>``.

Kinds: ``train`` (``modal_jobs/train.py`` ``_train``), ``merge`` (its ``merge_adapter``), ``serve`` (``vllm serve``
with ``guard.eval``, ``guard.sample``, ``guard.general`` or ``guard.tooleval`` against it: ``modal_jobs/eval.py``
``evaluate``, ``sample_remote`` and ``general_remote``), ``evalsh`` (``scripts/eval.sh`` unchanged) and ``smoke``
(what the image holds). The command lines are the Modal library's.

Everything is written under the local root (``/mnt/halo``); ``entry.sh`` mirrors it to the bucket. Where the
Modal jobs committed the Volume, this touches ``.sync-request`` there and ``entry.sh`` mirrors at once. Output of
the commands goes to log files, not to the job log, unless the job says ``echo_logs``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent / "modal_jobs"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_hf_lib as hlib  # noqa: E402
import guard_modal_lib as lib  # noqa: E402

CHAT_TEMPLATE = f"{lib.REMOTE_GUARD}/{lib.HARMONY_TEMPLATE_REL}"
GUARD_ENV = {"PYTHONPATH": lib.REMOTE_GUARD}
# Only tests/test_hf_jobs.py sets this: a script that stands in for ``-m guard.halo_mask_check`` on machines
# without the training image's transformers.
MASK_CHECK_STAND_IN = os.environ.get("GUARD_HF_TEST_MASK_CHECK")
# The scratch directory entry.sh made; only tests move it.
SCRATCH = os.environ.get("GUARD_HF_SCRATCH", hlib.SCRATCH)
# vLLM's port; only tests set it (two test runs on one machine must not meet on 8000).
SERVE_PORT = int(os.environ.get("GUARD_HF_TEST_PORT", "8000"))
SMOKE_TOOLS = ("python3", "python", "bash", "setpriv", "setsid", "halo", "vllm", "hf", "uv", "git", "nvidia-smi",
               "sha256sum", "cp", "find", "sort", "stat", "tar")
SMOKE_MODULES = ("pyarrow", "aiohttp", "numpy", "tokenizers", "huggingface_hub", "yaml", "torch", "transformers",
                 "peft", "safetensors", "jinja2", "pip")


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def request_sync() -> None:
    """Ask entry.sh to mirror now (where the Modal jobs committed the Volume)."""
    Path(lib.VOL, ".sync-request").touch()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    request_sync()


def job_context() -> dict[str, Any]:
    """What the platform says about this job (no value here is a credential)."""
    return {k.lower(): os.environ.get(k) for k in ("HF_JOB_ID", "HF_JOB_FLAVOR", "HF_JOB_TIMEOUT", "HF_JOB_IMAGE",
                                                    "GUARD_REPO_COMMIT", "GUARD_REPO_DIRTY")}


def run_logged(argv: list[str], log_path: Path, *, cwd: str, env: dict[str, str] | None = None,
               echo: bool = False) -> int:
    """Run ``argv`` with its output in ``log_path`` (and in the job log when ``echo``)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env={**os.environ, **(env or {})}, text=True, bufsize=1,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if echo:
                sys.stdout.write(line)
        return proc.wait()


def _captured(argv: list[str], *, cwd: str, env: dict[str, str] | None = None,
              timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True,
                          timeout=timeout, check=False)


def _require_halo_root() -> None:
    if not Path(lib.REMOTE_ROOT, "halo", "configs", "parser.py").is_file():
        raise SystemExit(f"no Halo checkout at {lib.REMOTE_ROOT}: entry.sh copies the repository export there")


def _read_json(path: Path | str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def sha256_manifest(folder: Path) -> dict[str, str]:
    """sha256 of every file under ``folder``, by path relative to it."""
    return {str(p.relative_to(folder)): lib.sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def manifest_text(manifest: dict[str, str]) -> str:
    """``sha256sum`` format."""
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(manifest.items()))


def parse_manifest(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        digest, _, name = line.strip().partition("  ")
        if digest and name:
            out[name.removeprefix("./")] = digest
    return out


PYARROW_TOOLS = (*lib.GENERAL_MODULES, "sample")


def needs_pyarrow(job: dict[str, Any]) -> bool:
    """Whether a serve job runs a step whose module imports pyarrow: ``guard.general`` and ``guard.tooleval`` read
    with it, and ``guard.sample`` imports them through ``guard.callpairs``."""
    return any(step["tool"] in PYARROW_TOOLS for srv in job["servers"] for step in srv["steps"])


def ensure_pyarrow() -> dict[str, Any]:
    """``guard.general`` and ``guard.tooleval`` read with pyarrow, which Halo's vLLM image lacks: install it as
    the Modal image did (a lower bound only, so pip leaves every version the image holds)."""
    if importlib.util.find_spec("pyarrow") is not None:
        return {"installed": False}
    argv = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "pyarrow>=14"]
    p = _captured(argv, cwd="/", timeout=900)
    importlib.invalidate_caches()
    rec = {"installed": True, "command": lib.shell_line(argv), "rc": p.returncode,
           "tail": (p.stdout + p.stderr)[-1500:]}
    if p.returncode != 0 or importlib.util.find_spec("pyarrow") is None:
        raise SystemExit(f"could not install pyarrow: {rec['tail']}")
    return rec


# --- train -------------------------------------------------------------------------------------------------------
def _mask_report_problems(method: str, report: dict[str, Any]) -> list[str]:
    fmt = lib.METHODS[method].data_format
    if fmt == "sft":
        return lib.mask_problems(report)
    if fmt == "dpo":
        return lib.dpo_mask_problems(report)
    if not report:
        return ["guard.halo_mask_check wrote no report"]
    probs = list(report.get("config_problems") or [])
    if not report.get("ok"):
        probs.append(f"Halo's offline GRPO tokenization does not end every completion in exactly one terminator "
                     f"(counts {report.get('counts')})")
    return probs


def train_job(job: dict[str, Any]) -> int:
    """Render check, the advantage method the config needs, Halo's own mask check, then ``halo launch`` on the
    resolved config; ``run.json`` beside the checkpoints records the commands, wall time, peak GPU memory and the
    adapter found."""
    _require_halo_root()
    lay = lib.RunLayout(lib.check_run_name(job["run"]))
    run_dir = Path(lay.run_dir)
    if Path(lay.output_dir).exists() and any(Path(lay.output_dir).iterdir()):
        raise SystemExit(f"{lay.output_dir} is not empty: pick another --run (Halo refuses a non-empty output_dir)")
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = job["config"]["dataset"]
    staged = Path(job["dataset_file"])
    Path(dataset).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(staged, dataset)
    for sidecar in job.get("dataset_sidecars") or []:
        shutil.copyfile(staged.with_name(sidecar), Path(dataset).with_name(sidecar))
    got = lib.sha256_file(Path(dataset))
    if got != job["dataset_sha256"]:
        raise SystemExit(f"dataset {dataset}: sha256 {got} != {job['dataset_sha256']} staged by the launcher")
    model = str(job["config"].get("model_name_or_path") or "")
    if model.startswith("/") and not Path(model, "config.json").is_file():
        raise SystemExit(f"model directory {model} holds no config.json: is its bucket folder mounted?")

    header = (f"Resolved by hf_jobs/launch.py from {job['config_source']} for run {job['run']}.\n"
              "JSON is YAML 1.2, which Halo reads (halo/configs/parser.py:128-130).")
    Path(lay.config).write_text(lib.dump_config(job["config"], header), encoding="utf-8")
    gpu = job["gpu"]
    record: dict[str, Any] = {
        "run": job["run"], "method": job["method"], "halo_method": lib.METHODS[job["method"]].halo,
        "gpu_requested": gpu, "gpu": lib.gpu_name(), "image": lib.IMAGES[lib.GPU_ARCH[gpu]],
        "platform": "huggingface-jobs", "job": job_context(),
        "sinks": job["sinks"], "attn_implementation": job["config"]["attn_implementation"],
        "config_source": job["config_source"], "config": lay.config, "config_values": job["config"],
        "cli_overrides": job["cli_overrides"], "dataset": dataset, "dataset_sha256": got,
        "dataset_label": job.get("dataset_label"), "git": job.get("git"), "local_command": job.get("local_command"),
        "started_utc": utc(),
    }

    def save_record() -> None:
        write_json(Path(lay.run_json), record)

    def refuse(problems: list[str]) -> None:
        record["status"] = "refused"
        save_record()
        raise SystemExit("refusing to train: " + "; ".join(problems))

    py = sys.executable
    rc_argv = lib.render_check_argv(dataset, lay.render_report, python=py)
    p = _captured(rc_argv, cwd=lib.REMOTE_GUARD, env=GUARD_ENV, timeout=3600)
    report = _read_json(lay.render_report)
    problems = lib.length_problems(report, job["config"], job["method"]) if report else ["render_check wrote no report"]
    record["render_check"] = {"command": lib.shell_line(rc_argv), "rc": p.returncode, "stdout": p.stdout[-4000:],
                              "stderr": p.stderr[-4000:], "problems": problems}
    if problems and not job.get("skip_length_check"):
        refuse(problems)

    # Before the mask check: it computes advantages with the checkout's own table, so the method must be there.
    if lib.needs_halo_patches(job["config"]):
        if hlib.mean_center_in_fork(Path(lib.REMOTE_ROOT)):
            record["halo_patches"] = "none: the checkout carries the advantage method"
        elif not job.get("patch_halo"):
            refuse([f"advantage_method {job['config'].get('advantage_method')!r} is not in the Halo checkout this "
                    "job runs: commit it in the fork, or submit with --patch-halo"])
        else:
            try:
                record["halo_patches"] = lib.apply_halo_patches(Path(lib.REMOTE_ROOT))
            except RuntimeError as exc:
                record["halo_patches"] = {"error": str(exc)}
                refuse([str(exc)])

    fmt = lib.METHODS[job["method"]].data_format
    mc_argv = lib.mask_check_argv(dataset, lay.config, lib.REMOTE_ROOT, lay.mask_report, python=py, fmt=fmt)
    if fmt == "grpo" and job.get("rowmeta"):     # the token-count comparison by reply shape reads it
        mc_argv += ["--rowmeta", str(Path(dataset).with_name(job["rowmeta"]))]
    if MASK_CHECK_STAND_IN:
        mc_argv[1:3] = [MASK_CHECK_STAND_IN]
    p = _captured(mc_argv, cwd=lib.REMOTE_GUARD, env=GUARD_ENV, timeout=3600)
    mreport = _read_json(lay.mask_report)
    mproblems = _mask_report_problems(job["method"], mreport)
    record["mask_check"] = {"command": lib.shell_line(mc_argv), "rc": p.returncode, "stdout": p.stdout[-4000:],
                            "stderr": p.stderr[-4000:], "problems": mproblems, "counts": mreport.get("counts"),
                            "eos_tokens": mreport.get("eos_tokens"),
                            "transformers": mreport.get("transformers_version"),
                            **{k: mreport[k] for k in ("rowmeta", "halo_path", "lengths", "token_counts")
                               if k in mreport}}
    if mproblems or p.returncode != 0:
        refuse(mproblems or [f"halo_mask_check exited {p.returncode}"])

    argv = lib.launch_argv(job["method"], lay.config, lib.REMOTE_ROOT, [tuple(kv) for kv in job["cli_overrides"]])
    record["command"] = lib.shell_line(argv)
    record["status"] = "running"
    save_record()
    say(f"+ {record['command']}")
    t0 = time.monotonic()
    with lib.GpuMemorySampler(interval_s=2.0) as mem:
        rc = run_logged(argv, Path(lay.log), cwd=lib.REMOTE_ROOT, echo=bool(job.get("echo_logs")))
    record.update({"returncode": rc, "wall_time_s": round(time.monotonic() - t0, 1),
                   "peak_gpu_memory_mib": mem.peak_mib, "gpu_memory_samples": mem.samples, "finished_utc": utc()})
    adapter = lib.latest_adapter_dir(Path(lay.output_dir))
    record["adapter_dir"] = str(adapter) if adapter else None
    if adapter:
        base = model if model.startswith("/") else None
        errors, warnings = lib.adapter_problems(adapter, base_dir=base)
        record["adapter_check"] = {"errors": errors, "warnings": warnings}
        record["training_provenance"] = _read_json(adapter / "training_provenance.json") or None
    record["status"] = "ok" if rc == 0 and adapter else "failed"
    save_record()
    say(json.dumps({k: record.get(k) for k in ("run", "status", "returncode", "wall_time_s", "peak_gpu_memory_mib",
                                               "gpu", "adapter_dir", "adapter_check")}, default=str))
    return 0 if record["status"] == "ok" else 1


# --- merge -------------------------------------------------------------------------------------------------------
def merge_job(job: dict[str, Any]) -> int:
    """Streaming merge of an adapter into its base with Halo's ``merge-peft-adapters``; writes ``merge.json`` and
    the sha256 of every merged file, and compares them with an expected manifest when the job carries one."""
    _require_halo_root()
    lay = lib.RunLayout(lib.check_run_name(job["run"]))
    src = Path(job["adapter"]) if job.get("adapter") else lib.latest_adapter_dir(Path(lay.output_dir))
    if src is None or not (src / "adapter_config.json").is_file():
        raise SystemExit(f"no adapter under {job.get('adapter') or lay.output_dir}: is its folder mounted?")
    base = str(_read_json(src / "adapter_config.json").get("base_model_name_or_path") or "")
    if base.startswith("/") and not Path(base, "config.json").is_file():
        raise SystemExit(f"the adapter's base {base} is not mounted (give --base vol:{base[len(lib.VOL):]})")
    out = Path(lay.merged_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    argv = ["halo", "run", "merge-peft-adapters", "--root", lib.REMOTE_ROOT, "--",
            "--adapter_dir", str(src), "--output_dir", str(out), "--streaming",
            "--base_revision", job.get("base_revision") or lib.MODEL_REVISION]
    say(f"+ {lib.shell_line(argv)}")
    t0 = time.monotonic()
    rc = run_logged(argv, Path(lay.run_dir, "merge.log"), cwd=lib.REMOTE_ROOT, echo=bool(job.get("echo_logs")))
    rec: dict[str, Any] = {"command": lib.shell_line(argv), "returncode": rc,
                           "wall_time_s": round(time.monotonic() - t0, 1), "adapter_dir": str(src),
                           "adapter_base": base or None, "merged_dir": str(out), "platform": "huggingface-jobs",
                           "job": job_context(), "git": job.get("git"), "finished_utc": utc()}
    if rc == 0 and out.is_dir():
        manifest = sha256_manifest(out)
        Path(lay.run_dir, "merged.sha256").write_text(manifest_text(manifest), encoding="utf-8")
        rec["files"] = len(manifest)
        if job.get("expect_manifest"):
            want = parse_manifest(Path(job["expect_manifest"]).read_text(encoding="utf-8"))
            rec["expected_files"] = len(want)
            rec["differs_from_expected"] = sorted(n for n in set(want) | set(manifest) if want.get(n) != manifest.get(n))
            rec["matches_expected"] = not rec["differs_from_expected"]
    write_json(Path(lay.run_dir, "merge.json"), rec)
    say(json.dumps({k: rec.get(k) for k in ("returncode", "wall_time_s", "adapter_dir", "merged_dir", "files",
                                            "matches_expected", "differs_from_expected")}))
    if rc != 0:
        return 1
    return 1 if rec.get("matches_expected") is False and job.get("require_match") else 0


# --- serve -------------------------------------------------------------------------------------------------------
class Server:
    """``vllm serve`` as a child process with its log on the local disk; ready once /health answers 200."""

    def __init__(self, argv: list[str], log_path: Path):
        self.argv = argv
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def __enter__(self) -> Server:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")  # noqa: SIM115 - closed in __exit__
        say(f"+ {lib.shell_line(self.argv)}")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT)
        ok = lib.wait_for_health(f"http://localhost:{SERVE_PORT}/health", timeout_s=hlib.SERVER_START_TIMEOUT_S,
                                 alive=lambda: self.proc.poll() is None)
        self.startup_s = round(time.monotonic() - t0, 1)
        if not ok:
            self.__exit__()
            request_sync()
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
            raise RuntimeError(f"vLLM did not become healthy in {self.startup_s}s; log tail:\n{tail}")
        say(f"vLLM healthy after {self.startup_s}s")
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log.close()


def server_plan(srv: dict[str, Any]) -> dict[str, Any]:
    """The serve line of one server; refuses an adapter vLLM would refuse or one trained on another base."""
    warnings: list[str] = []
    ranks = {}
    if srv["merged"] and not Path(srv["merged"], "config.json").is_file():
        raise SystemExit(f"merged model {srv['merged']} holds no config.json: is its bucket folder mounted?")
    for name, path in srv["adapters"].items():
        errors, warns = lib.adapter_problems(Path(path), base_dir=srv["merged"])
        if errors:
            raise SystemExit(f"adapter {name} ({path}): " + "; ".join(errors))
        warnings += [f"{name}: {w}" for w in warns]
        ranks[name] = lib.adapter_rank(Path(path))
    return {"argv": hlib.serve_argv(srv, chat_template=CHAT_TEMPLATE, adapter_ranks=ranks, port=SERVE_PORT),
            "warnings": warnings}


def _step_summary(step: dict[str, Any]) -> tuple[Any, str | None]:
    out = Path(lib.VOL, step["out"])
    if step["tool"] == "sample":
        if not out.is_file():
            return None, "no output file"
        with open(out, encoding="utf-8") as fh:
            return {"lines": sum(1 for _ in fh)}, None
    path = out if step["tool"] == "eval" else out.with_suffix(".summary.json")
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"no summary: {exc}"


def serve_job(job: dict[str, Any]) -> int:
    """Each server of the job in turn: start vLLM, run its steps against it, record every command in
    ``<record>`` (a ``run.json``) after each step."""
    record_path = Path(lib.VOL, job["record"])
    record: dict[str, Any] = {"run": job["run"], "kind": job.get("launcher_kind"), "platform": "huggingface-jobs",
                              "job": job_context(), "gpu": lib.gpu_name(), "image": lib.IMAGES["vllm"],
                              "git": job.get("git"), "local_command": job.get("local_command"),
                              "started_utc": utc(), "servers": []}
    for staged, target in (job.get("stage") or {}).items():
        dest = Path(lib.VOL, target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged, dest)
    if needs_pyarrow(job):
        record["pyarrow"] = ensure_pyarrow()
    failed = 0
    for i, srv in enumerate(job["servers"]):
        plan = server_plan(srv)
        for w in plan["warnings"]:
            say(f"WARNING: {w}")
        unknown = sorted({s["model"] for s in srv["steps"]} - set(srv["served_models"]))
        if unknown:
            raise SystemExit(f"models {unknown} are not served (serving {srv['served_models']})")
        entry: dict[str, Any] = {"label": srv.get("label"), "serve_command": lib.shell_line(plan["argv"]),
                                 "served_models": srv["served_models"], "merged": srv["merged"],
                                 "adapters": srv["adapters"], "max_model_len": srv["max_model_len"],
                                 "warnings": plan["warnings"], "steps": []}
        record["servers"].append(entry)
        log_name = f"vllm-{i}-{hlib.slug(srv.get('label') or 'server')}.log"
        with Server(plan["argv"], record_path.with_name(log_name)) as server:
            entry["server_startup_s"] = server.startup_s
            for step in srv["steps"]:
                argv = hlib.step_argv(step, python=sys.executable, server_url=f"http://localhost:{SERVE_PORT}")
                Path(lib.VOL, step["out"]).parent.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                rc = run_logged(argv, Path(lib.VOL, step["log"]), cwd=lib.REMOTE_GUARD, env=GUARD_ENV,
                                echo=bool(job.get("echo_logs")))
                summary, error = _step_summary(step)
                done = {"tool": step["tool"], "model": step["model"], "seed": step["seed"],
                        "command": lib.shell_line(argv), "returncode": rc,
                        "wall_time_s": round(time.monotonic() - t0, 1), "out": str(Path(lib.VOL, step["out"])),
                        "summary": summary}
                if error:
                    done["error"] = error
                failed += rc != 0 or error is not None
                entry["steps"].append(done)
                say(f"step {step['tool']} {step['model']} seed {step['seed']} -> {step['out']}: rc {rc}, "
                    f"{done['wall_time_s']}s")
                write_json(record_path, record)
    record["finished_utc"] = utc()
    record["failed_steps"] = failed
    write_json(record_path, record)
    return 1 if failed else 0


# --- evalsh ------------------------------------------------------------------------------------------------------
def evalsh_job(job: dict[str, Any]) -> int:
    """``scripts/eval.sh`` unchanged, from the repository export, with its caches on the local disk."""
    out = Path(lib.VOL, "evalsh", lib.check_run_name(job["run"]))
    argv = ["bash", f"{lib.REMOTE_GUARD}/scripts/eval.sh", "--model", job["models"], "--size", job["size"],
            "--seeds", job["seeds"], "--efforts", job["efforts"], "--out", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING"))}
    env.update({"GUARD_CACHE_DIR": f"{SCRATCH}/evalsh-cache", "GUARD_IMAGE": os.environ.get("HF_JOB_IMAGE", "")})
    say(f"+ {lib.shell_line(argv)}")
    t0 = time.monotonic()
    log_path = out.with_name(out.name + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        rc = subprocess.run(argv, env=env, stdout=None if job.get("echo_logs") else log, stderr=subprocess.STDOUT,
                            check=False).returncode
    record = {"returncode": rc, "wall_s": round(time.monotonic() - t0, 1), "argv": argv, "job": job_context(),
              "platform": "huggingface-jobs", "run": _read_json(out / "run.json") or None}
    write_json(out.with_name(out.name + ".job.json"), record)
    say(json.dumps({k: record[k] for k in ("returncode", "wall_s")}))
    return rc


# --- smoke -------------------------------------------------------------------------------------------------------
def smoke_job(job: dict[str, Any]) -> int:
    """What the image holds (commands, Python modules), where the mounts are, optionally ``guard.render_check`` on
    a staged file and a hold that writes a tick file every few seconds (to test a cancel or a timeout)."""
    out = Path(lib.VOL, "smoke", lib.check_run_name(job["run"]))
    out.mkdir(parents=True, exist_ok=True)
    with open("/proc/mounts", encoding="utf-8") as fh:
        mounts = [line.split()[:4] for line in fh if " fuse" in line or line.split()[1] in ("/", SCRATCH)]
    disk = shutil.disk_usage(lib.VOL)
    report: dict[str, Any] = {
        "run": job["run"], "job": job_context(), "python": sys.version.split()[0], "executable": sys.executable,
        "tools": {t: shutil.which(t) for t in SMOKE_TOOLS},
        "modules": {m: importlib.util.find_spec(m) is not None for m in SMOKE_MODULES},
        "mounts": mounts, "local_root_free_gb": round(disk.free / 1e9, 1), "cpus": os.cpu_count(),
        "gpu": lib.gpu_name(), "halo_root": Path(lib.REMOTE_ROOT, "halo", "configs", "parser.py").is_file(),
        "credentials_in_env": sorted(k for k in os.environ
                                     if k.upper().endswith(("_TOKEN", "_KEY", "_SECRET", "PASSWORD"))),
        "started_utc": utc(),
    }
    rc = 0
    for name, path in (job.get("sha256") or {}).items():
        t0 = time.monotonic()
        files = sorted(p for p in Path(path).rglob("*") if p.is_file()) if Path(path).is_dir() else [Path(path)]
        digest = {str(p.relative_to(path)) if Path(path).is_dir() else p.name: lib.sha256_file(p) for p in files}
        size = sum(p.stat().st_size for p in files)
        wall = time.monotonic() - t0
        (out / f"{name}.sha256").write_text(manifest_text(digest), encoding="utf-8")
        report.setdefault("sha256", {})[name] = {"path": path, "files": len(files), "bytes": size,
                                                  "seconds": round(wall, 1),
                                                  "mb_per_s": round(size / 1e6 / max(wall, 1e-9), 1)}
    if job.get("ensure_pyarrow"):
        report["pyarrow"] = ensure_pyarrow()
        p = _captured([sys.executable, "-c", "import guard.general, guard.tooleval, pyarrow; print(pyarrow.__version__)"],
                      cwd=lib.REMOTE_GUARD, env=GUARD_ENV, timeout=600)
        report["pyarrow"].update({"import_rc": p.returncode, "version": p.stdout.strip(), "stderr": p.stderr[-800:]})
        rc = rc or p.returncode
    if job.get("render_check"):
        argv = lib.render_check_argv(job["render_check"], str(out / "render_check.json"), python=sys.executable)
        p = _captured(argv, cwd=lib.REMOTE_GUARD, env=GUARD_ENV, timeout=3600)
        rendered = _read_json(out / "render_check.json")
        report["render_check"] = {"command": lib.shell_line(argv), "rc": p.returncode, "ok": rendered.get("ok"),
                                  "template_matches_pinned": rendered.get("template_matches_pinned"),
                                  "token_count_method": rendered.get("token_count_method"),
                                  "stderr": p.stderr[-2000:]}
        rc = rc or p.returncode
    write_json(out / "report.json", report)
    say(json.dumps(report, indent=2, default=str))
    hold = int(job.get("hold_s") or 0)
    t0 = time.monotonic()
    tick = 0
    with open(out / "held-open.log", "w", encoding="utf-8") as held:
        while time.monotonic() - t0 < hold:
            tick += 1
            (out / f"tick-{tick:04d}.txt").write_text(utc() + "\n", encoding="utf-8")
            held.write(f"{tick} {utc()}\n")
            held.flush()
            if tick == 1 and job.get("weights_mb"):
                block = hashlib.sha256(b"smoke").digest() * 32768        # 1 MiB
                with open(out / "weights.safetensors", "wb") as fh:
                    for _ in range(int(job["weights_mb"])):
                        fh.write(block)
            time.sleep(5)
    return rc


KINDS = {"train": train_job, "merge": merge_job, "serve": serve_job, "evalsh": evalsh_job, "smoke": smoke_job}


def _on_term(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in KINDS:
        sys.stderr.write(f"usage: container.py {{{','.join(KINDS)}}} <job.json>\n")
        return 2
    signal.signal(signal.SIGTERM, _on_term)
    job = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    return int(KINDS[args[0]](job) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
