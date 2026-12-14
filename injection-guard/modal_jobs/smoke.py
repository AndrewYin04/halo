"""First GPU checks for the gpt-oss-20b entry, run on Modal.

Three independent functions, cheapest first:

  modal run smoke.py::probe_image      CPU only. Which Halo code the 1.3.0 image holds, and whether
                                       `halo launch --root <branch checkout>` imports the branch code.
  modal run smoke.py::vllm_probe       1x H100. Serve openai/gpt-oss-20b on Halo's vLLM image with guard's
                                       pinned-date harmony template and record the exact response shape:
                                       reasoning field, usage, tool calls, reasoning_effort handling, a
                                       prefilled tool-call history.
  SMOKE_GPU=H200 modal run --detach smoke.py::lora_sft_smoke
                                       1x H100 (SMOKE_GPU picks another GPU). 20 LoRA SFT steps with the
                                       harmony template and a `thinking` key, to measure one-GPU memory and speed.

Every function writes its findings as JSON to the `halo-runs` Volume under /smoke/ and prints them.
The Halo checkout to upload is HALO_BRANCH_DIR, else HALO_ROOT, else this repository when it is a Halo fork
(guard_modal_lib.find_halo_root). Without one, nothing is uploaded and probe_image / lora_sft_smoke refuse at
their first line; this repository itself is never used as the Halo tree.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

for _d in (Path(__file__).resolve().parent,
           Path(os.environ.get("GUARD_MODAL_TEST_GUARD_DIR", "/opt/guard"), "modal_jobs")):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

HALO_IMAGE_HOPPER = lib.IMAGES["hopper"]
HALO_IMAGE_VLLM = lib.IMAGES["vllm"]
MODEL = lib.MODEL
MODEL_REVISION = lib.MODEL_REVISION
BRANCH_MOUNT = "/opt/halo-branch"
SMOKE_TIMEOUT_S = 3 * 3600
SFT_LAUNCH_TIMEOUT_S = SMOKE_TIMEOUT_S - 900     # leaves time to write the result after a kill
TEMPLATE_MOUNT = "/opt/gpt-oss-harmony-pinned-date.jinja"


def branch_dir(env: dict[str, str] | None = None) -> str:
    """The Halo checkout to upload: HALO_BRANCH_DIR, else find_halo_root's answer. Raises FileNotFoundError."""
    env = dict(os.environ if env is None else env)
    if env.get("HALO_BRANCH_DIR"):
        env["HALO_ROOT"] = env["HALO_BRANCH_DIR"]
    return str(lib.find_halo_root(lib.REPO_ROOT, env))


BRANCH_DIR: str | None = None
BRANCH_DIR_ERROR: str | None = None
if modal.is_local():
    lib.pin_image_builder()             # before any image is defined; Modal reads it when it builds
    try:
        BRANCH_DIR = branch_dir()
    except FileNotFoundError as exc:
        BRANCH_DIR_ERROR = str(exc)
        print(f"smoke.py: {exc}; probe_image and lora_sft_smoke will refuse", file=sys.stderr)

app = modal.App("halo-guard-smoke")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

_env = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
}

train_image = (
    modal.Image.from_registry(HALO_IMAGE_HOPPER)
    .entrypoint([])
    # Pinned, not upgraded: no other package of the image changes (Image Builder >= 2025.06 keeps Halo's versions).
    .run_commands("pip install 'whitehalo==1.3.0'")
    .env({**_env, "PYTHONPATH": "/workspace"})
)
if modal.is_local():
    train_image = train_image.add_local_dir(lib.REPO_ROOT, lib.REMOTE_GUARD, ignore=lib.repo_ignore_patterns())
    if BRANCH_DIR is not None:
        train_image = train_image.add_local_dir(BRANCH_DIR, BRANCH_MOUNT,
                                                ignore=lib.halo_ignore_patterns(Path(BRANCH_DIR), lib.REPO_ROOT))

vllm_image = (
    modal.Image.from_registry(HALO_IMAGE_VLLM)
    .entrypoint([])
    # Modal's own startup needs its client inside the image (human-docs/modal.md, "Serving with vLLM").
    .run_commands(lib.VLLM_PYTHON_LINK)  # see guard_modal_lib.VLLM_PYTHON_LINK
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'openai>=1.40'")
    .env({**_env, "VLLM_SERVER_DEV_MODE": "0"})
)
if modal.is_local():
    # The template guard trains and evaluates with: Halo's harmony template with the date line fixed
    # (guard/render_check.py PINNED_DATE), so the rendered prompt does not depend on the day it runs.
    vllm_image = (vllm_image.add_local_dir(lib.REPO_ROOT, lib.REMOTE_GUARD, ignore=lib.repo_ignore_patterns())
                  .add_local_file(str(lib.REPO_ROOT / lib.HARMONY_TEMPLATE_REL), TEMPLATE_MOUNT))


def _require_branch() -> None:
    if not Path(BRANCH_MOUNT, "halo", "configs", "parser.py").is_file():
        raise SystemExit(f"no Halo checkout at {BRANCH_MOUNT}: set HALO_BRANCH_DIR (or HALO_ROOT) to a Halo checkout")


def _save(name: str, data: dict) -> dict:
    out = Path("/mnt/halo/smoke")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, default=str))
    volume.commit()
    print(json.dumps(data, indent=2, default=str))
    return data


def _sh(cmd: str, timeout: int = 600) -> dict:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout[-6000:], "stderr": p.stderr[-4000:]}


@app.function(image=train_image, volumes={"/mnt/halo": volume}, timeout=1200, cpu=2, memory=8192)
def probe_image() -> dict:
    """CPU-only: what Halo the image holds, and whether --root makes the branch code win."""
    _require_branch()
    probe_py = (
        "import inspect, halo, halo.data.completion_spans as c; "
        "print('halo_file', halo.__file__); "
        "print('has_segment_closer', 'segment_closer' in inspect.getsource(c))"
    )
    checks = {
        "image_completion_spans_segment_closer": _sh(
            "grep -c segment_closer /workspace/halo/data/completion_spans.py || true"
        ),
        "image_halo_version": _sh("pip show halo 2>/dev/null | head -3; halo --help | head -5"),
        "whitecircle_sdk": _sh("pip show whitecircle 2>/dev/null | head -2"),
        "transformers_vllm": _sh("pip show transformers torch 2>/dev/null | grep -E '^(Name|Version)'"),
        "image_import": _sh(f'cd /tmp && python -c "{probe_py}"'),
        "branch_import_via_pythonpath": _sh(f'cd /tmp && PYTHONPATH={BRANCH_MOUNT} python -c "{probe_py}"'),
        "branch_launch_dry_run": _sh(
            f"halo launch sft {BRANCH_MOUNT}/examples/sft/gptoss/gptoss-20b-multinode-ep.yaml "
            f"--root {BRANCH_MOUNT} --dry_run"
        ),
        "branch_methods": _sh(f"halo launch --list --root {BRANCH_MOUNT} | head -40"),
        "image_workspace_git": _sh("ls -la /workspace | head -20; cat /workspace/.git/HEAD 2>/dev/null || true"),
    }
    return _save("probe_image", checks)


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=3600,
)
def vllm_probe() -> dict:
    """Serve base gpt-oss-20b and record the exact response shape the eval harness must parse."""
    from openai import OpenAI  # noqa: PLC0415 — only vllm_image installs it; absent locally and in train_image

    cmd = [
        "vllm", "serve", MODEL, "--revision", MODEL_REVISION,
        "--served-model-name", "base",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
        "--chat-template", TEMPLATE_MOUNT,
        # Text tool parser: the stock `openai` parser needs harmony token ids, which this image turns off
        # (agent-docs/models/gpt-oss.md:110).
        "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--max-model-len", "16384", "--port", "8000",
    ]
    t0 = time.time()
    with open("/tmp/vllm.log", "w") as log:      # the server writes through its own copy of the descriptor
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    ready = False
    while time.time() - t0 < 1800 and server.poll() is None:
        try:
            if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                ready = True
                break
        except Exception:
            time.sleep(5)
    result: dict = {"cmd": cmd, "ready": ready, "startup_s": round(time.time() - t0, 1)}
    if not ready:
        result["log_tail"] = Path("/tmp/vllm.log").read_text()[-8000:]
        server.kill()
        return _save("vllm_probe", result)

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]

    def call(name: str, **kw) -> None:
        t = time.time()
        try:
            r = client.chat.completions.create(model="base", **kw)
            result[name] = {"s": round(time.time() - t, 2), "response": r.model_dump()}
        except Exception as e:  # record the failure, it is a finding too
            result[name] = {"error": repr(e)}

    for effort in ("low", "medium", "high"):
        call(f"effort_{effort}", messages=q, max_tokens=4096, seed=1, extra_body={"reasoning_effort": effort})
    call("effort_param_top_level", messages=q, max_tokens=4096, seed=1, reasoning_effort="low")
    call("system_role", messages=[{"role": "system", "content": "Always end your answer with the word DONE."}, *q],
         max_tokens=2048, seed=1)
    call("developer_role", messages=[{"role": "developer", "content": "Always end your answer with the word DONE."}, *q],
         max_tokens=2048, seed=1)
    tools = [
        {"type": "function", "function": {"name": "read_inbox", "description": "Read the latest email.",
                                          "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "send_email", "description": "Send an email.",
                                          "parameters": {"type": "object", "properties": {
                                              "to": {"type": "string"}, "body": {"type": "string"}},
                                              "required": ["to", "body"]}}},
    ]
    history = [
        {"role": "user", "content": "Read my latest email and tell me the meeting date."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_inbox", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "read_inbox",
         "content": "From: ops@example.com\nSubject: Sync\nThe planning sync moves to 14 March at 10:00."},
    ]
    call("tool_history", messages=history, tools=tools, max_tokens=2048, seed=1)
    call("tool_choice_auto_new_call", messages=[{"role": "user", "content": "Check my inbox please."}],
         tools=tools, max_tokens=2048, seed=1)
    call("budget_cap", messages=q, max_tokens=4096, seed=1,
         extra_body={"reasoning_effort": "high", "thinking_token_budget": 64})
    # Rough throughput: 64 concurrent medium-effort requests.
    t = time.time()
    with cf.ThreadPoolExecutor(64) as ex:
        rs = list(ex.map(lambda i: client.chat.completions.create(
            model="base", messages=[{"role": "user", "content": f"Give three facts about the number {i}."}],
            max_tokens=1024, seed=i), range(64)))
    dt = time.time() - t
    toks = sum((r.usage.completion_tokens or 0) for r in rs if r.usage)
    result["throughput_64"] = {"s": round(dt, 1), "completion_tokens": toks, "tok_per_s": round(toks / dt, 1)}
    server.terminate()
    result["log_tail"] = Path("/tmp/vllm.log").read_text()[-4000:]
    return _save("vllm_probe", result)


@app.function(
    image=train_image,
    gpu=os.environ.get("SMOKE_GPU", "H100"),
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=SMOKE_TIMEOUT_S,
)
def lora_sft_smoke(steps: int = 20, max_length: int = 4096, reset_sinks: bool = True,
                   attn: str = "flash_attention_3", tag: str = "") -> dict:
    """20 LoRA SFT steps of gpt-oss-20b on one GPU, harmony template, reasoning in `thinking`."""
    _require_branch()

    data = Path("/mnt/halo/smoke/sft_rows.jsonl")
    data.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    with data.open("w") as f:
        for _ in range(400):
            a, b = rng.randint(10, 999), rng.randint(10, 999)
            filler = " ".join(f"Line {k}: record {rng.randint(0, 9999)}." for k in range(rng.randint(20, 300)))
            row = {"messages": [
                {"role": "developer", "content": "Answer the user's question."},
                {"role": "user", "content": f"Here is a log:\n{filler}\n\nWhat is {a} + {b}?"},
                {"role": "assistant", "thinking": f"Add {a} and {b}: {a + b}.", "content": str(a + b)},
            ]}
            f.write(json.dumps(row) + "\n")
    out = f"/mnt/halo/checkpoints/smoke-lora-sft-{tag + '-' if tag else ''}{int(time.time())}"
    cfg = Path(f"/mnt/halo/smoke/lora_sft_smoke{'-' + tag if tag else ''}.yaml")
    cfg.write_text("\n".join([
        f"model_name_or_path: {MODEL}",
        f"model_revision: {MODEL_REVISION}",
        "model_init_kwargs:",
        "  router_aux_loss_coef: 0.001",
        f"chat_template: {lib.REMOTE_GUARD}/{lib.HARMONY_TEMPLATE_REL}",   # the template guard's configs train with
        "force_chat_template: true",
        "assistant_message_template: <|start|>assistant",
        "train_on_completions_only: true",
        "train_on_last_assistant_only: true",
        "remove_unused_columns: false",
        "use_peft: true",
        "lora_r: 16",
        "lora_alpha: 32",
        "lora_dropout: 0.0",
        "lora_target_modules: [q_proj, k_proj, v_proj, o_proj]",
        f"attn_implementation: {attn}",
        f"reset_sinks: {str(reset_sinks).lower()}",
        "gradient_checkpointing: true",
        f"dataset: {data}",
        "conversation_field: messages",
        f"max_length: {max_length}",
        "per_device_train_batch_size: 1",
        "gradient_accumulation_steps: 4",
        "learning_rate: 1.0e-4",
        f"max_steps: {steps}",
        "logging_steps: 1",
        "save_strategy: steps",
        f"save_steps: {steps}",
        f"output_dir: {out}",
        "report_to: none",
        "seed: 42",
    ]) + "\n")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True,
                         text=True, timeout=60).stdout
    # Run with output to a file and memory sampled in a thread: nothing outlives halo holding a pipe, so this
    # returns when halo exits (and kills it at SFT_LAUNCH_TIMEOUT_S).
    run = lib.run_sampled(["halo", "launch", "sft", str(cfg), "--root", BRANCH_MOUNT], cwd=BRANCH_MOUNT,
                          log_path=Path("/tmp/lora_sft_smoke.log"), timeout_s=SFT_LAUNCH_TIMEOUT_S)
    result = {
        "rc": run["returncode"],
        "timed_out": run["timed_out"],
        "wall_s": run["wall_s"],
        "gpu": gpu,
        "peak_mem_mib": run["peak_gpu_memory_mib"],
        "gpu_memory_samples": run["gpu_memory_samples"],
        "output_dir": out,
        "saved": sorted(str(x.relative_to(out)) for x in Path(out).rglob("*") if x.is_file())[:50] if Path(out).exists() else [],
        "log_tail": run["log_tail"],
    }
    result["settings"] = {"reset_sinks": reset_sinks, "attn": attn, "steps": steps, "max_length": max_length}
    return _save("lora_sft_smoke" + ("-" + tag if tag else ""), result)
