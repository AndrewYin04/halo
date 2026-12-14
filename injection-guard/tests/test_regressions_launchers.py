"""Regression tests for modal_jobs/: the SFT smoke run returns when Halo exits, the smoke job uploads a Halo checkout,
model overrides carry their own revision, Hub uploads go through the private-repo path only, adapters trained on
another base are refused, image installs do not upgrade Halo's packages, pyarrow is a declared dependency, long
`modal run` lines are detached, and the Image Builder version is pinned."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

needs_halo = pytest.mark.skipif(not (HALO / "halo" / "configs" / "parser.py").is_file(), reason="no Halo checkout")


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _cfg(name: str = "sft-gptoss20b-lora.yaml") -> dict:
    return lib.load_config(ROOT / "configs" / name)


# --------------------------------------------------------------------------- smoke run returns
class _Sampler(lib.GpuMemorySampler):
    def __init__(self):
        super().__init__(interval_s=0.05, query=lambda: "1000\n")


def test_run_sampled_returns_when_the_process_exits_although_a_child_lingers(tmp_path):
    """The old smoke command backgrounded an nvidia-smi loop inside a captured shell, so the pipe never closed and
    the GPU ran to the 3 h timeout. run_sampled writes to a file and samples in a thread."""
    script = tmp_path / "halo_stand_in.sh"
    script.write_text("#!/bin/sh\n(sleep 30) &\necho trained\nexit 0\n")
    script.chmod(0o755)
    t0 = time.monotonic()
    r = lib.run_sampled([str(script)], cwd=str(tmp_path), log_path=tmp_path / "log.txt", timeout_s=60,
                        sampler=_Sampler())
    assert time.monotonic() - t0 < 10
    assert r["returncode"] == 0 and not r["timed_out"] and "trained" in r["log_tail"]
    assert r["peak_gpu_memory_mib"] == 1000 and r["gpu_memory_samples"] >= 1
    subprocess.run(["pkill", "-f", "sleep 30"], check=False)


def test_run_sampled_kills_at_its_timeout(tmp_path):
    t0 = time.monotonic()
    r = lib.run_sampled(["sh", "-c", "sleep 60 & sleep 60"], cwd=str(tmp_path), log_path=tmp_path / "log.txt",
                        timeout_s=1, sampler=_Sampler())
    assert r["timed_out"] and r["returncode"] != 0 and time.monotonic() - t0 < 10


def test_smoke_sft_uses_run_sampled():
    src = _src("modal_jobs/smoke.py")
    assert "done) &" not in src and "lib.run_sampled(" in src
    body = src[src.index("def lora_sft_smoke"):]
    assert "capture_output=True" not in body.split("run = lib.run_sampled(")[1]


# --------------------------------------------------------------------------- smoke uploads a Halo checkout
@needs_halo
def test_smoke_branch_dir_is_a_halo_checkout():
    smoke = importlib.import_module("modal_jobs.smoke")
    assert smoke.branch_dir({"HALO_ROOT": str(HALO)}) == str(HALO.resolve())
    assert smoke.branch_dir({"HALO_BRANCH_DIR": str(HALO), "HALO_ROOT": "/nonexistent"}) == str(HALO.resolve())
    with pytest.raises(FileNotFoundError):
        smoke.branch_dir({})                                   # this repository is not a Halo tree
    with pytest.raises(FileNotFoundError):
        smoke.branch_dir({"HALO_BRANCH_DIR": str(ROOT)})


def test_smoke_import_without_a_halo_checkout_uploads_nothing():
    env = {k: v for k, v in os.environ.items() if k not in ("HALO_ROOT", "HALO_BRANCH_DIR")}
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run([sys.executable, "-c", "import modal_jobs.smoke as s; print(repr(s.BRANCH_DIR))"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "None" and "probe_image and lora_sft_smoke will refuse" in p.stderr


# --------------------------------------------------------------------------- model overrides
@pytest.mark.parametrize("model,want_path", [("vol:/checkpoints/sft-a/merged", f"{lib.VOL}/checkpoints/sft-a/merged"),
                                             (f"{lib.VOL}/checkpoints/sft-a/merged", f"{lib.VOL}/checkpoints/sft-a/merged"),
                                             ("myorg/guard-sft-merged", "myorg/guard-sft-merged")])
def test_model_override_does_not_keep_the_base_revision(model, want_path):
    cfg = lib.resolve_config(_cfg("dpo-gptoss20b-lora.yaml"), dataset="/d.jsonl", output_dir="/o", gpu="H100",
                             model=model)
    assert cfg["model_name_or_path"] == want_path and "model_revision" not in cfg


def test_hub_model_override_takes_its_own_revision_and_the_base_keeps_its_pin():
    cfg = lib.resolve_config(_cfg(), dataset="/d.jsonl", output_dir="/o", gpu="H100", model="myorg/m",
                             model_revision="0123abcd")
    assert cfg["model_revision"] == "0123abcd"
    base = lib.resolve_config(_cfg(), dataset="/d.jsonl", output_dir="/o", gpu="H100")
    assert base["model_name_or_path"] == lib.MODEL and base["model_revision"] == lib.MODEL_REVISION
    with pytest.raises(ValueError):
        lib.resolve_config(_cfg(), dataset="/d.jsonl", output_dir="/o", gpu="H100",
                           model="vol:/checkpoints/a/merged", model_revision="0123abcd")


@pytest.mark.parametrize("key", ["model_name_or_path", "model_revision", "chat_template"])
def test_model_and_template_cannot_be_overridden(key):
    with pytest.raises(ValueError):
        lib.resolve_config(_cfg(), dataset="/d.jsonl", output_dir="/o", gpu="H100", overrides=[(key, "x/y")])


def test_train_main_takes_a_model_revision():
    src = _src("modal_jobs/train.py")
    assert "model_revision: str = \"\"" in src and "model_revision=model_revision or None" in src


# --------------------------------------------------------------------------- Hub uploads
@pytest.mark.parametrize("pairs", [[("push_to_hub", True), ("hub_model_id", "myorg/x")], [("hub_model_id", "myorg/x")],
                                   [("hub_private_repo", False)], [("hub_strategy", "every_save")],
                                   [("push_to_hub_token", "x")]])
def test_hub_overrides_are_refused(pairs):
    with pytest.raises(ValueError, match="--hub-repo"):
        lib.resolve_config(_cfg(), dataset="/d.jsonl", output_dir="/o", gpu="H100", overrides=pairs)
    with pytest.raises(ValueError, match="--hub-repo"):
        lib.launch_argv("sft", "/c.yaml", "/r", pairs)


def test_configs_do_not_push_to_the_hub():
    for f in (ROOT / "configs").glob("*.yaml"):
        cfg = lib.load_config(f)
        assert not cfg.get("push_to_hub") and not any(k.startswith("hub_") for k in cfg), f


# --------------------------------------------------------------------------- adapters on another base
def _adapter(d: Path, **conf) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 32, "target_modules": ["q_proj", "k_proj", "v_proj",
                                                                                     "o_proj"], **conf}))
    (d / "adapter_model.safetensors").write_bytes(b"\0")
    (d / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "live"}))
    return d


def test_adapter_trained_on_another_base_is_refused(tmp_path):
    errors, _ = lib.adapter_problems(_adapter(tmp_path / "a",
                                              base_model_name_or_path="/mnt/halo/checkpoints/sft-a/merged"))
    assert any("not openai/gpt-oss-20b" in e and "--merged" in e for e in errors)
    errors, _ = lib.adapter_problems(_adapter(tmp_path / "b", base_model_name_or_path=lib.MODEL, revision="main"))
    assert any("revision" in e for e in errors)


def test_adapter_on_the_base_passes(tmp_path):
    snap = f"/mnt/halo/hf/hub/models--openai--gpt-oss-20b/snapshots/{lib.MODEL_REVISION}"
    for i, base in enumerate([lib.MODEL, snap]):
        assert lib.adapter_problems(_adapter(tmp_path / str(i), base_model_name_or_path=base,
                                             revision=lib.MODEL_REVISION)) == ([], [])
    errors, warnings = lib.adapter_problems(_adapter(tmp_path / "none"))
    assert not errors and any("base_model_name_or_path" in w for w in warnings)
    other_snap = "/mnt/halo/hf/hub/models--openai--gpt-oss-20b/snapshots/ffff"
    assert lib.adapter_problems(_adapter(tmp_path / "old", base_model_name_or_path=other_snap))[0]


def test_eval_refuses_on_adapter_errors():
    body = _src("modal_jobs/eval.py")
    body = body[body.index("def _server_plan"):body.index("def _run_streaming")]
    assert "errors, warnings = lib.adapter_problems(local)" in body and "raise SystemExit" in body


# --------------------------------------------------------------------------- images and dependencies
@pytest.mark.parametrize("path", ["modal_jobs/train.py", "modal_jobs/smoke.py", "modal_jobs/eval.py"])
def test_image_installs_do_not_upgrade_halos_packages(path):
    src = _src(path)
    assert "--upgrade" not in src and not re.search(r"pip install[^\n]*'(?:typing_extensions|aiohttp)>=", src)


@pytest.mark.parametrize("path", ["modal_jobs/train.py", "modal_jobs/smoke.py", "modal_jobs/eval.py"])
def test_jobs_pin_the_image_builder(path):
    src = _src(path)
    i, j = src.index("lib.pin_image_builder()"), src.index("modal.Image.from_registry")
    assert i < j, f"{path}: the builder is pinned after an image is defined"


def test_pin_image_builder():
    env: dict[str, str] = {}
    assert lib.pin_image_builder(env) == lib.IMAGE_BUILDER_VERSION == env["MODAL_IMAGE_BUILDER_VERSION"]
    assert lib.pin_image_builder({"MODAL_IMAGE_BUILDER_VERSION": "2026.10"}) == "2026.10"
    with pytest.raises(SystemExit):
        lib.pin_image_builder({"MODAL_IMAGE_BUILDER_VERSION": "2024.10"})


def test_modal_reads_the_pinned_builder_version():
    modal = pytest.importorskip("modal")
    env = {k: v for k, v in os.environ.items() if k != "MODAL_IMAGE_BUILDER_VERSION"}
    code = ("import sys; sys.path.insert(0, 'modal_jobs'); import guard_modal_lib as lib; lib.pin_image_builder(); "
            "from modal.config import config; print(config.get('image_builder_version'))")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and p.stdout.strip() == lib.IMAGE_BUILDER_VERSION, (p.stdout, p.stderr, modal.__version__)


def test_pyarrow_is_a_declared_dependency():
    deps = tomllib.loads(_src("pyproject.toml"))["project"]["dependencies"]
    assert any(re.match(r"pyarrow\b", d) for d in deps)
    assert "'pyarrow>=14'" in _src("modal_jobs/eval.py")
    assert "`pyarrow`" in _src("guard/README.md")


def test_eval_serves_the_pinned_date_template_without_a_date_variable():
    src = _src("modal_jobs/eval.py")
    assert "VLLM_SYSTEM_START_DATE" not in src and "VLLM_SYSTEM_START_DATE" not in _src("modal_jobs/smoke.py")
    assert lib.HARMONY_TEMPLATE_REL.endswith("gpt-oss-harmony-pinned-date.jinja")
    assert (ROOT / lib.HARMONY_TEMPLATE_REL).is_file()
    assert "TEMPLATE_MOUNT" in _src("modal_jobs/smoke.py").split("def vllm_probe")[1].split("def lora_sft_smoke")[0]


# --------------------------------------------------------------------------- detached runs
@pytest.mark.parametrize("path", ["guard/README.md", "modal_jobs/train.py", "modal_jobs/eval.py"])
def test_long_modal_runs_are_detached(path):
    lines = [ln for ln in _src(path).splitlines() if re.search(r"modal run\b.*modal_jobs/(train|eval)\.py", ln)]
    assert lines
    assert all("--detach" in ln for ln in lines), [ln for ln in lines if "--detach" not in ln]


def test_readme_scoring_command_is_neutral():
    text = _src("guard/README.md")
    section = text[text.index("### The scoring command"):text.index("## Making fresh items")]
    assert "organizer" not in section.lower()


# --------------------------------------------------------------------------- an adapter over a merged model
# DPO after SFT trains a new adapter on the merged SFT model (configs/dpo-gptoss20b-lora.yaml). Evaluating it means
# serving that merged directory with the adapter on top; the adapter must name that directory as its base.
MERGED = "/mnt/halo/checkpoints/sft-a/merged"


def test_adapter_over_its_merged_base_passes(tmp_path):
    a = _adapter(tmp_path / "a", base_model_name_or_path=MERGED)
    assert lib.adapter_problems(a, base_dir=MERGED) == ([], [])
    assert lib.adapter_problems(a, base_dir=MERGED + "/") == ([], [])


def test_adapter_over_another_merged_base_is_refused(tmp_path):
    for i, base in enumerate([lib.MODEL, "/mnt/halo/checkpoints/sft-b/merged"]):
        errors, _ = lib.adapter_problems(_adapter(tmp_path / str(i), base_model_name_or_path=base), base_dir=MERGED)
        assert any("not the served base" in e and MERGED in e for e in errors), errors
    errors, _ = lib.adapter_problems(_adapter(tmp_path / "none"), base_dir=MERGED)
    assert any("base_model_name_or_path" in e for e in errors)
