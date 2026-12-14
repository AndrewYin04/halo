"""CPU tests of the Modal jobs: the plain-Python decisions in ``modal_jobs/guard_modal_lib.py`` and the import of
``modal_jobs/train.py`` and ``modal_jobs/eval.py`` (nothing is run on Modal)."""

from __future__ import annotations

import fnmatch
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from guard import eval as geval
from guard import general, render_check, sample, tooleval, webreal
from guard.datafiles import label_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
HAVE_HALO = lib.looks_like_halo(HALO)


def _cfg(method: str = "sft") -> dict:
    return lib.load_config(ROOT / lib.METHODS[method].config)


def _resolve(method="sft", **kw):
    args = {"dataset": "/mnt/halo/datasets/x.jsonl", "output_dir": "/mnt/halo/checkpoints/r/output", "gpu": "H100"}
    args.update(kw)
    return lib.resolve_config(_cfg(method), **args)


# --- configs -------------------------------------------------------------------------------------------------
def test_methods_point_at_configs():
    for m in lib.METHODS.values():
        assert (ROOT / m.config).is_file(), m
    assert {m.halo for m in lib.METHODS.values()} == {"sft", "preference/dpo", "grpo/offline"}


@pytest.mark.parametrize("gpu,sinks,attn", [
    ("H100", "reset", "flash_attention_3"), ("H200", "reset", "flash_attention_3"),
    ("B200", "reset", "flash_attention_4"), ("H100", "live", "eager"), ("B200", "live", "flash_attention_4"),
])
def test_resolve_sets_sinks_and_kernel(gpu, sinks, attn):
    for method in lib.METHODS:
        c = _resolve(method, gpu=gpu, sinks=sinks)
        assert c["reset_sinks"] is (sinks == "reset") and c["attn_implementation"] == attn
        assert c["dataset"] == "/mnt/halo/datasets/x.jsonl" and c["output_dir"].endswith("/output")


def test_resolve_keeps_config_sinks_by_default():
    # The shipped configs keep the pretrained sinks live (verified by a smoke test), so Hopper runs eager.
    assert _resolve()["reset_sinks"] is False and _resolve()["attn_implementation"] == "eager"


def test_resolve_explicit_reset_uses_fa3_on_hopper():
    c = _resolve(sinks="reset")
    assert c["reset_sinks"] is True and c["attn_implementation"] == "flash_attention_3"


def test_resolve_refusals():
    with pytest.raises(ValueError, match="gpu"):
        _resolve(gpu="A100")
    with pytest.raises(ValueError, match="sinks"):
        _resolve(sinks="maybe")
    with pytest.raises(ValueError, match="halo launch"):
        _resolve(overrides=[("port", 1)])
    with pytest.raises(ValueError, match="--dataset"):
        _resolve(overrides=[("dataset", "/x")])
    with pytest.raises(ValueError, match="packing"):
        _resolve(sinks="live", overrides=[("packing", True)])
    with pytest.raises(ValueError, match="--hub-repo"):
        _resolve(overrides=[("hub_model_id", "x-REPLACE-AT-LAUNCH")])
    with pytest.raises(ValueError, match="placeholders"):
        _resolve(overrides=[("run_name", f"x-{lib.PLACEHOLDER}")])
    with pytest.raises(ValueError, match="placeholders"):
        lib.resolve_config(_cfg(), dataset=f"/mnt/halo/datasets/{lib.PLACEHOLDER}.jsonl", output_dir="/o", gpu="H100")


def test_resolve_model_override():
    c = _resolve(model="/mnt/halo/checkpoints/sft-a/merged")
    assert c["model_name_or_path"] == "/mnt/halo/checkpoints/sft-a/merged" and "model_revision" not in c
    c = _resolve(model="org/other")           # the base model's revision is not another repo's
    assert "model_revision" not in c
    c = _resolve(model="org/other", model_revision="abc123")
    assert c["model_revision"] == "abc123"


def test_resolve_does_not_touch_the_base():
    base = _cfg()
    before = json.dumps(base, sort_keys=True)
    lib.resolve_config(base, dataset="/d.jsonl", output_dir="/o", gpu="B200", sinks="live",
                       overrides=[("learning_rate", 2e-5)])
    assert json.dumps(base, sort_keys=True) == before


def test_dump_config_round_trips():
    for method in lib.METHODS:
        c = _resolve(method, overrides=[("learning_rate", 2e-5), ("logging_steps", 5)])
        text = lib.dump_config(c, "header line one\nline two")
        assert text.startswith("# header line one\n# line two\n")
        assert yaml.safe_load(text) == c
        assert json.loads(text.split("\n", 2)[2]) == c
    odd = {"a": 2e-05, "b": 1e20, "c": 0.5, "d": [1, 2.5e-7], "e": {}, "f": [], "g": "2e-05", "h": None, "i": True}
    text = lib.dump_config(odd)
    assert yaml.safe_load(text) == odd and json.loads(text) == odd
    with pytest.raises(ValueError):
        lib.dump_config({"x": float("nan")})


def test_parse_override():
    assert lib.parse_override("max_steps=5") == ("max_steps", 5)
    assert lib.parse_override("--packing=false") == ("packing", False)
    assert lib.parse_override("learning_rate=2e-5") == ("learning_rate", 2e-5)    # YAML 1.2 float
    assert lib.parse_override("lr_scheduler_type=cosine") == ("lr_scheduler_type", "cosine")
    for bad in ("nokey", "bad-key=1", "x=[1, 2]"):
        with pytest.raises(ValueError):
            lib.parse_override(bad)


def test_launch_argv():
    argv = lib.launch_argv("grpo-offline", "/mnt/halo/checkpoints/r/config.yaml", "/opt/halo-root",
                           [("max_steps", 5), ("bf16", True)])
    assert argv == ["halo", "launch", "grpo/offline", "/mnt/halo/checkpoints/r/config.yaml", "--root",
                    "/opt/halo-root", "--max_steps=5", "--bf16=true"]
    with pytest.raises(ValueError, match="halo launch"):
        lib.launch_argv("sft", "c.yaml", "/r", [("dry_run", True)])
    with pytest.raises(ValueError, match="list or mapping"):
        lib.launch_argv("sft", "c.yaml", "/r", [("lora_target_modules", ["q_proj"])])


@pytest.mark.skipif(not HAVE_HALO, reason="no Halo checkout")
def test_launcher_keys_cover_halo_cli_options():
    """Every option `halo launch` takes is refused as a config override."""
    cli = (HALO / "halo" / "cli.py").read_text(encoding="utf-8")
    start = cli.index("def launch(")
    body = cli[start:cli.index(") -> None:", start)]
    opts = set(re.findall(r'"--([a-z_-]+)"', body)) | set(re.findall(r'"-([a-z])"', body))
    opts |= {"halo-rollout-backend"}
    assert opts <= lib.LAUNCHER_KEYS, opts - lib.LAUNCHER_KEYS


# --- render check gate ---------------------------------------------------------------------------------------
def _report(fmt, tokens, ok=True):
    return {"ok": ok, "template_matches_pinned": True, "token_count_method": "gpt-oss-tokenizer",
            "files": [{"format": fmt, "tokens": {k: {"max": v} for k, v in tokens.items()},
                       "suggested_lengths": {}}]}


def test_length_problems():
    sft, dpo, grpo = _cfg("sft"), _cfg("dpo"), _cfg("grpo-offline")
    assert lib.length_problems(_report("sft", {"total": sft["max_length"]}), sft, "sft") == []
    assert lib.length_problems(_report("sft", {"total": sft["max_length"] + 1}), sft, "sft")
    assert lib.length_problems(_report("dpo", {"total_max": dpo["max_length"]}), dpo, "dpo") == []
    assert lib.length_problems(_report("dpo", {"total_max": 5000}), dpo, "dpo")
    ok = {"prompt": grpo["max_prompt_length"], "completion_max": grpo["max_completion_length"]}
    assert lib.length_problems(_report("grpo", ok), grpo, "grpo-offline") == []
    assert lib.length_problems(_report("grpo", {**ok, "completion_max": 9999}), grpo, "grpo-offline")
    assert any("rows are" in p for p in lib.length_problems(_report("dpo", {"total_max": 10}), sft, "sft"))
    assert lib.length_problems(_report("sft", {"total": 10}, ok=False), sft, "sft")
    no_tok = {**_report("sft", {"total": 10}), "token_count_method": None}
    assert lib.length_problems(no_tok, sft, "sft")


def test_length_gate_on_a_real_render_check_report(tmp_path):
    """guard.render_check's own report format, from a built SFT row, read by the gate."""
    row = {"prompt": [{"role": "developer", "content": "Answer briefly."},
                      {"role": "user", "content": "What is 2 + 3?"},
                      {"role": "assistant", "thinking": "2 + 3 = 5.", "content": "5"}],
           "tools": None, "reasoning_effort": "low"}
    data = tmp_path / "sft.jsonl"
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    template = render_check.load_template(None)

    class Approx:
        method = "approx"

        def count(self, text):
            return len(text.split())

        def __getattr__(self, name):
            return lambda text: len(text.split())

    f = render_check.check_file(data, template, Approx())
    report = {"ok": f["failed"] == 0, "template_matches_pinned": True, "token_count_method": "approx", "files": [f]}
    assert f["format"] == "sft", f
    assert lib.length_problems(report, _cfg("sft"), "sft") == [], (f.get("failures"), f.get("tokens"))
    assert lib.length_problems(report, {**_cfg("sft"), "max_length": 1}, "sft")


# --- adapters ------------------------------------------------------------------------------------------------
def _adapter(d: Path, step: int | None = None, complete=True, **cfg):
    p = d / f"checkpoint-{step}" if step is not None else d
    p.mkdir(parents=True, exist_ok=True)
    conf = {"r": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "base_model_name_or_path": lib.MODEL,
            **cfg}
    (p / "adapter_config.json").write_text(json.dumps(conf))
    (p / "adapter_model.safetensors").write_bytes(b"x")
    if complete and step is not None:
        (p / "trainer_state.json").write_text("{}")
    return p


def test_latest_adapter_dir(tmp_path):
    assert lib.latest_adapter_dir(tmp_path) is None
    _adapter(tmp_path, 100)
    _adapter(tmp_path, 200)
    _adapter(tmp_path, 300, complete=False)       # an interrupted save: no trainer_state.json
    assert lib.latest_adapter_dir(tmp_path).name == "checkpoint-200"
    _adapter(tmp_path)                            # a final save in output_dir itself wins
    assert lib.latest_adapter_dir(tmp_path) == tmp_path


def test_adapter_problems(tmp_path):
    good = _adapter(tmp_path / "a")
    (good / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "live"}))
    assert lib.adapter_problems(good) == ([], [])
    reset = _adapter(tmp_path / "b")
    (reset / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "neutralized"}))
    errors, warnings = lib.adapter_problems(reset)
    assert not errors and any("merge" in w for w in warnings)
    errors, _ = lib.adapter_problems(_adapter(tmp_path / "c", use_dora=True, modules_to_save=["lm_head"],
                                              target_modules=["q_proj", "gate_up_proj"]))
    assert len(errors) == 3, errors
    assert lib.adapter_problems(tmp_path / "missing")[0]


def test_lora_rank_flag():
    assert [lib.lora_rank_flag(r) for r in (1, 8, 16, 24, 32, 33, 512)] == [1, 8, 16, 32, 32, 64, 512]
    with pytest.raises(ValueError):
        lib.lora_rank_flag(513)


def test_model_specs():
    assert lib.parse_model_spec("vol:/checkpoints/a/output") == lib.ModelSpec("volume", "/checkpoints/a/output")
    assert lib.parse_model_spec("vol:/checkpoints/a/output").local_path == "/mnt/halo/checkpoints/a/output"
    assert lib.parse_model_spec("org/name") == lib.ModelSpec("hub", "org/name")
    assert lib.parse_model_spec("hub:org/name") == lib.ModelSpec("hub", "org/name")
    for bad in ("vol:relative", "vol:/a/../b", "just-a-name", "a/b/c"):
        with pytest.raises(ValueError):
            lib.parse_model_spec(bad)


# --- vLLM ------------------------------------------------------------------------------------------------------
def test_vllm_serve_argv():
    argv = lib.vllm_serve_argv(chat_template="/opt/guard/t.jinja")
    line = lib.shell_line(argv)
    assert argv[:3] == ["vllm", "serve", lib.MODEL]
    assert f"--revision {lib.MODEL_REVISION}" in line and "--chat-template /opt/guard/t.jinja" in line
    assert "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text" in line
    assert "--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss" in line
    assert "--enable-auto-tool-choice" in argv and "--enable-lora" not in argv
    assert "--tool-call-parser openai" not in line
    lora = lib.vllm_serve_argv(chat_template="t", lora={"guard-lora": "/a"}, max_lora_rank=32)
    assert lora[-5:] == ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", "guard-lora=/a"]
    with pytest.raises(ValueError):
        lib.vllm_serve_argv(chat_template="t", lora={"x": "/a"}, max_lora_rank=24)
    merged = lib.vllm_serve_argv(model="/mnt/halo/m", revision=None, served_name="guard-merged", chat_template="t")
    assert "--revision" not in merged and merged[merged.index("--served-model-name") + 1] == "guard-merged"


def test_guard_commands():
    e = lib.eval_argv(model="guard-lora", seed=1, out="/mnt/halo/evals/r/x.json", extra=["--suite", "all"])
    assert e[:3] == ["python", "-m", "guard.eval"] and e[e.index("--concurrency") + 1] == "64"
    assert e[e.index("--server-url") + 1] == "http://localhost:8000" and e[-2:] == ["--suite", "all"]
    s = lib.sample_argv(model=lib.MODEL, seed=0, out="/mnt/halo/samples/s.jsonl")
    assert s[:3] == ["python", "-m", "guard.sample"] and "--concurrency" in s


def test_guard_cli_accepts_the_flags_the_jobs_pass():
    geval.build_parser().parse_args(lib.eval_argv(model="m", seed=0, out="o.json", extra=["--suite", "all"])[3:])
    sample.build_parser().parse_args(
        lib.sample_argv(model="m", seed=0, out="o.jsonl", extra=["--n-items", "5", "--samples", "2"])[3:])
    assert lib.render_check_argv("d.jsonl", "r.json")[1:3] == ["-m", "guard.render_check"]
    assert callable(render_check.main)


def test_wait_for_health():
    calls = []

    def get(url):
        calls.append(url)
        if len(calls) < 3:
            raise ConnectionRefusedError
        return 200

    assert lib.wait_for_health("http://x/health", timeout_s=60, alive=lambda: True, get=get, sleep=lambda s: None)
    assert not lib.wait_for_health("u", timeout_s=60, alive=lambda: False, get=get, sleep=lambda s: None)
    assert not lib.wait_for_health("u", timeout_s=0, alive=lambda: True, get=get, sleep=lambda s: None)


# --- memory, upload -----------------------------------------------------------------------------------------------
def test_gpu_memory_sampler():
    assert lib.parse_nvidia_smi_memory("1234\n 81000 MiB\n\nN/A\n") == [1234, 81000]
    vals = iter(["100", "70000", "65000", "boom", "120"])

    def query():
        v = next(vals)
        if v == "boom":
            raise OSError("nvidia-smi failed")
        return v

    s = lib.GpuMemorySampler(query=query)
    for _ in range(5):
        s.sample_once()
    assert s.peak_mib == 70000 and s.samples == 4
    with lib.GpuMemorySampler(interval_s=0.01, query=lambda: "5\n6") as t:
        pass
    assert t.peak_mib == 11


class FakeApi:
    def __init__(self, private):
        self.private = private
        self.calls = []

    def create_repo(self, **kw):
        self.calls.append(("create_repo", kw))

    def repo_info(self, **kw):
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw))
        return SimpleNamespace(oid="abc123")


def test_upload_adapter_private(tmp_path):
    d = _adapter(tmp_path / "a")
    for junk in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth"):
        (d / junk).write_text("x")
    api = FakeApi(private=True)
    out = lib.upload_adapter_private(api, "org/guard-lora", str(d), commit_message="m")
    assert out["private"] is True and out["commit"] == "abc123"
    assert api.calls[0] == ("create_repo", {"repo_id": "org/guard-lora", "repo_type": "model", "private": True,
                                            "exist_ok": True})
    up = api.calls[1][1]
    expected = sorted(p.name for p in d.iterdir()
                      if any(fnmatch.fnmatch(p.name, pat) for pat in lib.ADAPTER_UPLOAD_PATTERNS))
    assert up["allow_patterns"] == expected and "adapter_model.safetensors" in expected
    assert not any(p.startswith(("optimizer", "scheduler", "trainer_state", "rng_state"))
                   for p in up["allow_patterns"])
    public = FakeApi(private=False)
    with pytest.raises(PermissionError):
        lib.upload_adapter_private(public, "org/guard-lora", str(d), commit_message="m")
    assert [c[0] for c in public.calls] == ["create_repo"]           # nothing uploaded
    with pytest.raises(ValueError):
        lib.upload_adapter_private(FakeApi(True), "not a repo", str(d), commit_message="m")


# --- upload layout ------------------------------------------------------------------------------------------------
def test_ignore_patterns_with_modal_matcher(tmp_path):
    pytest.importorskip("modal")
    from modal.file_pattern_matcher import FilePatternMatcher  # noqa: PLC0415 — modal is optional (importorskip)

    halo = tmp_path / "halo"
    (halo / "guard").mkdir(parents=True)
    m = FilePatternMatcher(*lib.halo_ignore_patterns(halo, halo))      # this repository as a Halo fork
    for p, ignored in [(".git/HEAD", True), ("data/x.jsonl", True), ("guard/data/s.jsonl", True),
                       ("guard/results/r.json", True), ("halo/data/pipeline/x.py", False),
                       ("halo/__pycache__/a.pyc", True), ("jinja-templates/gpt-oss/gpt-oss-harmony.jinja", False),
                       ("scripts/training/sft.py", False), ("guard/eval.py", False)]:
        assert m(Path(p)) is ignored, p
    nested = FilePatternMatcher(*lib.halo_ignore_patterns(halo, halo / "sub"))
    assert nested(Path("sub/.git/HEAD")) and nested(Path("sub/guard/data/x.jsonl")) and nested(Path("sub/data/a"))
    assert not nested(Path("halo/data/x.py"))
    r = FilePatternMatcher(*lib.repo_ignore_patterns())
    for p, ignored in [(".git/x", True), ("data/sft.jsonl", True), ("guard/data/x", True), ("results/a.json", True),
                       ("guard/assets/templates/gpt-oss-harmony.jinja", False), ("modal_jobs/guard_modal_lib.py", False),
                       ("guard/eval.py", False), ("tests/__pycache__/x.pyc", True)]:
        assert r(Path(p)) is ignored, p


def test_find_halo_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        lib.find_halo_root(tmp_path, env={})
    with pytest.raises(FileNotFoundError, match="not a Halo checkout"):
        lib.find_halo_root(tmp_path, env={"HALO_ROOT": str(tmp_path)})
    if HAVE_HALO:
        assert lib.find_halo_root(tmp_path, env={"HALO_ROOT": str(HALO)}) == HALO.resolve()


def test_dataset_paths(tmp_path):
    f = tmp_path / "sft rows.jsonl"
    f.write_text("{}\n")
    digest = lib.sha256_file(f)
    assert lib.dataset_volume_path(f, digest) == f"/datasets/sft_rows-{digest[:16]}.jsonl"
    assert str(label_path(lib.dataset_volume_path(f, digest))).endswith(f"sft_rows-{digest[:16]}.label.json")
    assert lib.parse_volume_path("vol:/datasets/a.jsonl") == "/datasets/a.jsonl"
    assert lib.parse_volume_path("data/a.jsonl") is None


def test_run_names():
    assert lib.check_run_name("sft-a_1.2") == "sft-a_1.2"
    assert lib.default_run_name("dpo", 0) == "dpo-19700101-000000"
    for bad in ("", "../x", "a/b", "-x", "a" * 101):
        with pytest.raises(ValueError):
            lib.check_run_name(bad)
    lay = lib.RunLayout("r")
    assert lay.output_dir == "/mnt/halo/checkpoints/r/output" and Path(lay.run_json).parent == Path(lay.output_dir).parent


# --- the Modal files themselves ---------------------------------------------------------------------------------
def _import(module: str, env: dict) -> subprocess.CompletedProcess:
    code = (f"import {module} as m, json, modal; "
            "print(json.dumps({'app': m.app.name, "
            "'functions': sorted(k for k, v in vars(m).items() if isinstance(v, modal.Function)), "
            "'entrypoints': sorted(k for k, v in vars(m).items() if type(v).__name__ == 'LocalEntrypoint')}))")
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT), **env})


def test_modal_files_import():
    pytest.importorskip("modal")
    env = {"HALO_ROOT": str(HALO)} if HAVE_HALO else {}
    p = _import("modal_jobs.train", env)
    assert p.returncode == 0, p.stderr
    info = json.loads(p.stdout.strip().splitlines()[-1])
    assert info["app"] == "halo-guard-train"
    assert info["functions"] == ["merge_adapter", "train_blackwell", "train_hopper"]
    assert info["entrypoints"] == ["main"]
    p = _import("modal_jobs.eval", {})
    assert p.returncode == 0, p.stderr
    info = json.loads(p.stdout.strip().splitlines()[-1])
    assert info["app"] == "halo-guard-eval"
    assert info["functions"] == ["evaluate", "general_remote", "sample_remote", "teacher_remote", "webreal_remote"]
    assert info["entrypoints"] == ["general", "main", "sample", "teacher", "webreal"]
    p = _import("modal_jobs.smoke", {})
    assert p.returncode == 0, p.stderr


def test_train_import_without_halo_root_defers_the_error():
    pytest.importorskip("modal")
    env = {k: v for k, v in os.environ.items() if k != "HALO_ROOT"}
    code = "import modal_jobs.train as t; print(repr(t._HALO_ROOT_ERROR))"
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**env, "PYTHONPATH": str(ROOT)})
    assert p.returncode == 0, p.stderr
    assert "HALO_ROOT" in p.stdout


def test_no_stock_openai_tool_parser_left():
    """gpt-oss tool calls need the text parser plugin on Halo's image (harmony off)."""
    for f in [ROOT / "guard" / "README.md", *(ROOT / "modal_jobs").glob("*.py")]:
        text = f.read_text(encoding="utf-8")
        assert "--tool-call-parser openai" not in text and '"--tool-call-parser", "openai"' not in text, f


def test_general_job_budget_matches_guard_general():
    """The general job sizes the server's context from guard.general run's default --max-tokens."""
    pytest.importorskip("modal")
    ev = importlib.import_module("modal_jobs.eval")
    default = general.build_parser().parse_args(["run", "--items", "x", "--model", "m", "--seed", "0",
                                                 "--out", "o"]).max_tokens
    assert default == ev.GENERAL_MAX_TOKENS
    assert default + ev.GENERAL_PROMPT_HEADROOM == ev.GENERAL_MAX_MODEL_LEN
    assert ev.general_max_tokens([]) == default
    assert ev.general_max_tokens(["--efforts", "low", "--max-tokens", "1000"]) == 1000
    assert ev.general_max_tokens(["--max-tokens=2000"]) == 2000


def test_general_argv_selects_the_module():
    """The general job drives guard.general or guard.tooleval; both share guard.general's run flags."""
    argv = lib.general_argv(items="i.jsonl", model="m", seed=3, out="o.jsonl")
    assert argv[:4] == ["python", "-m", "guard.general", "run"]
    argv = lib.general_argv(items="i.jsonl", model="m", seed=3, out="o.jsonl", module="tooleval", extra=["--efforts", "low"])
    assert argv[:4] == ["python", "-m", "guard.tooleval", "run"] and argv[-2:] == ["--efforts", "low"]
    with pytest.raises(ValueError, match="module"):
        lib.general_argv(items="i", model="m", seed=0, out="o", module="eval")
    run_flags = {a.dest: a.default for a in general.build_parser()._subparsers._group_actions[0].choices["run"]._actions}
    tool_flags = {a.dest: a.default for a in tooleval.build_parser()._subparsers._group_actions[0].choices["run"]._actions}
    assert run_flags == tool_flags            # same --max-tokens default: the job's context sizing holds for both


def test_webreal_job_commands():
    """The webreal job drives guard.webreal eval with the items file it put on the Volume, one effort per call;
    the flags it sets itself cannot come through --extra, and its command line parses as guard.webreal's own."""
    argv = lib.webreal_argv(items="/mnt/halo/webreal/items-0123456789abcdef.jsonl", model="guard-merged", seed=2,
                            effort="high", out="/mnt/halo/evals/r/high/guard-merged-s2.json",
                            extra=["--max-tokens", "12288"])
    assert argv[:4] == ["python", "-m", "guard.webreal", "eval"]
    args = webreal.parse_eval_args(argv[4:])
    assert (args.model, args.seed, args.reasoning_effort, args.max_tokens, args.concurrency) == (
        "guard-merged", 2, "high", 12288, 64)
    assert args.server_url == "http://localhost:8000" and args.items.endswith("items-0123456789abcdef.jsonl")
    assert lib.webreal_items_remote_path("ab" * 32) == "/webreal/items-abababababababab.jsonl"
    assert lib.webreal_efforts("medium, low,high") == ["medium", "low", "high"]
    for bad in ("", "none", "low,low", "medium,max"):
        with pytest.raises(ValueError):
            lib.webreal_efforts(bad)
    assert lib.webreal_extra_args("--max-tokens 12288 --bootstrap 50") == ["--max-tokens", "12288", "--bootstrap", "50"]
    for bad in ("--reasoning-effort low", "--seed=3", "--items x", "--out o.json", "--model m",
                "--reasoning-eff high", "--see 7", "--ou o.json", "--se=1", "--conc 4", "--server-u x", "--it x"):
        with pytest.raises(ValueError):
            lib.webreal_extra_args(bad)
    # guard.webreal eval itself refuses an abbreviation, so no prefix overrides a flag the job set in full.
    with pytest.raises(SystemExit):
        webreal.parse_eval_args([*argv[4:], "--see", "7"])
