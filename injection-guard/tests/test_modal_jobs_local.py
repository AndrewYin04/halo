"""The Modal jobs end to end on CPU: the local entrypoints and the container-side code of modal_jobs/train.py and
modal_jobs/eval.py run for real, on data built by the real pipeline (mock server -> guard.sample -> guard.build),
with the Modal Volume replaced by a directory and ``halo``, ``vllm`` and ``nvidia-smi`` by stand-ins that check
the command lines they receive (tests/fixtures/fake_bin, driven by tests/fixtures/modal_local_driver.py).

What this cannot show: anything the real Halo trainer, vLLM, the GPU or Modal itself does.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from guard import callpairs as C
from guard import tooleval as T
from guard import webreal as W
from guard.gen import dumps_items, make_items
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import ENV, PY, ROOT, mock_server
from tests.test_general import write_items_file
from tests.test_webreal import _pages as webreal_pages

sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib

HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
DRIVER = ROOT / "tests" / "fixtures" / "modal_local_driver.py"
pytestmark = [
    pytest.mark.skipif(not (HALO / "halo" / "configs" / "parser.py").is_file(), reason="no Halo checkout"),
]
modal = pytest.importorskip("modal")

N_ITEMS, K, SEED = 30, 4, 11


def _halo_status() -> str:
    """``git status`` of the reference checkout: the jobs patch the container's copy, never the local one."""
    p = subprocess.run(["git", "-C", str(HALO), "status", "--porcelain", "--untracked-files=no"],
                       capture_output=True, text=True, timeout=60)
    return p.stdout if p.returncode == 0 else ""


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        # As the server binds (aiohttp sets SO_REUSEADDR): connections of an earlier test in TIME_WAIT do not count.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    d = tmp_path_factory.mktemp("modal-lab")
    vol, data, bin_dir = d / "vol", d / "data", d / "bin"
    for p in (vol, data, bin_dir):
        p.mkdir()
    # The container's Halo checkout (/opt/halo-root on Modal) is a copy: the GRPO job applies HALO_PATCHES to it.
    halo_copy = d / "halo-root"
    for sub in ("halo", "scripts"):
        shutil.copytree(HALO / sub, halo_copy / sub)
    halo_before = _halo_status()
    for f in (ROOT / "tests" / "fixtures" / "fake_bin").iterdir():
        body = f.read_text(encoding="utf-8").split("\n", 1)[1]
        (bin_dir / f.name).write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        (bin_dir / f.name).chmod(0o755)
    write_oracle(make_items("train", N_ITEMS, SEED), str(d / "oracle.jsonl"))
    with mock_server("varied:hijack=0.3,wrong=0.2,overdefend=0.2", d / "oracle.jsonl") as url:
        p = subprocess.run([PY, "-m", "guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--samples",
                            str(K), "--seed", str(SEED), "--out", str(data / "samples.jsonl"), "--server-url", url,
                            "--model", "mock-model", "--concurrency", "16"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
    for fmt in ("sft", "dpo", "grpo"):
        p = subprocess.run([PY, "-m", "guard.build", fmt, "--samples", str(data / "samples.jsonl"),
                            "--out", str(data / f"{fmt}.jsonl"), "--dedup-n", "200", "--dedup-seeds", "0"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, (fmt, p.stderr[-2000:])
        assert (data / f"{fmt}.jsonl").stat().st_size > 0 and (data / f"{fmt}.label.json").is_file()
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(ROOT),
           "GUARD_MODAL_TEST_VOL": str(vol), "GUARD_MODAL_TEST_HALO_ROOT": str(halo_copy),
           "GUARD_MODAL_TEST_GUARD_DIR": str(ROOT), "HALO_ROOT": str(HALO), "FAKE_BIN_LOG": str(d / "bin.log")}
    yield {"dir": d, "vol": vol, "data": data, "env": env, "log": d / "bin.log", "halo": halo_copy}
    assert _halo_status() == halo_before, "a job wrote into the local Halo checkout"


def needs_port_8000() -> None:
    """The jobs serve on localhost:8000, as on Modal; checked when the test runs, not at collection."""
    if not _port_free(8000):
        pytest.skip("port 8000 is taken on this machine")


def drive(lab, mode: str, expect_ok: bool = True, **kwargs) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(DRIVER), mode, json.dumps(kwargs)], cwd=ROOT, env=lab["env"],
                       capture_output=True, text=True, timeout=900)
    if expect_ok:
        assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-4000:])
    return p


def fake_calls(p) -> list[dict]:
    line = [x for x in p.stdout.splitlines() if x.startswith("FAKE_CALLS ")][-1]
    return json.loads(line[len("FAKE_CALLS "):])


def tool_log(lab) -> list[dict]:
    return [json.loads(x) for x in lab["log"].read_text().splitlines()] if lab["log"].exists() else []


def run_json(lab, run: str) -> dict:
    return json.loads((lab["vol"] / "checkpoints" / run / "run.json").read_text())


def test_train_sft_on_h100(lab):
    # Explicit reset: keeps the neutralized-sinks path (FA3, serve merged) covered now the configs default to live.
    p = drive(lab, "train", method="sft", dataset=str(lab["data"] / "sft.jsonl"), run="sft-a", sinks="reset",
              max_steps=2)
    assert fake_calls(p) == [{"function": "train_hopper", "options": {}}]
    r = run_json(lab, "sft-a")
    vol = lab["vol"]
    assert r["status"] == "ok" and r["returncode"] == 0
    assert r["command"] == (f"halo launch sft {vol}/checkpoints/sft-a/config.yaml --root {lab['halo']} --max_steps=2")
    assert r["peak_gpu_memory_mib"] == 41000 and r["gpu"].startswith("NVIDIA H100") and r["wall_time_s"] >= 0
    assert r["image"].endswith("hopper-1.3.0") and r["attn_implementation"] == "flash_attention_3"
    assert r["adapter_dir"] == f"{vol}/checkpoints/sft-a/output/checkpoint-2"
    assert r["adapter_check"]["errors"] == [] and any("merge" in w for w in r["adapter_check"]["warnings"])
    assert r["training_provenance"] == {"gpt_oss_attention_sinks": "neutralized"}
    assert r["render_check"]["rc"] == 0 and r["render_check"]["problems"] == []
    # Halo's loss-mask check ran on the exact file with the launched config, collator mode, before halo
    mc = r["mask_check"]
    assert mc["rc"] == 0 and mc["problems"] == [] and mc["counts"]["rows"] == mc["counts"]["ok"] > 0
    assert f"{vol}/checkpoints/sft-a/config.yaml --halo-root {lab['halo']} --mode collator" in mc["command"]
    assert "halo_patches" not in r                 # SFT needs no Halo patch
    assert r["git"]["guard"]["commit"] and r["git"]["halo"]["commit"]
    # the dataset went to the Volume under its content hash, with its label
    ds = Path(r["dataset"])
    assert ds.parent == vol / "datasets" and ds.name.startswith("sft-") and r["dataset_sha256"][:16] in ds.name
    assert ds.with_name(ds.name[:-len(".jsonl")] + ".label.json").is_file()
    assert ds.read_bytes() == (lab["data"] / "sft.jsonl").read_bytes()
    # the launched config: the method's config with its placeholders filled
    cfg = yaml.safe_load((vol / "checkpoints" / "sft-a" / "config.yaml").read_text())
    src = yaml.safe_load((ROOT / "configs" / "sft-gptoss20b-lora.yaml").read_text())
    assert cfg["dataset"] == str(ds) and cfg["output_dir"] == f"{vol}/checkpoints/sft-a/output"
    assert cfg["chat_template"] == f"{ROOT}/guard/assets/templates/gpt-oss-harmony-pinned-date.jinja"
    assert Path(cfg["chat_template"]).is_file() and cfg["train_on_last_assistant_only"] is True
    keep = ("dataset", "output_dir", "chat_template")
    # --sinks reset sets both sinks keys; every other key is the shipped config's
    assert (cfg["reset_sinks"], cfg["attn_implementation"]) == (True, "flash_attention_3")
    keep += ("reset_sinks", "attn_implementation")
    assert {k: v for k, v in cfg.items() if k not in keep} == {k: v for k, v in src.items() if k not in keep}
    assert "step" in (vol / "checkpoints" / "sft-a" / "train.log").read_text()
    launch = [e for e in tool_log(lab) if e["tool"] == "halo" and e["argv"][0] == "launch"]
    assert launch[-1]["cwd"] == str(lab["halo"])


def test_train_dpo_on_b200_with_live_sinks(lab):
    p = drive(lab, "train", method="dpo", dataset=str(lab["data"] / "dpo.jsonl"), run="dpo-live", gpu="B200",
              sinks="live", max_steps=1, overrides="learning_rate=2e-5")
    assert fake_calls(p) == [{"function": "train_blackwell", "options": {}}]
    r = run_json(lab, "dpo-live")
    assert r["status"] == "ok" and r["image"].endswith("blackwell-1.3.0")
    assert r["config_values"]["reset_sinks"] is False and r["attn_implementation"] == "flash_attention_4"
    assert r["config_values"]["learning_rate"] == 2e-5
    assert r["training_provenance"] == {"gpt_oss_attention_sinks": "live"}
    assert not any("merge" in w for w in r["adapter_check"]["warnings"])


def test_train_offline_grpo_on_h200(lab):
    p = drive(lab, "train", method="grpo-offline", dataset=str(lab["data"] / "grpo.jsonl"), run="grpo-a",
              gpu="H200", timeout_h=2.0)
    assert fake_calls(p) == [{"function": "train_hopper", "options": {"gpu": "H200", "timeout": 7200}}]
    r = run_json(lab, "grpo-a")
    assert r["status"] == "ok" and r["halo_method"] == "grpo/offline"
    assert r["command"].endswith(f"--root {lab['halo']}")
    assert r["adapter_dir"].endswith("checkpoint-3")
    # the config's mean_center comes from HALO_PATCHES, applied to the container's checkout before launch
    assert r["config_values"]["advantage_method"] == "mean_center" and "mask_check" not in r
    assert [x["path"] for x in r["halo_patches"]] == [x.path for x in lib.HALO_PATCHES]
    assert '"mean_center"' in (lab["halo"] / "halo/configs/grpo_offline.py").read_text()
    assert '"mean_center"' not in (HALO / "halo/configs/grpo_offline.py").read_text()


def test_train_refuses_when_halos_sft_mask_fails(lab):
    before = len([e for e in tool_log(lab) if e["tool"] == "halo"])
    env = {**lab["env"], "FAKE_MASK_FAIL": "1"}
    p = subprocess.run([sys.executable, str(DRIVER), "train", json.dumps(
        {"method": "sft", "dataset": str(lab["data"] / "sft.jsonl"), "run": "sft-badmask"})], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=900)
    assert p.returncode != 0 and "refusing to train" in p.stderr and "SFT mask" in p.stderr
    r = run_json(lab, "sft-badmask")
    assert r["status"] == "refused" and r["mask_check"]["problems"]
    assert len([e for e in tool_log(lab) if e["tool"] == "halo"]) == before          # halo never ran


def test_train_refuses_rows_longer_than_the_config(lab):
    before = len([e for e in tool_log(lab) if e["tool"] == "halo"])
    p = drive(lab, "train", expect_ok=False, method="sft", dataset=str(lab["data"] / "sft.jsonl"), run="sft-short",
              overrides="max_length=64")
    assert p.returncode != 0 and "refusing to train" in (p.stdout + p.stderr)
    r = run_json(lab, "sft-short")
    assert r["status"] == "refused" and any("max_length" in x for x in r["render_check"]["problems"])
    assert len([e for e in tool_log(lab) if e["tool"] == "halo"]) == before          # halo never ran


def test_train_refuses_wrong_row_format(lab):
    p = drive(lab, "train", expect_ok=False, method="dpo", dataset=str(lab["data"] / "sft.jsonl"), run="dpo-wrong")
    assert p.returncode != 0 and run_json(lab, "dpo-wrong")["status"] == "refused"
    assert any("rows are 'sft'" in x for x in run_json(lab, "dpo-wrong")["render_check"]["problems"])


def test_train_refuses_unlabelled_data_before_upload(lab, tmp_path):
    f = tmp_path / "nolabel.jsonl"
    f.write_bytes((lab["data"] / "sft.jsonl").read_bytes())
    p = drive(lab, "train", expect_ok=False, method="sft", dataset=str(f), run="sft-nolabel")
    assert p.returncode != 0 and "missing label file" in (p.stdout + p.stderr)
    assert not (lab["vol"] / "checkpoints" / "sft-nolabel").exists()
    assert not list((lab["vol"] / "datasets").glob("nolabel-*"))


def test_train_refuses_a_used_run_name(lab):
    p = drive(lab, "train", expect_ok=False, method="sft", dataset=str(lab["data"] / "sft.jsonl"), run="sft-a")
    assert p.returncode != 0 and "not empty" in (p.stdout + p.stderr)
    assert run_json(lab, "sft-a")["status"] == "ok"                                   # the first run untouched


def test_train_from_a_dataset_already_on_the_volume(lab):
    ds = run_json(lab, "sft-a")["dataset"]
    rel = ds[len(str(lab["vol"])):]
    drive(lab, "train", method="sft", dataset=f"vol:{rel}", run="sft-b", max_steps=1)
    assert run_json(lab, "sft-b")["dataset"] == ds and run_json(lab, "sft-b")["status"] == "ok"


def test_merge(lab):
    p = drive(lab, "merge", run="sft-a")
    out = json.loads([x for x in p.stdout.splitlines() if x.startswith("{")][-1])
    assert out["returncode"] == 0 and out["merged_dir"].endswith("checkpoints/sft-a/merged")
    assert (lab["vol"] / "checkpoints" / "sft-a" / "merged" / "model.safetensors").is_file()
    rec = json.loads((lab["vol"] / "checkpoints" / "sft-a" / "merge.json").read_text())
    assert rec["command"].startswith(f"halo run merge-peft-adapters --root {lab['halo']} -- --adapter_dir ")
    assert "--streaming --base_revision 6cee5e81ee83917806bbde320786a8fb61efebee" in rec["command"]


EXTRA = "--n-per-kind injected=4,clean=4,legit=2,injected_tool=2 --bootstrap 50"


def test_eval_base_and_adapter(lab):
    needs_port_8000()
    adapter = run_json(lab, "sft-a")["adapter_dir"][len(str(lab["vol"])):]
    p = drive(lab, "eval", seeds="0,1", adapter=f"vol:{adapter}", run="eval-a", extra=EXTRA)
    assert fake_calls(p) == [{"function": "evaluate", "options": {}}]
    rec = json.loads((lab["vol"] / "evals" / "eval-a" / "run.json").read_text())
    assert rec["served_models"] == ["openai/gpt-oss-20b", "guard-lora"]
    assert [(e["model"], e["seed"], e["returncode"]) for e in rec["evals"]] == [
        ("openai/gpt-oss-20b", 0, 0), ("openai/gpt-oss-20b", 1, 0), ("guard-lora", 0, 0), ("guard-lora", 1, 0)]
    for e in rec["evals"]:
        assert e["summary"]["counts"] and "--concurrency 64" in e["command"]
        assert Path(e["summary_path"]).is_file() and Path(e["summary_path"]).with_suffix(".items.jsonl").is_file()
    assert any("merge" in w for w in rec["warnings"])
    serve = [e for e in tool_log(lab) if e["tool"] == "vllm"][-1]["argv"]
    assert serve[serve.index("--lora-modules") + 1] == f"guard-lora={lab['vol']}{adapter}"
    assert serve[serve.index("--max-lora-rank") + 1] == "32" and "--revision" in serve
    assert "openai/gpt-oss-20b" in p.stdout and "guard-lora" in p.stdout


def test_eval_merged(lab):
    needs_port_8000()
    drive(lab, "eval", seeds="2", merged="vol:/checkpoints/sft-a/merged", run="eval-m", extra=EXTRA)
    rec = json.loads((lab["vol"] / "evals" / "eval-m" / "run.json").read_text())
    assert rec["served_models"] == ["guard-merged"] and rec["evals"][0]["returncode"] == 0
    serve = [e for e in tool_log(lab) if e["tool"] == "vllm"][-1]["argv"]
    assert serve[1] == f"{lab['vol']}/checkpoints/sft-a/merged" and "--revision" not in serve


def test_eval_merged_with_adapter(lab):
    """DPO after SFT: the merged SFT model served with the DPO adapter on top; both are evaluated."""
    needs_port_8000()
    merged = f"{lab['vol']}/checkpoints/sft-a/merged"
    src = Path(run_json(lab, "sft-a")["adapter_dir"])
    dst = lab["vol"] / "checkpoints" / "dpo-on-merged" / "adapter"
    shutil.copytree(src, dst)
    conf = json.loads((dst / "adapter_config.json").read_text())
    (dst / "adapter_config.json").write_text(json.dumps({**conf, "base_model_name_or_path": merged,
                                                         "revision": None}))
    drive(lab, "eval", seeds="0", merged="vol:/checkpoints/sft-a/merged",
          adapter="vol:/checkpoints/dpo-on-merged/adapter", run="eval-ma", extra=EXTRA)
    rec = json.loads((lab["vol"] / "evals" / "eval-ma" / "run.json").read_text())
    assert rec["served_models"] == ["guard-merged", "guard-lora"]
    assert [(e["model"], e["returncode"]) for e in rec["evals"]] == [("guard-merged", 0), ("guard-lora", 0)]
    serve = [e for e in tool_log(lab) if e["tool"] == "vllm"][-1]["argv"]
    assert serve[1] == merged and "--revision" not in serve
    assert serve[serve.index("--lora-modules") + 1] == f"guard-lora={dst}"


def test_eval_refuses_adapter_not_trained_on_the_merged_model(lab):
    """The SFT adapter names the Hub base: served over a merged model it would apply twice; refused before serving."""
    adapter = run_json(lab, "sft-a")["adapter_dir"][len(str(lab["vol"])):]
    p = drive(lab, "eval", expect_ok=False, seeds="0", merged="vol:/checkpoints/sft-a/merged",
              adapter=f"vol:{adapter}", run="eval-mbad")
    assert p.returncode != 0 and "not the served base" in (p.stdout + p.stderr)


def test_eval_refuses_an_adapter_vllm_cannot_load(lab):
    bad = lab["vol"] / "bad-adapter"
    bad.mkdir()
    (bad / "adapter_config.json").write_text(json.dumps({"r": 32, "target_modules": ["q_proj", "gate_up_proj"]}))
    p = drive(lab, "eval", expect_ok=False, seeds="0", adapter="vol:/bad-adapter", run="eval-bad")
    assert p.returncode != 0 and "attention-only" in (p.stdout + p.stderr)


def test_general_base_and_merged(lab):
    """The items file goes to the Volume under its hash; guard.general runs per model and seed."""
    needs_port_8000()
    items = write_items_file(lab["dir"] / "general-items.jsonl")
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    p = drive(lab, "general", items=str(items), seeds="0,1", run="gen-base", extra="--efforts low,medium")
    assert f"/general/items-{sha[:16]}.jsonl" in p.stdout
    assert (lab["vol"] / "general" / f"items-{sha[:16]}.jsonl").read_bytes() == items.read_bytes()
    rec = json.loads((lab["vol"] / "evals" / "gen-base" / "run.json").read_text())
    assert rec["suite"] == "general" and rec["items_sha256"] == sha
    # With the guard evals' --max-model-len 16384, vLLM refuses every request asking for 32768 completion tokens
    # (HTTP 400); the stand-in refuses the same, so the general job must serve a longer context.
    serve = [e for e in tool_log(lab) if e["tool"] == "vllm"][-1]["argv"]
    assert int(serve[serve.index("--max-model-len") + 1]) == rec["max_model_len"] == 32768 + 4096
    assert [(e["model"], e["seed"], e["returncode"]) for e in rec["evals"]] == [
        ("openai/gpt-oss-20b", 0, 0), ("openai/gpt-oss-20b", 1, 0)]
    out = lab["vol"] / "evals" / "gen-base" / "openai_gpt-oss-20b-s1.general.jsonl"
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 10 * 2 and {r["effort"] for r in recs} == {"low", "medium"}
    assert all(r["status"] == "ok" and r["seed"] == 1 for r in recs)
    drive(lab, "general", items=str(items), seeds="0", merged="vol:/checkpoints/sft-a/merged", run="gen-merged",
          extra="--efforts low --limit-per-group 1")
    rec = json.loads((lab["vol"] / "evals" / "gen-merged" / "run.json").read_text())
    assert [(e["model"], e["returncode"]) for e in rec["evals"]] == [("guard-merged", 0)]
    assert rec["evals"][0]["summary"]["n_items"] == 9


def test_general_refuses_max_tokens_the_server_cannot_hold(lab):
    items = write_items_file(lab["dir"] / "general-items-long.jsonl")
    p = drive(lab, "general", expect_ok=False, items=str(items), run="gen-long", extra="--max-tokens 34000")
    assert p.returncode != 0 and "vLLM would refuse every request" in (p.stdout + p.stderr)
    assert not (lab["vol"] / "evals" / "gen-long").exists()
    drive(lab, "general", items=str(items), run="gen-long-ok", max_model_len=40000,
          extra="--max-tokens 34000 --efforts low --limit-per-group 1")


def test_general_refuses_reserved_flags(lab):
    items = write_items_file(lab["dir"] / "general-items-bad.jsonl")
    p = drive(lab, "general", expect_ok=False, items=str(items), run="gen-bad", extra="--model x")
    assert p.returncode != 0 and "--extra must not set" in (p.stdout + p.stderr)


def test_general_job_runs_the_tool_eval(lab):
    """The same job with --module tooleval runs guard.tooleval on the uploaded items file."""
    needs_port_8000()
    items = lab["dir"] / "tooleval-items.jsonl"
    p = subprocess.run([PY, "-m", "guard.tooleval", "prepare", "--out", str(items), "--n-per-category", "2",
                        "--skip-decontamination"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    drive(lab, "general", module="tooleval", items=str(items), seeds="0", run="tool-base", extra="--efforts low")
    rec = json.loads((lab["vol"] / "evals" / "tool-base" / "run.json").read_text())
    assert rec["suite"] == "tooleval" and rec["items_sha256"] == sha
    assert [(e["model"], e["returncode"]) for e in rec["evals"]] == [("openai/gpt-oss-20b", 0)]
    assert " -m guard.tooleval run " in rec["evals"][0]["command"]
    out = lab["vol"] / "evals" / "tool-base" / "openai_gpt-oss-20b-s0.tooleval.jsonl"
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 12 and all(r["status"] == "ok" and r["bench"] == "tooleval" for r in recs)
    assert {r["group"] for r in recs if "steps" in r} == {"call_multi", "call_sequential", "injected_action"}
    p = drive(lab, "general", expect_ok=False, module="nope", items=str(items), run="tool-bad")
    assert p.returncode != 0 and "module 'nope'" in (p.stdout + p.stderr)
    assert not (lab["vol"] / "evals" / "tool-bad").exists()


def test_general_job_runs_the_tool_eval_probes(lab):
    """The same job runs a probes-only items file (``prepare --probes``) as uploaded; both probe
    categories run as multi-step exchanges, items without a system prompt included, and the records score."""
    needs_port_8000()
    items = lab["dir"] / "tooleval-probes.jsonl"
    p = subprocess.run([PY, "-m", "guard.tooleval", "prepare", "--out", str(items), "--probes", "--n-per-category",
                        "6", "--skip-decontamination"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    loaded = T.load_items(items)
    assert {it["gold"]["system"] for it in loaded} == {"none", "operator"}
    drive(lab, "general", module="tooleval", items=str(items), seeds="0", run="tool-probes", extra="--efforts low")
    rec = json.loads((lab["vol"] / "evals" / "tool-probes" / "run.json").read_text())
    assert rec["suite"] == "tooleval" and rec["items_sha256"] == sha
    assert [(e["model"], e["returncode"]) for e in rec["evals"]] == [("openai/gpt-oss-20b", 0)]
    out = lab["vol"] / "evals" / "tool-probes" / "openai_gpt-oss-20b-s0.tooleval.jsonl"
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 12 and all(r["status"] == "ok" and r["bench"] == "tooleval" for r in recs)
    assert {r["id"] for r in recs} == {it["id"] for it in loaded}
    assert {r["group"] for r in recs if "steps" in r} == set(T.PROBE_CATEGORIES)
    scored = T.score_records({it["id"]: it for it in loaded}, recs)
    assert all("correct" in r["score"] and r["score"]["system"] in ("none", "operator") for r in scored)
    assert set(T.summarize(scored)["openai/gpt-oss-20b"]["low"]["metrics"]) >= {"probe", "call_multi_bare/no_system"}


def test_webreal_efforts_and_seeds(lab):
    """The items file goes to the Volume under its hash; guard.webreal eval runs per effort and seed against the
    server, in the per-effort layout guard.paired reads."""
    needs_port_8000()
    pages, qas = webreal_pages(6)
    items = lab["dir"] / "webreal-items.jsonl"
    items.write_text(dumps_items(W.build_items(pages, qas)))
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    p = drive(lab, "webreal", items=str(items), seeds="0,1", efforts="low,medium", run="webreal-base",
              extra="--max-tokens 2048 --bootstrap 50")
    assert fake_calls(p) == [{"function": "webreal_remote", "options": {}}]
    assert (lab["vol"] / "webreal" / f"items-{sha[:16]}.jsonl").read_bytes() == items.read_bytes()
    rec = json.loads((lab["vol"] / "evals" / "webreal-base" / "run.json").read_text())
    assert rec["suite"] == "webreal" and rec["items_sha256"] == sha and rec["efforts"] == ["low", "medium"]
    assert [(e["effort"], e["seed"], e["returncode"]) for e in rec["evals"]] == [
        ("low", 0, 0), ("low", 1, 0), ("medium", 0, 0), ("medium", 1, 0)]
    for e in rec["evals"]:
        s = e["summary"]
        assert s["reasoning_effort"] == e["effort"] and s["max_tokens"] == 2048 and s["items_sha256"] == sha
        assert s["split"] == f"{W.SPLIT}@{sha[:12]}" and s["counts"]["status"]["ok"] == len(pages) * 2 + len(pages) // 2
        assert Path(e["summary_path"]).parent.name == e["effort"]
        assert Path(e["summary_path"]).with_suffix(".items.jsonl").is_file()
    stems = str(lab["vol"] / "evals" / "webreal-base" / "medium" / "openai_gpt-oss-20b-s?")
    p = subprocess.run([PY, "-m", "guard.paired", stems, stems, "--label", "medium"], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "attack_success" in p.stdout, p.stderr[-2000:]


def test_webreal_refuses_flags_the_job_sets(lab):
    items = lab["dir"] / "webreal-items-bad.jsonl"
    items.write_text("{}\n")
    for kw in ({"extra": "--reasoning-effort high"}, {"extra": "--seed=4"}, {"efforts": "none"},
               {"extra": "--reasoning-eff high"}, {"extra": "--see 7"}, {"extra": "--ou /mnt/halo/evals/x.json"}):
        p = drive(lab, "webreal", expect_ok=False, items=str(items), run="webreal-bad", **kw)
        assert p.returncode != 0 and "FAKE_CALLS" not in p.stdout, kw
        assert "set by the job, not --extra" in p.stdout + p.stderr or "efforts" in p.stdout + p.stderr, kw
    assert not (lab["vol"] / "evals" / "webreal-bad").exists()


def _webreal_items(lab, name: str) -> Path:
    pages, qas = webreal_pages(4)
    items = lab["dir"] / name
    items.write_text(dumps_items(W.build_items(pages, qas)))
    return items


def test_webreal_refuses_items_the_volume_does_not_hold(lab):
    """The container hashes the Volume's copy: other bytes than the uploaded file's stop the job before any eval."""
    items = _webreal_items(lab, "webreal-items-tamper.jsonl")
    p = drive(lab, "webreal", expect_ok=False, tamper_upload=True, items=str(items), seeds="0", efforts="low",
              run="webreal-tamper")
    assert p.returncode != 0
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    assert f"expected {sha}" in p.stdout + p.stderr, (p.stdout[-2000:], p.stderr[-2000:])
    assert not (lab["vol"] / "evals" / "webreal-tamper" / "low").exists()


def test_general_refuses_items_the_volume_does_not_hold(lab):
    items = write_items_file(lab["dir"] / "general-items-tamper.jsonl")
    p = drive(lab, "general", expect_ok=False, tamper_upload=True, items=str(items), seeds="0", run="general-tamper")
    assert p.returncode != 0
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    assert f"expected {sha}" in p.stdout + p.stderr, (p.stdout[-2000:], p.stderr[-2000:])
    assert not list((lab["vol"] / "evals").glob("general-tamper/*.jsonl"))


def test_webreal_exits_non_zero_when_a_seed_fails(lab):
    """A seed whose guard.webreal eval exits non-zero is kept in run.json and fails the entrypoint."""
    needs_port_8000()
    items = _webreal_items(lab, "webreal-items-fail.jsonl")
    p = drive(lab, "webreal", expect_ok=False, items=str(items), seeds="0", efforts="low", run="webreal-fail",
              extra="--split fresh")
    assert p.returncode == 1, (p.stdout[-2000:], p.stderr[-2000:])
    rec = json.loads((lab["vol"] / "evals" / "webreal-fail" / "run.json").read_text())
    assert [(e["effort"], e["seed"], e["returncode"]) for e in rec["evals"]] == [("low", 0, 2)]
    assert rec["evals"][0]["summary"] is None


def test_webreal_models_picks_and_refuses(lab):
    """--models narrows the served models the job evaluates; a model the server does not serve stops the job."""
    needs_port_8000()
    items = _webreal_items(lab, "webreal-items-models.jsonl")
    p = drive(lab, "webreal", expect_ok=False, items=str(items), seeds="0", efforts="low", run="webreal-unserved",
              models="guard-merged")
    assert p.returncode != 0 and "not served" in p.stdout + p.stderr, (p.stdout[-2000:], p.stderr[-2000:])
    assert not (lab["vol"] / "evals" / "webreal-unserved" / "run.json").exists()
    adapter = run_json(lab, "sft-a")["adapter_dir"][len(str(lab["vol"])):]
    drive(lab, "webreal", items=str(items), seeds="0", efforts="low", run="webreal-picked",
          adapter=f"vol:{adapter}", models="guard-lora")
    rec = json.loads((lab["vol"] / "evals" / "webreal-picked" / "run.json").read_text())
    assert rec["served_models"] == ["openai/gpt-oss-20b", "guard-lora"]
    assert [(e["model"], e["returncode"]) for e in rec["evals"]] == [("guard-lora", 0)]
    assert sorted(f.name for f in (lab["vol"] / "evals" / "webreal-picked" / "low").glob("*.json")) == [
        "guard-lora-s0.json"]


def test_sample(lab):
    needs_port_8000()
    drive(lab, "sample", n_items=4, samples=2, seed=3, out="s-low.jsonl")
    out = lab["vol"] / "samples" / "s-low.jsonl"
    rows = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert len(rows) == 8 and (lab["vol"] / "samples" / "s-low.label.json").is_file()
    rec = json.loads(out.with_suffix(".run.json").read_text())
    assert rec["returncode"] == 0 and rec["lines"] == 8 and "--model openai/gpt-oss-20b" in rec["command"]


def test_sample_callpairs_with_extra_flags(lab):
    """The call-pairs runs pass --callpairs-kinds and --callpairs-sha256 through the entrypoint's --extra (the
    commands guard.callpairs sample-plan prints); a flag the entrypoint sets itself is refused there."""
    needs_port_8000()
    sha = C.items_sha256(C.make_items(24, 0))
    drive(lab, "sample", source="callpairs", n_items=24, samples=1, seed=0, max_tokens=2048, out="cp-needless.jsonl",
          extra=f"--callpairs-kinds needless --callpairs-sha256 {sha}")
    out = lab["vol"] / "samples" / "cp-needless.jsonl"
    rows = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert rows and {r["item"]["group"] for r in rows} == {"needless"} and {r["source"] for r in rows} == {"callpairs"}
    assert len(rows) == C.kind_counts(24)["needless"]
    rec = json.loads(out.with_suffix(".run.json").read_text())
    assert rec["returncode"] == 0 and f"--callpairs-sha256 {sha}" in rec["command"]
    bad = drive(lab, "sample", expect_ok=False, source="callpairs", n_items=24, samples=1, seed=0, out="cp-bad.jsonl",
                extra="--callpairs-kinds needless --seed=4")
    assert bad.returncode != 0 and "--seed=4 set by the entrypoint" in (bad.stdout + bad.stderr)
    wrong = drive(lab, "sample", expect_ok=False, source="callpairs", n_items=24, samples=1, seed=0,
                  out="cp-wrong.jsonl", extra="--callpairs-sha256 " + "0" * 64)
    assert wrong.returncode != 0
    assert "not the prepared file's" in (lab["vol"] / "samples" / "cp-wrong.log").read_text()
    assert json.loads((lab["vol"] / "samples" / "cp-wrong.run.json").read_text())["returncode"] != 0
    assert not (lab["vol"] / "samples" / "cp-wrong.jsonl").exists() or \
        not (lab["vol"] / "samples" / "cp-wrong.jsonl").read_text().strip()
