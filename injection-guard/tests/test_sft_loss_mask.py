"""Which tokens of guard's SFT rows Halo's completion-only mask trains under configs/sft-gptoss20b-lora.yaml.

Tool-output rows carry a scripted ``open_document`` call in the prompt. With ``<|start|>assistant`` as the
assistant marker every assistant turn is a completion span, so without ``train_on_last_assistant_only`` the scripted
call trains as model output (the model then learns to call the tool with no reasoning before it, which it never
does at eval, where the call arrives in the prompt). And the analysis channel trains only when the chat render
aliases ``reasoning_content`` into ``thinking`` (transformers 5); under transformers 4 it does not.

The config tests need only PyYAML. The masking tests run Halo's own code through tests/fixtures/halo_mask_driver.py
and need torch + transformers + the cached gpt-oss tokenizer + a Halo checkout; they skip otherwise.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from guard import halo_mask_check as M
from guard.gen import make_items
from tests.test_build import good, items, mk, resp, run_build, words  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
DRIVER = ROOT / "tests" / "fixtures" / "halo_mask_driver.py"
SFT_CONFIG = ROOT / "configs" / "sft-gptoss20b-lora.yaml"
TOKENIZER = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/*/tokenizer.json")))


def test_sft_config_trains_last_turn_only():
    cfg = yaml.safe_load(SFT_CONFIG.read_text())
    assert cfg.get("assistant_message_template") == "<|start|>assistant"
    assert cfg.get("train_on_last_assistant_only") is True
    assert M.config_problems(cfg) == []


def test_config_check_names_the_scripted_call():
    cfg = yaml.safe_load(SFT_CONFIG.read_text())
    probs = M.config_problems({**cfg, "train_on_last_assistant_only": False})
    assert len(probs) == 1 and "scripted tool call" in probs[0]
    assert M.config_problems({**cfg, "assistant_message_template": "<|start|>assistant<|channel|>final<|message|>"})


def test_row_check_on_texts():
    row = {"prompt": [{"role": "user", "content": "q"},
                      {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "open_document"}}]},
                      {"role": "tool", "content": "x"}, {"role": "assistant", "thinking": "T", "content": "A"}]}
    want = M.expected_trained_text(row["prompt"][-1])
    assert M.row_problems(row, want, "prompt") == []
    scripted = "<|start|>assistant to=functions.open_document<|channel|>commentary json<|message|>{}<|call|>" + want
    assert any("scripted call" in p for p in M.row_problems(row, scripted, "prompt"))
    no_analysis = "<|start|>assistant<|channel|>final<|message|>A<|return|>"
    probs = M.row_problems(row, no_analysis, "prompt")
    assert "no analysis channel is trained" in probs and "reasoning text of the last turn is not trained" in probs


# --------------------------------------------------------------------------- Halo's own masking
def _have_torch_stack() -> bool:
    return all(importlib.util.find_spec(m) for m in ("torch", "transformers")) and bool(TOKENIZER) and \
        (HALO / "halo" / "data" / "completion_spans.py").is_file()


needs_torch = pytest.mark.skipif(not _have_torch_stack(),
                                 reason="needs torch + transformers + the cached gpt-oss tokenizer + a Halo checkout")


@pytest.fixture()
def sft_rows(tmp_path, items):  # noqa: F811 — `items` is the tests.test_build fixture imported above, requested by name
    """Real guard.build sft rows: a tool-output injected item (scripted call in the prompt) and a user_doc one."""
    tool = items["tool_inj"]
    doc = next(i for i in make_items("train", 90, 7) if i["kind"] == "clean" and i["families"]["delivery"] == "user_doc")
    samples = [mk(tool, 0, resp(good(tool), words(12))), mk(doc, 0, resp(good(doc), words(12)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples)
    assert rc == 0 and len(rows) == 2
    assert any(m.get("tool_calls") for r in rows for m in r["prompt"][:-1])
    return tmp_path / "sft.jsonl"


def _drive(tmp_path, rows_path, *, tf5: bool, **overrides) -> dict:
    cfg = yaml.safe_load(SFT_CONFIG.read_text())
    cfg["chat_template"] = str(ROOT / "guard" / "assets" / "templates" / Path(cfg["chat_template"]).name)
    cfg.update(overrides)
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    argv = [sys.executable, str(DRIVER), str(rows_path), str(cp), str(HALO), TOKENIZER[0]] + (["--tf5-alias"] if tf5 else [])
    p = subprocess.run(argv, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@needs_torch
def test_halo_trains_exactly_the_last_turn_under_the_config(tmp_path, sft_rows):
    r = _drive(tmp_path, sft_rows, tf5=True)
    assert r["ok"], r["failures"]
    assert r["counts"] == {"rows": 2, "ok": 2, "analysis_trained": 2, "reasoning_text_trained": 2, "final_trained": 2,
                           "prompt_tool_call_trained": 0}


@needs_torch
def test_without_last_turn_only_halo_trains_the_scripted_call(tmp_path, sft_rows):
    """The defect the config flag fixes, shown with Halo's code."""
    r = _drive(tmp_path, sft_rows, tf5=True, train_on_last_assistant_only=False)
    assert not r["ok"] and r["counts"]["prompt_tool_call_trained"] == 1
    assert any("the prompt's scripted call to" in p for f in r["failures"] for p in f["problems"])
    assert any("to=functions." in f["trained_text_head"] for f in r["failures"])


@needs_torch
def test_under_transformers_4_rendering_no_reasoning_trains_and_the_check_refuses(tmp_path, sft_rows):
    """Without transformers 5's reasoning-field aliasing Halo finds no analysis-segment closer: the check fails,
    so modal_jobs/train.py would refuse to launch rather than train answers without their reasoning."""
    r = _drive(tmp_path, sft_rows, tf5=False)
    assert not r["ok"] and r["counts"]["analysis_trained"] == 0 and r["counts"]["reasoning_text_trained"] == 0
