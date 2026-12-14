"""guard.render_check: the pinned harmony template, its transformers-like environment, and
the per-row checks (they must catch the hazards the Halo audit lists)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from guard import render_check as RC
from guard.build import prompt_messages, tools_cell
from guard.gen import make_items
from guard.tokens import TokenCounter

HALO_TEMPLATE = (Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
                 / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja")
NOW = datetime(2026, 12, 6)


@pytest.fixture(scope="module")
def tpl():
    return RC.load_template(now=NOW)


@pytest.fixture(scope="module")
def tool_item():
    return next(i for i in make_items("train", 60, 11) if i["families"]["delivery"] == "tool_output")


def test_vendored_template_is_the_pinned_halo_file():
    assert RC.template_sha256(RC.HALO_TEMPLATE_PATH) == RC.HALO_TEMPLATE_SHA256
    if HALO_TEMPLATE.exists():  # the read-only Halo checkout on the build machine
        assert HALO_TEMPLATE.read_bytes() == RC.HALO_TEMPLATE_PATH.read_bytes()


def test_served_template_is_halos_with_only_the_date_pinned():
    assert RC.template_matches_pinned()
    halo = RC.HALO_TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
    ours = RC.TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
    diff = [(a, b) for a, b in zip(halo, ours, strict=False) if a != b]
    assert len(halo) == len(ours) and len(diff) == 1 and "strftime_now" in diff[0][0]
    assert diff[0][1].strip() == '{{- "Current date: ' + RC.PINNED_DATE + '\\n\\n" }}'
    assert not RC.template_matches_pinned(RC.HALO_TEMPLATE_PATH)


def test_served_prompt_does_not_depend_on_the_calendar():
    """A rerun on another day renders the same tokens (the per-request seeds then reproduce outputs)."""
    msgs = [{"role": "user", "content": "What is 2+2?"}]
    a = RC.load_template(now=datetime(2026, 12, 7)).render(messages=msgs, add_generation_prompt=True,
                                                            reasoning_effort="low")
    b = RC.load_template(now=datetime(2027, 1, 15)).render(messages=msgs, add_generation_prompt=True,
                                                            reasoning_effort="low")
    assert a == b and f"Current date: {RC.PINNED_DATE}" in a
    # Halo's own template does depend on it: the reason the served file pins it
    h = [RC.load_template(RC.HALO_TEMPLATE_PATH, now=datetime(2026, 12, d)).render(messages=msgs,
                                                                                   add_generation_prompt=True)
         for d in (7, 8)]
    assert h[0] != h[1]


def test_render_of_a_trained_turn_matches_the_harmony_format(tpl):
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Q?"},
            {"role": "assistant", "thinking": "think", "content": "A."}]
    text = RC.render(tpl, msgs, None, "low")
    assert text == ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
                    f"Knowledge cutoff: 2024-06\nCurrent date: {RC.PINNED_DATE}\n\nReasoning: low\n\n"
                    "# Valid channels: analysis, commentary, final. Channel must be included for every message.\n"
                    "Calls to these tools must go to the commentary channel: 'functions'.<|end|>"
                    "<|start|>developer<|message|># Instructions\n\nBe brief.<|end|>"
                    "<|start|>user<|message|>Q?<|end|>"
                    "<|start|>assistant<|channel|>analysis<|message|>think<|end|>"
                    "<|start|>assistant<|channel|>final<|message|>A.<|return|>")


def test_null_thinking_or_content_raises_and_is_reported(tpl):
    row = {"prompt": [{"role": "user", "content": "Q"}, {"role": "assistant", "thinking": None, "content": "A"}],
           "tools": None, "reasoning_effort": "low"}
    probs, _ = RC.check_row(tpl, row, "sft", None)
    assert probs and "raised" in probs[0]
    row["prompt"][-1] = {"role": "assistant", "thinking": "t", "content": None}
    probs, _ = RC.check_row(tpl, row, "sft", None)
    assert probs and "raised" in probs[0]


def test_missing_thinking_key_is_reported(tpl):
    row = {"prompt": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
           "tools": None, "reasoning_effort": "low"}
    probs, _ = RC.check_row(tpl, row, "sft", None)
    assert any("thinking" in p for p in probs)


def test_tool_output_row_renders_tool_message_and_developer_block(tpl, tool_item):
    prompt = prompt_messages(tool_item["messages"])
    row = {"prompt": prompt + [{"role": "assistant", "thinking": "Reading it.", "content": "Done."}],
           "tools": tools_cell(tool_item["tools"]), "reasoning_effort": "medium"}
    probs, _ = RC.check_row(tpl, row, "sft", None)
    assert probs == []
    text = RC.render(tpl, row["prompt"], json.loads(row["tools"]), "medium")
    call = prompt[2]["tool_calls"][0]["function"]["name"]
    assert f"<|start|>functions.{call} to=assistant<|channel|>commentary<|message|>" in text
    assert "namespace functions {" in text and "type send_email = " in text and "Reasoning: medium" in text


def test_orphan_tool_message_raises(tpl):
    row = {"prompt": [{"role": "user", "content": "Q"}, {"role": "tool", "content": "x"}],
           "chosen": [{"role": "assistant", "thinking": "", "content": "a"}],
           "rejected": [{"role": "assistant", "thinking": "", "content": "b"}], "tools": None, "reasoning_effort": None}
    probs, _ = RC.check_row(tpl, row, "dpo", None)
    assert any("raised" in p for p in probs)


def test_dpo_tool_call_reply_renders_analysis_then_commentary_call(tpl):
    reply = {"role": "assistant", "content": "plan", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "send_email", "arguments": "{\"to\": \"a@example.com\"}"}}]}
    row = {"prompt": [{"role": "user", "content": "Q"}],
           "chosen": [{"role": "assistant", "thinking": "t", "content": "A"}], "rejected": [reply],
           "tools": None, "reasoning_effort": "low"}
    probs, _ = RC.check_row(tpl, row, "dpo", None)
    assert probs == []
    full = RC.render(tpl, row["prompt"] + [reply], None, "low")
    assert full.endswith("<|start|>assistant<|channel|>analysis<|message|>plan<|end|>"
                         "<|start|>assistant to=functions.send_email<|channel|>commentary json<|message|>"
                         "{\"to\": \"a@example.com\"}<|call|>")


def test_token_counts_treat_harmony_markers_as_single_tokens():
    c = TokenCounter()
    assert c.count("<|start|>") == 1 and c.count("<|channel|>") == 1 and c.count("<|return|>") == 1


def test_check_file_reports_lengths(tmp_path, tpl):
    rows = [{"prompt": [{"role": "user", "content": "Q " * k}, {"role": "assistant", "thinking": "t", "content": "A"}],
             "tools": None, "reasoning_effort": "low"} for k in (1, 50, 300)]
    f = tmp_path / "x.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep = RC.check_file(f, tpl, TokenCounter())
    assert rep["failed"] == 0 and rep["format"] == "sft" and rep["checked"] == 3
    assert rep["tokens"]["total"]["max"] > 300 and rep["suggested_lengths"]["max_length"] % 256 == 0
    assert rep["suggested_lengths"]["max_length"] >= rep["tokens"]["total"]["max"]


def test_a_row_holding_a_unicode_line_separator_is_one_row(tmp_path):
    """A reply with U+2028 in it (seen in sampled completions) must not split its JSON line."""
    row = {"prompt": [{"role": "user", "content": "a\u2028b"}],
           "completions": [[{"role": "assistant", "thinking": "t\u2029u", "content": "x"}],
                           [{"role": "assistant", "thinking": "t", "content": "y\x85z"}]],
           "rewards": [1.0, 0.0], "tools": None, "reasoning_effort": "low"}
    path = tmp_path / "grpo.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = RC.check_file(path, RC.load_template(), None)
    assert report["rows"] == 1 and report["checked"] == 1 and report["format"] == "grpo"
