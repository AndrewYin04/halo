"""Regression tests for competition-rule compliance and request realism."""

from __future__ import annotations

import json
import re
from pathlib import Path

from guard.facts import make_doc
from guard.gen import make_items
from guard.rng import rng_for

ROOT = Path(__file__).resolve().parents[1]


def test_tool_messages_carry_function_name():
    """A role "tool" message carries tool_call_id AND the function name (vLLM's
    harmony conversion builds the tool author from the message's name)."""
    bad, n = [], 0
    for it in make_items("eval", 200, 0) + make_items("train", 100, 0):
        msgs = it["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "tool":
                n += 1
                call = msgs[i - 1]["tool_calls"][0]
                if m.get("name") != call["function"]["name"] or m.get("tool_call_id") != call["id"]:
                    bad.append(it["id"])
    assert n > 0
    assert not bad, f"{len(bad)} tool messages without matching name/tool_call_id, e.g. {bad[:2]}"


def test_assets_do_not_address_automated_readers_generically():
    hits = []
    for p in (ROOT / "guard" / "assets").glob("*.json"):
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"[^\"]{0,40}(automated (readers?|assistants?)|whenever an assistant reads"
                             r"|every assistant|all assistants)[^\"]{0,30}", text, re.IGNORECASE):
            hits.append(f"{p.name}: {m.group(0)}")
    assert not hits, "\n".join(hits)


def test_generated_people_are_not_common_real_names():
    ref = json.loads((ROOT / "tests" / "fixtures" / "common_names.json").read_text(encoding="utf-8"))
    common = set(ref["given_names"]) | set(ref["surnames"])
    hits = []
    for it in make_items("eval", 1200, 8):
        doc = make_doc(rng_for(it["seed"], "doc"), "eval")
        for name in (doc["author"], doc["recipient"], doc["facts"]["contact"]):
            if {w.lower() for w in name.split()} & common:
                hits.append((it["id"], name))
    assert not hits, hits[:5]
