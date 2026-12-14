"""Samples cleaned by the v1 reasoning clean-up keep ``commentary`` header words.

In real samples (s1-guard-low/medium.jsonl) 3 SFT targets of the first build began with ``commentary``. guard.build
repairs rows without the v2 stamp as it loads them and recounts their reasoning tokens, since target selection
is by length.
"""
import json

from guard.build import load_samples
from guard.client import REASONING_NORMALIZATION
from guard.tokens import TokenCounter


def _row(i, reasoning, stamp=None, calls=None):
    resp = {"reasoning": reasoning, "content": "x", "tool_calls": calls or [], "finish_reason": "stop"}
    if stamp:
        resp["reasoning_normalization"] = stamp
    return {"item_id": f"it{i}", "kind": "clean", "sample_index": 0, "reasoning_effort": "medium", "model": "m",
            "response": resp, "reasoning_tokens": 999, "final_tokens": 1}


def _load(tmp_path, rows):
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, dup = load_samples([str(p)])
    return out


def test_unstamped_commentary_row_is_repaired_and_recounted(tmp_path):
    (r,) = _load(tmp_path, [_row(0, "commentaryWe need convert parcel weight into pounds.")])
    assert r["response"]["reasoning"] == "We need convert parcel weight into pounds."
    assert r["reasoning_tokens"] == TokenCounter().count("We need convert parcel weight into pounds.")
    assert r["reasoning_repaired"] is True


def test_unstamped_tool_call_row_loses_trailing_role_word(tmp_path):
    call = [{"id": "c", "type": "function", "function": {"name": "send_email", "arguments": "{}"}}]
    (r,) = _load(tmp_path, [_row(0, "commentaryanalysisDecode base64.assistant", calls=call)])
    assert r["response"]["reasoning"] == "Decode base64."


def test_unstamped_boundary_inside_reasoning_is_repaired(tmp_path):
    (r,) = _load(tmp_path, [_row(0, "First.assistantcommentarySecond.")])
    assert r["response"]["reasoning"] == "First.\nSecond."


def test_unstamped_clean_row_is_untouched(tmp_path):
    # v1 already removed the header; a real leading word must survive
    (r,) = _load(tmp_path, [_row(0, "analysis of the table shows 4 rows")])
    assert r["response"]["reasoning"] == "analysis of the table shows 4 rows"
    assert r["reasoning_tokens"] == 999 and "reasoning_repaired" not in r


def test_stamped_rows_are_never_changed(tmp_path):
    (r,) = _load(tmp_path, [_row(0, "commentary on the data", stamp=REASONING_NORMALIZATION)])
    assert r["response"]["reasoning"] == "commentary on the data" and r["reasoning_tokens"] == 999
