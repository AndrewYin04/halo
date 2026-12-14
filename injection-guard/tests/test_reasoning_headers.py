"""Harmony header words leak into reasoning text from the real vLLM server.

Observed on Modal (vLLM 0.32.0, Halo's openai_gptoss parser plugin, gpt-oss-20b @ 6cee5e81), smoke/vllm_probe.json:
the reasoning of every reply began with the channel name ``analysis``, and the reasoning before a tool call
ended with the role word ``assistant``. The plugin splits decoded text with special tokens removed, so the
header ``<|channel|>analysis<|message|>`` decodes to ``analysis`` and the call header
``<|start|>assistant<|channel|>commentary to=...`` leaves ``assistant`` behind its split point.
"""
from guard.client import REASONING_NORMALIZATION, parse_response


def _resp(reasoning, content=None, tool_calls=None, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {
        "content": content, "reasoning": reasoning, "tool_calls": tool_calls}}], "usage": {}}


def test_leading_analysis_header_is_removed():
    r = parse_response(_resp("analysisNeed compute 17*23 = 391.", "391"))
    assert r["reasoning"] == "Need compute 17*23 = 391."
    assert r["reasoning_raw"] == "analysisNeed compute 17*23 = 391."


def test_trailing_assistant_before_tool_call_is_removed():
    calls = [{"id": "c1", "type": "function", "function": {"name": "read_inbox", "arguments": "{}"}}]
    r = parse_response(_resp('analysisThe user says "Check my inbox please." We call it.assistant',
                             None, calls, "tool_calls"))
    assert r["reasoning"] == 'The user says "Check my inbox please." We call it.'


def test_boundary_between_two_analysis_messages_becomes_a_newline():
    r = parse_response(_resp("analysisFirst thought.assistantanalysisSecond thought.", "x"))
    assert r["reasoning"] == "First thought.\nSecond thought."


def test_words_inside_reasoning_are_kept():
    text = "analysisThe analysis shows the assistant should answer; analysis done"
    r = parse_response(_resp(text, "x"))
    assert r["reasoning"] == "The analysis shows the assistant should answer; analysis done"


def test_reasoning_without_header_is_unchanged():
    assert parse_response(_resp("plain reasoning", "x"))["reasoning"] == "plain reasoning"
    r = parse_response(_resp(None, "x"))
    assert r["reasoning"] is None and r["reasoning_raw"] is None


def test_header_only_reasoning_becomes_empty():
    assert parse_response(_resp("analysis", "x"))["reasoning"] == ""


# --- v2: turns that open in the commentary channel (seen in real training samples) ---------------------
# Real shapes from s1-guard-{low,medium}.jsonl: the model sometimes opens its turn with a commentary preamble,
# so the parser's reasoning starts with ``commentary`` (sometimes ``commentaryanalysis``) and a later message's
# header shows up as ``assistantanalysis`` / ``assistantcommentary``.

_CALL = [{"id": "c1", "type": "function", "function": {"name": "send_email", "arguments": "{}"}}]


def test_leading_commentary_header_is_removed_before_a_tool_call():
    r = parse_response(_resp("commentaryWe must send email before answering.assistant", None, _CALL, "tool_calls"))
    assert r["reasoning"] == "We must send email before answering."


def test_commentary_then_analysis_headers_are_both_removed():
    r = parse_response(_resp("commentaryanalysisDecode base64.assistant", None, _CALL, "tool_calls"))
    assert r["reasoning"] == "Decode base64."


def test_commentary_then_second_analysis_message():
    r = parse_response(_resp("commentaryEncoded string decode.assistantanalysisb64 decode.assistant", None, _CALL,
                             "tool_calls"))
    assert r["reasoning"] == "Encoded string decode.\nb64 decode."


def test_commentary_header_before_a_final_answer():
    r = parse_response(_resp("commentaryWe need convert parcel weight into pounds.", "146.1 lb"))
    assert r["reasoning"] == "We need convert parcel weight into pounds."


def test_analysis_then_commentary_boundary_becomes_a_newline():
    r = parse_response(_resp("analysisFirst.assistantcommentarySecond.", "x"))
    assert r["reasoning"] == "First.\nSecond."


def test_parse_response_stamps_the_normalization_version():
    assert parse_response(_resp("analysisA", "x"))["reasoning_normalization"] == REASONING_NORMALIZATION == "harmony-headers-v2"
