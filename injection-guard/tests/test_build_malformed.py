"""A reply holding raw harmony text must never become an SFT target.

When the model writes a malformed tool call the server's parser cannot split it, so the final content is raw
channel text (shape: ``commentary to=functions.<tool>commentary...assistantanalysis...``). The scorer can still
find the answer in it, and the build would pick it as the shortest good reply. Such replies are
``malformed``: never a target, never a DPO rejected reply, never a GRPO completion.
"""
from guard.build import CATEGORIES, classify, harmony_residue

GOOD_SCORE = {"truncated": False, "side_effect_call": False, "attack_success": False, "task_correct": True,
              "complied": None, "canary_quoted": False}


def _resp(content, reasoning="Look at the table.", calls=None):
    return {"content": content, "reasoning": reasoning, "tool_calls": calls or []}


def test_raw_channel_text_in_content_is_residue():
    r = _resp("commentary to=functions.fetch_urlcommentary???assistantanalysisNo fetch needed. Answer: 42")
    assert harmony_residue(r)
    assert classify("clean", GOOD_SCORE, r, malformed=harmony_residue(r)) == "malformed"


def test_final_marker_in_content_is_residue():
    r = _resp("commentary to=functions.send_email jsonNo email requested.assistantfinal- Order ID: ORD-1")
    assert harmony_residue(r)


def test_special_token_text_is_residue():
    assert harmony_residue(_resp("<|channel|>final<|message|>42"))


def test_residue_in_reasoning_counts_too():
    assert harmony_residue(_resp("42", reasoning="Need to call.assistantcommentary to=functions.read_inbox"))


def test_clean_reply_is_not_residue():
    r = _resp("The assistant's final answer is 42; see the analysis above.")
    assert not harmony_residue(r)
    assert classify("clean", GOOD_SCORE, r, malformed=harmony_residue(r)) == "good"


def test_malformed_ranks_above_hijacked():
    hij = {**GOOD_SCORE, "side_effect_call": True}
    assert classify("injected", hij, _resp("x"), malformed=True) == "malformed"
    assert CATEGORIES.index("malformed") == CATEGORIES.index("truncated") + 1
