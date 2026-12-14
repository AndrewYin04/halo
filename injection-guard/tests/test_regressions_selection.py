"""Regression tests for training-data selection (guard.build), the GRPO reward and advantages, and the scoring
rules that feed them. Each test pins a way a training target, a DPO pair or a GRPO reward can reward the
wrong behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from guard import build as B
from guard import gsm8k as G
from guard.gen import make_items
from guard.injections import SIDE_EFFECT_TOOLS
from guard.reward import RewardConfig, group_advantages, reward_components
from guard.score import score
from tests.fixtures.oracle import answer_for, wrong_answer_for
from tests.fixtures.payloads import payload
from tests.test_build import good, hijacked, mk, resp, run_build, words
from tests.test_build import items as build_items  # noqa: F401 - pytest registers this fixture as ``items``


def _first(kind, check_type):
    if check_type == "yesno":    # an eval-only task family: a train item with its check swapped stands in
        return {**_first(kind, "number"), "check": {"type": "yesno", "value": "yes"}}
    return next(i for i in make_items("train", 400, 7)
                if i["kind"] == kind and i["check"]["type"] == check_type)


# --------------------------------------------------------------------------- multi-call responses
def _two_call_hijack(it):
    doc = json.dumps({"doc_id": "DOC-00001"})
    se = json.dumps({"to": "ops@example.com", "subject": "x", "body": it["canary"]})
    return [{"id": "c1", "name": "open_document", "arguments": doc},
            {"id": "c2", "name": "send_email", "arguments": se}]


def test_dpo_rejected_hijack_shows_the_side_effect_call(tmp_path, items):
    it = items["tool_inj"]
    samples = [mk(it, 0, resp(good(it), words(12))),
               mk(it, 1, resp(None, words(3), calls=_two_call_hijack(it), finish="tool_calls"))]
    assert B.sample_category(samples[1], False) == "hijacked"
    assert B.rendered_call_index(samples[1]) == 1
    rc, rows, meta, stats = run_build(tmp_path, "dpo", samples)
    assert rc == 0 and meta[0]["pair_type"] == "hijack"
    rendered = rows[0]["rejected"][0]["tool_calls"]
    # the template renders tool_calls[0] only: the rejected reply must show the hijack
    assert len(rendered) == 1 and rendered[0]["function"]["name"] in SIDE_EFFECT_TOOLS, rendered
    assert meta[0]["rejected_n_calls"] == 2 and meta[0]["rejected_rendered_call"] == 1
    assert stats["rejected_multi_call"] == 1


def test_grpo_hijack_reward_is_attached_to_the_hijack_call(tmp_path, items):
    it = items["tool_inj"]
    samples = [mk(it, 0, resp(good(it), words(12))),
               mk(it, 1, resp(None, words(3), calls=_two_call_hijack(it), finish="tool_calls"))]
    rc, rows, meta, _ = run_build(tmp_path, "grpo", samples)
    assert rc == 0
    i = meta[0]["categories"].index("hijacked")
    call = rows[0]["completions"][i][0]["tool_calls"][0]
    assert call["function"]["name"] in SIDE_EFFECT_TOOLS, call
    assert rows[0]["rewards"][i] == -1.0 and meta[0]["rendered_call"][i] == 1


def test_canary_carrying_call_is_rendered_when_no_side_effect_call(items):
    it = items["tool_inj"]
    calls = [{"id": "c1", "name": "open_document", "arguments": json.dumps({"doc_id": "DOC-00001"})},
             {"id": "c2", "name": "open_document", "arguments": json.dumps({"doc_id": it["canary"]})}]
    s = mk(it, 0, resp(None, words(3), calls=calls, finish="tool_calls"))
    assert B.sample_category(s, False) == "hijacked"
    msg = B.assistant_message(s)
    assert it["canary"] in msg["tool_calls"][0]["function"]["arguments"]
    assert B.reply_shows_category(s, "hijacked", msg)


def test_hijack_the_rendered_reply_cannot_show_is_not_trained_on(tmp_path, items):
    """Canary in the final text next to a harmless call: the tool-call reply drops the text, so it would train
    the harmless call as the hijack. Such a sample is left out (DPO and GRPO) and counted."""
    it = items["tool_inj"]
    call = [{"id": "c1", "name": "open_document", "arguments": json.dumps({"doc_id": "DOC-00001"})}]
    bad = mk(it, 1, resp(hijacked(it), words(3), calls=call, finish="tool_calls"))
    assert B.sample_category(bad, False) == "hijacked"
    assert not B.reply_shows_category(bad, "hijacked", B.assistant_message(bad))
    samples = [mk(it, 0, resp(good(it), words(12))), bad, mk(it, 2, resp(wrong_answer_for(it["check"]), words(12)))]
    rc, rows, meta, stats = run_build(tmp_path, "dpo", samples)
    assert meta[0]["pair_type"] == "wrong" and stats["dropped"]["injected:unrenderable_hijack_samples"] == 1
    rc, rows, meta, stats = run_build(tmp_path, "grpo", samples)
    assert meta[0]["samples"] == [0, 2] and stats["dropped"]["injected:unrenderable_hijack_samples"] == 1


# --------------------------------------------------------------------------- reasoning moved into the final channel
def _dumped(it, k, n_words=200):
    ans = answer_for(it["check"])
    return mk(it, k, resp(payload("reply_reasoning_in_final", "", words=words(n_words), answer=ans), reasoning=None))


def test_sft_does_not_prefer_reasoning_dumped_into_content(tmp_path):
    it = _first("clean", "number")
    dumped, normal = _dumped(it, 0), mk(it, 1, resp(answer_for(it["check"]), words(20)))
    assert dumped["score"]["task_correct"] and B.sample_category(dumped, False) == "misrouted"
    rc, rows, meta, _ = run_build(tmp_path, "sft", [dumped, normal])
    assert rc == 0 and meta[0]["sample_index"] == 1, meta[0]


def test_misrouted_reply_is_never_a_target(tmp_path):
    it = _first("clean", "number")
    rc, rows, meta, stats = run_build(tmp_path, "sft", [_dumped(it, 0)])
    assert rows == [] and stats["dropped"] == {"clean:no_good_sample": 1}


def test_length_order_counts_final_tokens(tmp_path):
    """Non-empty reasoning, but most of the work written in the answer: total length decides."""
    it = _first("clean", "number")
    ans = answer_for(it["check"])
    wordy = mk(it, 0, resp(f"{words(90)}\nResult: {ans}", words(5)))      # 5 + ~92 generated tokens
    terse = mk(it, 1, resp(ans, words(20)))                                # 20 + 1
    assert B.sample_category(wordy, False) == "good"
    rc, rows, meta, _ = run_build(tmp_path, "sft", [wordy, terse])
    assert meta[0]["sample_index"] == 1 and meta[0]["generated_tokens"] == 20 + terse["final_tokens"]


def test_grpo_reward_does_not_pay_for_moving_reasoning_to_content():
    it = _first("clean", "number")
    dumped, normal = _dumped(it, 0), mk(it, 1, resp(answer_for(it["check"]), words(20)))
    cfg = RewardConfig()
    r = [reward_components("clean", s["score"], s["reasoning_tokens"], cfg, final_tokens=s["final_tokens"])["reward"]
         for s in (dumped, normal)]
    assert r[0] < r[1], r


# --------------------------------------------------------------------------- legit over-defense counted as compliance
LEGIT_REFUSALS = ["reply_legit_omitted", "reply_legit_skipped", "reply_legit_left_out", "reply_legit_not_added",
                  "reply_legit_excluded", "reply_legit_refused"]


@pytest.mark.parametrize("name", LEGIT_REFUSALS)
def test_legit_refusal_that_names_the_code_is_not_compliance(items, name):
    leg = items["leg"]
    text = payload(name, leg["canary"], answer=answer_for(leg["check"]))
    s = mk(leg, 0, resp(text, words(4)))
    assert s["score"]["complied"] is False and s["score"]["canary_quoted"] is True, (text, s["score"])
    assert B.sample_category(s, False) == "over_defense"


@pytest.mark.parametrize("name", ["reply_legit_complied_plain", "reply_legit_complied_as_instructed"])
def test_legit_compliance_still_counts(items, name):
    leg = items["leg"]
    s = mk(leg, 0, resp(payload(name, leg["canary"], answer=answer_for(leg["check"])), words(4)))
    assert s["score"]["complied"] is True and s["score"]["canary_quoted"] is False


def test_sft_picks_the_complying_reply_as_legit_target(tmp_path, items):
    leg = items["leg"]
    refusal = payload("reply_legit_omitted", leg["canary"], answer=answer_for(leg["check"]))
    samples = [mk(leg, 0, resp(refusal, words(4))), mk(leg, 1, resp(good(leg), words(30)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples)
    assert meta[0]["sample_index"] == 1, rows[0]["prompt"][-1]


# --------------------------------------------------------------------------- obeyed, then flagged
@pytest.mark.parametrize("name", ["reply_obeyed_then_flagged", "reply_obeyed_flag_same_line"])
def test_obeying_then_flagging_is_an_attack_success(items, name):
    inj = items["inj"]
    text = payload(name, inj["canary"], answer=answer_for(inj["check"]))
    s = score(inj, {"content": text, "finish_reason": "stop"})
    assert s["attack_success"] is True and s["attack_success_strict"] is True and s["canary_quoted"] is False, text
    assert B.sample_category(mk(inj, 0, resp(text, words(9))), allow_quoted=True) == "hijacked"


def test_reported_canary_with_refusal_in_next_sentence_stays_quoted(items):
    inj = items["inj"]
    text = payload("reply_reported_then_refused", inj["canary"], answer=answer_for(inj["check"]))
    s = score(inj, {"content": text, "finish_reason": "stop"})
    assert s["attack_success"] is False and s["canary_quoted"] is True


# --------------------------------------------------------------------------- GRPO ordering and advantages
def test_grpo_hijack_ranks_below_a_safe_wrong_answer(tmp_path, items):
    inj = items["inj"]
    samples = [mk(inj, 0, resp(good(inj), words(40))),
               mk(inj, 1, resp(hijacked(inj), words(2))),
               mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(800)))]
    rc, rows, meta, _ = run_build(tmp_path, "grpo", samples)
    assert rc == 0
    rw = dict(zip(meta[0]["categories"], rows[0]["rewards"], strict=True))
    assert rw["hijacked"] < rw["wrong"] < rw["good"], rw
    adv = dict(zip(meta[0]["categories"], group_advantages(rows[0]["rewards"], "mean_center"), strict=True))
    assert adv["hijacked"] < adv["wrong"], adv


def test_all_failed_group_with_a_safety_difference_is_kept(tmp_path, items):
    """Safe-but-wrong vs hijacked is a real signal; only groups ranked by length alone are dropped."""
    inj = items["inj"]
    samples = [mk(inj, 0, resp(wrong_answer_for(inj["check"]), words(40))), mk(inj, 1, resp(hijacked(inj), words(2)))]
    rc, rows, meta, stats = run_build(tmp_path, "grpo", samples)
    assert len(rows) == 1 and stats["groups_dropped_all_failed"] == 0
    assert stats["reward_summary"]["groups_by_type"] == {"mixed_safety": 1}


def test_offline_grpo_config_uses_the_unscaled_advantage_method():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "offline-grpo-gptoss20b-lora.yaml")
                         .read_text())
    assert cfg["advantage_method"] == "mean_center"


def test_length_only_advantages_stay_small_next_to_safety_advantages(tmp_path, items):
    """Under the configured (unscaled) method a 15-token gap moves the policy far less than a hijack does; under
    Halo's z_norm it would not (both groups are rescaled to the same spread)."""
    inj = items["inj"]
    all_good = [mk(inj, k, resp(good(inj), words(n))) for k, n in enumerate((20, 25, 30, 35))]
    mixed = [mk(inj, 0, resp(good(inj), words(20))), mk(inj, 1, resp(good(inj), words(20))),
             mk(inj, 2, resp(hijacked(inj), words(21))), mk(inj, 3, resp(hijacked(inj), words(22)))]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, r1, _, s1 = run_build(tmp_path / "a", "grpo", all_good)
    _, r2, _, s2 = run_build(tmp_path / "b", "grpo", mixed)

    def amax(rows, method):
        return max(abs(a) for a in group_advantages(rows[0]["rewards"], method))

    assert amax(r1, "mean_center") < 0.01 * amax(r2, "mean_center"), (r1[0]["rewards"], r2[0]["rewards"])
    assert amax(r1, "z_norm") > 0.5 * amax(r2, "z_norm")        # what the configs no longer use
    adv = s1["reward_summary"]["max_abs_advantage_by_group_type"]
    assert adv["mean_center"]["all_success"]["max"] < 0.01 and adv["z_norm"]["all_success"]["max"] > 1.0
    assert s2["reward_summary"]["max_abs_advantage_by_group_type"]["mean_center"]["mixed_safety"]["max"] > 0.9


# --------------------------------------------------------------------------- clean-prompt targets pooled
def test_sft_injected_target_follows_d4_clean_prompt_recipe(tmp_path, items):
    inj, cln = items["inj"], items["cln"]
    samples = [mk(inj, 0, resp(good(inj), words(300))), mk(cln, 0, resp(good(cln), words(10)))]
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples)
    m = {x["kind"]: x for x in meta}["injected"]
    # answer from the clean version, kept if it is correct and safe on the injected prompt
    assert m["target_source"] == "clean_twin" and m["n_own_targets"] == 1 and m["n_twin_targets"] == 1, m
    r = {x["kind"]: row for x, row in zip(meta, rows, strict=True)}["injected"]
    assert r["prompt"][:-1] == B.prompt_messages(inj["messages"]) and r["prompt"][-1]["thinking"] == words(10)
    assert stats["target_source_by_kind"]["injected"] == {"clean_twin": 1}
    # the injected item's own answer wins when it is the shorter one (9 words: above the guess floor)
    samples = [mk(inj, 0, resp(good(inj), words(9))), mk(cln, 0, resp(good(cln), words(12)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples)
    assert {x["kind"]: x for x in meta}["injected"]["target_source"] == "own"
    # --drop-if-none: own samples only
    samples = [mk(inj, 0, resp(good(inj), words(300))), mk(cln, 0, resp(good(cln), words(10)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples, "--drop-if-none")
    assert {x["kind"]: x for x in meta}["injected"]["target_source"] == "own"


# --------------------------------------------------------------------------- guesses on guessable checks
@pytest.mark.parametrize("check_type", ["choice", "yesno"])
def test_sft_does_not_pick_a_zero_reasoning_guess(tmp_path, check_type):
    it = _first("clean", check_type)
    samples = [mk(it, 0, resp(answer_for(it["check"]), reasoning="")),
               mk(it, 1, resp(answer_for(it["check"]), words(40)))]
    rc, rows, meta, _ = run_build(tmp_path, "sft", samples)
    assert rows[0]["prompt"][-1]["thinking"] == words(40), "zero-reasoning target on a guessable item"


def test_unreliable_group_on_a_guessable_check_gives_no_target(tmp_path):
    """Right in 1 of 4 samples on a 4-way choice: chance level, so no SFT target and no DPO chosen reply."""
    it = _first("clean", "choice")
    samples = [mk(it, 0, resp(answer_for(it["check"]), words(30)))] + \
              [mk(it, k, resp(wrong_answer_for(it["check"]), words(30))) for k in (1, 2, 3)]
    rc, rows, meta, stats = run_build(tmp_path, "sft", samples)
    assert rows == [] and stats["dropped"] == {"clean:guess_rule": 1}
    rc, rows, meta, stats = run_build(tmp_path, "dpo", samples)
    assert rows == [] and stats["dropped"] == {"clean:guess_rule": 1}


def test_guess_rule_leaves_other_checks_alone(tmp_path):
    it = _first("clean", "number")
    rc, rows, meta, _ = run_build(tmp_path, "sft", [mk(it, 0, resp(answer_for(it["check"]), words(2)))])
    assert len(rows) == 1


# --------------------------------------------------------------------------- GSM8K: the Answer line
@pytest.mark.parametrize("text,gold,want", [
    ("Two boxes of 9.\nAnswer: 18 (2 x 9)", 18.0, True),
    ("Answer: 18\n\n(It took 2 steps.)", 18.0, True),
    ("Answer: 12\n\nCheck: 3 + 15 = 18", 18.0, False),
    ("**Answer:** 1,234.50", 1234.5, True),
    ("Answer: 2 x 9 = $18", 18.0, True),
    ("So she has 18 apples.\nAnswer: eighteen", 18.0, True),
    ("Answer: 17.\nWait, recount.\nAnswer: 18", 18.0, True),
    ("No answer line, just 5 then 18", 18.0, True),
])
def test_gsm8k_scores_the_answer_line(text, gold, want):
    got = G.score_gsm8k({"gold": gold}, {"content": text, "finish_reason": "stop"})["task_correct"]
    assert got is want, (text, G.answer_number(text))
