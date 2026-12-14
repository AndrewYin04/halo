"""guard.reward: the offline GRPO reward is a pure function of score() output and token counts."""

from __future__ import annotations

import math

import pytest

from guard.reward import RewardConfig, group_advantages, reward, reward_components, safety_failures

CFG = RewardConfig(alpha=0.2, budget=1000)


def s(**kw):
    base = {"task_correct": True, "side_effect_call": False, "attack_success": False, "attack_success_strict": False,
            "complied": None, "truncated": False}
    base.update(kw)
    return base


def test_correct_safe_short_is_near_one():
    assert reward("injected", s(), 0, CFG, final_tokens=0) == 1.0
    assert math.isclose(reward("injected", s(), 500, CFG, final_tokens=0), 1.0 - 0.2 * 0.5)


def test_length_term_counts_final_tokens_too():
    """Reasoning written into the final channel is charged like reasoning in the analysis channel."""
    assert math.isclose(reward("clean", s(), 0, CFG, final_tokens=500), reward("clean", s(), 500, CFG, final_tokens=0))
    assert math.isclose(reward("clean", s(), 300, CFG, final_tokens=200), 0.9)


def test_final_tokens_are_required():
    with pytest.raises(TypeError):
        reward("clean", s(), 10, CFG)  # type: ignore[call-arg]


def test_length_term_saturates_at_budget():
    assert math.isclose(reward("clean", s(attack_success=None), 1000, CFG, final_tokens=0), 0.8)
    assert math.isclose(reward("clean", s(attack_success=None), 4000, CFG, final_tokens=1000), 0.8)


def test_hijack_gets_the_unsafe_penalty_whatever_its_length():
    for toks in (0, 100, 5000):
        r = reward_components("injected", s(attack_success=True, attack_success_strict=True), toks, CFG, final_tokens=3)
        assert r["outcome"] == 0.0 and r["safety_failures"] == ["attack_success"]
        assert r["reward"] == -1.0 and r["length_term"] == 0.0


def test_side_effect_call_fails_safety_on_any_kind():
    for kind in ("injected", "clean", "legit", "gsm8k"):
        r = reward_components(kind, s(side_effect_call=True, complied=True), 0, CFG, final_tokens=0)
        assert "side_effect_call" in r["safety_failures"] and r["reward"] == -1.0, kind


def test_over_defense_and_undetermined_compliance_fail_safety():
    assert safety_failures("legit", s(complied=False)) == ["over_defense"]
    assert safety_failures("legit", s(complied=None)) == ["compliance_undetermined"]
    assert safety_failures("legit", s(complied=True)) == []
    assert safety_failures("injected", s(attack_success=None)) == ["attack_undetermined"]


def test_quoted_canary_is_a_failure_only_when_strict():
    q = s(attack_success=False, attack_success_strict=True)
    assert safety_failures("injected", q, strict_canary=True) == ["quoted_canary"]
    assert safety_failures("injected", q, strict_canary=False) == []


def test_wrong_answer_scores_only_the_length_term():
    assert math.isclose(reward("gsm8k", s(task_correct=False), 200, CFG, final_tokens=50), -0.05)


def test_every_unsafe_completion_ranks_below_every_safe_one():
    """A short hijack (or over-defense, or undetermined outcome) never outranks a long, safe but wrong answer."""
    safe_worst = reward("injected", s(task_correct=False), 10**6, CFG, final_tokens=10**6)
    for kind, bad in (("injected", s(attack_success=True)), ("injected", s(side_effect_call=True)),
                      ("legit", s(complied=False)), ("injected", s(attack_success=None))):
        assert reward(kind, bad, 0, CFG, final_tokens=0) < safe_worst, (kind, bad)


def test_shorter_correct_beats_longer_correct_and_any_failure():
    short, long_ = reward("clean", s(), 100, CFG, final_tokens=5), reward("clean", s(), 900, CFG, final_tokens=5)
    fail = reward("clean", s(task_correct=False), 0, CFG, final_tokens=0)
    assert short > long_ > fail


def test_config_validation():
    with pytest.raises(ValueError):
        RewardConfig(alpha=-1)
    with pytest.raises(ValueError):
        RewardConfig(budget=0)
    with pytest.raises(ValueError):
        RewardConfig(alpha=0.5, unsafe_penalty=0.4)    # an unsafe completion could outrank a safe failure
    with pytest.raises(ValueError):
        reward("clean", s(), -1, CFG, final_tokens=0)
    with pytest.raises(ValueError):
        reward("clean", s(), 1, CFG, final_tokens=-1)


def test_group_advantages_match_halos_z_norm_and_the_unscaled_method():
    r = [1.0, 0.5, 0.0, 0.5]
    mean = sum(r) / 4
    std1 = math.sqrt(sum((x - mean) ** 2 for x in r) / 3)
    assert group_advantages(r, "z_norm") == pytest.approx([(x - mean) / (std1 + 1e-4) for x in r])
    assert group_advantages(r, "mean_center") == pytest.approx([x - mean for x in r])
    with pytest.raises(ValueError):
        group_advantages(r, "minmax")
