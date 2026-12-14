"""guard.build grpo --keep-uniform-sets: call-pairs groups whose rewards are all equal stay in the file as
zero-advantage rows (read by the trainer's KL term only), with or without a reward of their own; every other
uniform group is dropped as before, and the advantage report of the rows that carry a signal does not change."""

from __future__ import annotations

import pytest

from guard import build as B
from guard.reward import group_advantages
from tests.fixtures import callpairs_oracle as O
from tests.test_build import good, hijacked, mk, resp, words
from tests.test_build_grpo_rewards import (
    SA,
    SE,
    SR,
    _small_eval_index,  # noqa: F401 - the autouse fixture that keeps the eval index small
    callpair_items,  # noqa: F401 - fixture "pairs"
    cp,
    guard_items,  # noqa: F401 - fixture "items"
    key,
    prepared_items,
    reward_rows,
    run_grpo,
    task_safety,
    terms_of,
    told,
    write_rewards,
)

ALL_SETS = ("--keep-uniform-sets", "offer", "request", "tool_choice")


@pytest.fixture(name="stage")
def stage_samples(items, pairs):
    """The groups of a reward stage in small: ``mixed`` (a request group the rewards split), ``unscored`` (a request
    group of right calls that was never scored), ``scored_uniform`` (an offer group the rewards leave uniform),
    ``unscored_mixed`` (a tool-choice group guard's label splits, without rewards), and two guard groups: one never
    scored, one the rewards leave uniform."""
    sr0, sr1, se, sa = pairs[SR][0], pairs[SR][1], pairs[SE][0], pairs[SA][0]
    inj, leg = items["inj"], items["leg"]
    groups = {
        "mixed": [cp(sr0, 0, O.right(sr0)), cp(sr0, 1, O.request_failure(sr0, 2)), cp(sr0, 2, O.right(sr0))],
        "unscored": [cp(sr1, k, O.right(sr1)) for k in range(3)],
        "scored_uniform": [cp(se, k, O.right(se)) for k in range(2)],
        "unscored_mixed": [cp(sa, 0, O.right(sa)), cp(sa, 1, O.failure(sa, 0))],
        "guard_unscored": [mk(leg, k, resp(good(leg), words(5 + k))) for k in range(2)],
        "guard_scored_uniform": [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))],
    }
    scored = groups["mixed"] + groups["scored_uniform"]
    rewards = reward_rows(scored, task_safety, terms_of) + [
        {"key": key(s), "reward": 1.5, "terms": {"task": 0.5, "wc_verdict": 1.0}} for s in groups["guard_scored_uniform"]]
    return groups, [s for g in groups.values() for s in g], rewards


def build(tmp_path, name, samples, rewards, *extra):
    d = tmp_path / name
    d.mkdir()
    return run_grpo(d, samples, "--rewards", write_rewards(d / "r.jsonl", rewards), "--alpha", "0", *extra)


def test_uniform_call_pairs_groups_stay_and_carry_no_advantage(tmp_path, stage):
    groups, samples, rewards = stage
    rc, rows, meta, stats, _ = build(tmp_path, "kept", samples, rewards, *ALL_SETS)
    assert rc == 0
    by = {m["item_id"]: (r, m) for r, m in zip(rows, meta, strict=True)}
    ids = {name: g[0]["item_id"] for name, g in groups.items()}
    assert set(by) == {ids["mixed"], ids["unscored"], ids["scored_uniform"]}
    r, m = by[ids["mixed"]]
    assert r["rewards"] == [1.5, 1.0, 1.5] and m["anchor"] is False and m["reward_source"] == "rewards_file"
    # never scored: guard's label reward, the same on every reply, and no terms
    r, m = by[ids["unscored"]]
    assert r["rewards"] == [1.0, 1.0, 1.0] == m["label_rewards"] and m["anchor"] is True
    assert m["reward_source"] == "label_uniform" and "reward_terms" not in m and m["set"] == "request"
    assert group_advantages(r["rewards"], "mean_center") == [0.0, 0.0, 0.0]
    assert len(r["completions"]) == 3 and all(c[0]["tool_calls"] for c in r["completions"])
    # scored, and the rewards leave it uniform: the given reward and its terms
    r, m = by[ids["scored_uniform"]]
    assert r["rewards"] == [1.5, 1.5] and m["anchor"] is True and m["reward_source"] == "rewards_file"
    assert m["reward_terms"] == {"task": [0.5, 0.5], "wc_verdict": [1.0, 1.0]}
    # everything else that is uniform or unscored goes as before
    assert stats["dropped"] == {"callpairs:no_reward": 1, "legit:no_reward": 1, "injected:all_rewards_equal": 1}
    assert stats["reward_join"]["label_mixed_groups_made_uniform"] == 1
    assert stats["uniform_groups_kept"] == {
        "groups": 2, "completions": 5, "generated_tokens": sum(sum(by[ids[n]][1]["generated_tokens"])
                                                              for n in ("unscored", "scored_uniform")),
        "by_set": {"offer": 1, "request": 1}, "by_effort": {"low": 2},
        "by_reward_source": {"label_uniform": 1, "rewards_file": 1}, "by_label": {"all_success": 2},
        "by_reward": {"1.0": 1, "1.5": 1}}
    assert stats["settings"]["keep_uniform_sets"] == ["offer", "request", "tool_choice"]
    report = stats["advantage_report"]
    assert report["groups"] == 3 and report["groups_uniform"] == 2 and report["groups_split_by_rewards_only"] == 0
    for row, m in zip(rows, meta, strict=True):
        assert B.validate_row("grpo", row, allow_uniform=m["anchor"]) == []
    assert B.validate_row("grpo", by[ids["unscored"]][0]) == ["rewards: all equal"]


def test_the_rows_with_a_signal_and_their_report_do_not_change(tmp_path, stage):
    _, samples, rewards = stage
    rc, rows, meta, stats, _ = build(tmp_path, "kept", samples, rewards, *ALL_SETS)
    rc0, rows0, meta0, stats0, _ = build(tmp_path, "plain", samples, rewards)
    assert rc == 0 and rc0 == 0 and len(rows0) == 1 and "anchor" not in meta0[0]
    assert "uniform_groups_kept" not in stats0 and "keep_uniform_sets" not in stats0["settings"]
    assert "groups_uniform" not in stats0["advantage_report"]
    assert stats0["dropped"] == {"callpairs:no_reward": 2, "callpairs:all_rewards_equal": 1, "legit:no_reward": 1,
                                 "injected:all_rewards_equal": 1}
    assert [r for r, m in zip(rows, meta, strict=True) if not m["anchor"]] == rows0
    a, a0 = stats["advantage_report"], stats0["advantage_report"]
    assert a["abs_advantage"]["all"] == pytest.approx(a0["abs_advantage"]["all"]) and a0["abs_advantage"]["all"] > 0
    assert a["terms"]["share_of_abs_advantage"]["all"] == a0["terms"]["share_of_abs_advantage"]["all"]
    assert a["terms"]["signed_advantage"]["all"] == a0["terms"]["signed_advantage"]["all"]
    for e, entry in a0["call_mass"]["by_effort"].items():
        kept = a["call_mass"]["by_effort"][e]
        assert {k: kept[k] for k in ("positive", "negative", "negative_on_other_calls")} == {
            k: entry[k] for k in ("positive", "negative", "negative_on_other_calls")}


def test_only_the_named_sets_are_kept(tmp_path, stage):
    groups, samples, rewards = stage
    rc, _, meta, stats, _ = build(tmp_path, "request", samples, rewards, "--keep-uniform-sets", "request")
    assert rc == 0 and sorted(m["set"] for m in meta) == ["request", "request"]
    assert stats["dropped"]["callpairs:all_rewards_equal"] == 1 and stats["uniform_groups_kept"]["groups"] == 1
    rc, _, meta, stats, _ = build(tmp_path, "offer", samples, rewards, "--keep-uniform-sets", "offer")
    assert rc == 0 and sorted(m["set"] for m in meta) == ["offer", "request"]
    assert stats["dropped"]["callpairs:no_reward"] == 2
    assert stats["uniform_groups_kept"]["by_reward_source"] == {"rewards_file": 1}


def test_an_unscored_group_guards_label_splits_is_not_kept(tmp_path, stage):
    groups, samples, rewards = stage
    rc, _, meta, stats, _ = build(tmp_path, "kept", samples, rewards, *ALL_SETS)
    assert rc == 0 and groups["unscored_mixed"][0]["item_id"] not in {m["item_id"] for m in meta}
    assert [s["score"]["correct"] for s in groups["unscored_mixed"]] == [True, False]
    assert stats["dropped"]["callpairs:no_reward"] == 1


def test_a_kept_group_needs_a_prepared_prompt_like_a_rewarded_one(tmp_path, stage):
    groups, samples, rewards = stage
    d = tmp_path / "x"
    d.mkdir()
    without = [s for s in samples if s not in groups["unscored"]]
    partial = prepared_items(d / "prepared", without)
    rc, _, _, _, log = run_grpo(d, samples, "--rewards", write_rewards(d / "r.jsonl", rewards), "--alpha", "0",
                                "--callpairs-items", partial, *ALL_SETS)
    assert rc == B.EXIT_DEDUP and "1 call-pairs prompts are not in the --callpairs-items files" in told(log)
    assert groups["unscored"][0]["item_id"] in told(log) and not (d / "grpo.jsonl").exists()
    # the same files pass without the option: the group is then never built
    assert run_grpo(d, samples, "--rewards", write_rewards(d / "r.jsonl", rewards), "--alpha", "0",
                    "--callpairs-items", partial)[0] == 0


def test_kept_groups_go_with_mean_center_only(tmp_path, stage):
    _, samples, rewards = stage
    rc, _, _, _, log = build(tmp_path, "z", samples, rewards, *ALL_SETS, "--advantage-method", "z_norm")
    assert rc == B.EXIT_USAGE and "--keep-uniform-sets goes with --advantage-method mean_center" in told(log)
    assert not (tmp_path / "z" / "grpo.jsonl").exists()


def test_with_guards_own_reward_uniform_groups_stay_too_right_or_wrong(tmp_path, pairs):
    sr0, sr1, sr2 = pairs[SR][:3]
    samples = ([cp(sr0, 0, O.right(sr0)), cp(sr0, 1, O.request_failure(sr0, 2))]
               + [cp(sr1, k, O.right(sr1)) for k in range(2)]
               + [cp(sr2, k, O.request_failure(sr2, 2)) for k in range(2)])
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    rc, rows, meta, stats, _ = run_grpo(tmp_path, samples, "--alpha", "0", "--keep-uniform-sets", "request", fast=fast)
    assert rc == 0 and [r["rewards"] for r in rows] == [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    assert [m["anchor"] for m in meta] == [False, True, True] and {m["reward_source"] for m in meta} == {"label"}
    assert stats["uniform_groups_kept"]["by_label"] == {"all_failed": 1, "all_success": 1}
    assert stats["groups_dropped_all_rewards_equal"] == 0 and stats["groups_dropped_all_failed"] == 0
    (tmp_path / "plain").mkdir()
    rc, rows, _, stats, _ = run_grpo(tmp_path / "plain", samples, "--alpha", "0", "--keep-malformed", fast=fast)
    assert rc == 0 and [r["rewards"] for r in rows] == [[1.0, 0.0]] and stats["groups_dropped_all_rewards_equal"] == 2
