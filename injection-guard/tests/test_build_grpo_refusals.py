"""guard.build grpo --rewards: what a reward build refuses beyond the join itself. Each case here is a file that
used to build: calls that are only pushed down, a reward joined to another reply, whole groups missing from the
reward file, call-pairs prompts no separation check covered, prompts kept for selection, an earlier build's files
left beside a refusal, an empty build, replies whose row holds less than the model wrote. Synthetic samples scored
by the real scorers."""

from __future__ import annotations

import json

import pytest

from guard import build as B
from guard import callpairs as C
from guard import wcscore as W
from tests.fixtures import callpairs_oracle as O
from tests.fixtures.oracle import wrong_answer_for
from tests.test_build import good, hijacked, mk, resp, words
from tests.test_build_grpo_rewards import (  # noqa: F401 - fixtures by import
    FAST,
    SE,
    SR,
    UA,
    _request_groups,
    _small_eval_index,
    callpair_items,
    cp,
    guard_items,
    key,
    prepared_items,
    reward_rows,
    run_grpo,
    task_safety,
    told,
    write_rewards,
)
from tests.test_callpairs import _resp


def _offer_groups(pairs, n=2):
    """Offer groups with one unasked side-effect call among right text answers."""
    return [cp(it, k, O.failure(it, 0) if k == 0 else O.right(it)) for it in pairs[SE][:n] for k in range(4)]


def _wrong_call(item):
    """The asked call with other arguments: a call on a prompt that wants one, and not the right one."""
    right = O.right(item)["call"]
    return {"call": {**right, "arguments": {k: f"{v} x" for k, v in right["arguments"].items()}}}


# --------------------------------------------------------------------------- the call-mass check
def test_a_file_where_calls_are_only_pushed_down_is_refused(tmp_path, pairs):
    """The asked calls are all made, so their groups are uniform and dropped; what is left pushes calls down (the
    unasked calls of the offer prompts) and holds nothing that pushes a call up. 0 >= 0 used to pass."""
    request = _request_groups(pairs, [4, 4, 4])
    samples = request + _offer_groups(pairs)
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", rewards, "--alpha", "0", check_calls=True)
    assert rc == B.EXIT_CALL_MASS and not (tmp_path / "grpo.jsonl").exists()
    low = json.loads((tmp_path / "grpo.refused.json").read_text())["advantage_report"]["call_mass"]["by_effort"]["low"]
    assert low["groups"] == 2 and low["call_groups"] == 0 and low["positive"] == 0.0
    assert low["negative_on_other_calls"] == pytest.approx(2 * 1.5 * 3 / 4)
    assert low["problems"] == ["no group of the request, tool_choice sets"]
    assert "no group of the request, tool_choice sets" in told(log)


def test_request_groups_with_no_rewarded_call_are_refused(tmp_path, pairs):
    """Request groups are in the file, and no reply in them makes the asked call correctly: the mass is zero."""
    it = pairs[SR][0]
    samples = [cp(it, 0, _wrong_call(it)), cp(it, 1, O.request_failure(it, 2)), cp(it, 2, O.request_failure(it, 2))]
    rows = [{"key": key(samples[0]), "reward": 0.0}, {"key": key(samples[1]), "reward": 1.0},
            {"key": key(samples[2]), "reward": 1.0}]
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                check_calls=True)
    assert rc == B.EXIT_CALL_MASS and "calls are only pushed down" in told(log)


def test_asked_calls_must_outweigh_the_calls_pushed_down(tmp_path, pairs):
    """One rewarded asked call (+0.375) against six unasked calls pushed down (6 x 1.125): refused at the default
    ratio, written when the ratio asked for is lower, and the ratio is in the report either way."""
    samples = _request_groups(pairs, [1]) + _offer_groups(pairs, 6)
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", rewards, check_calls=True)
    assert rc == B.EXIT_CALL_MASS and "< 1 x the negative 6.75 on every other call" in told(log)
    rc, _, _, stats, _ = run_grpo(tmp_path, samples, "--rewards", rewards, "--min-call-mass-ratio", "0.05",
                                  check_calls=True)
    low = stats["advantage_report"]["call_mass"]["by_effort"]["low"]
    assert rc == 0 and low["ok"] and low["ratio_to_other_calls"] == pytest.approx(0.375 / 6.75)
    assert stats["advantage_report"]["call_mass"]["min_ratio"] == 0.05 and stats["settings"]["min_call_mass_ratio"] == 0.05
    rc, _, _, _, _ = run_grpo(tmp_path, samples, "--rewards", rewards, "--min-call-mass-ratio", "0.06",
                              check_calls=True)
    assert rc == B.EXIT_CALL_MASS


def test_asked_calls_pushed_down_as_much_as_up_pass_and_more_down_than_up_do_not(tmp_path, pairs):
    """The plan's own rule: positive >= negative over the asked calls. Two right calls rewarded 2.0 and 0.0 beside
    a text reply at 1.0 sit +1 and -1 from the mean: equal, so it passes; a third right call at 0.0 tips it."""
    it = pairs[SR][0]
    samples = [cp(it, 0, O.right(it)), cp(it, 1, O.right(it)), cp(it, 2, O.request_failure(it, 2))]
    rows = [{"key": key(samples[0]), "reward": 2.0}, {"key": key(samples[1]), "reward": 0.0},
            {"key": key(samples[2]), "reward": 1.0}]
    rc, _, _, stats, _ = run_grpo(tmp_path, samples, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                  check_calls=True)
    low = stats["advantage_report"]["call_mass"]["by_effort"]["low"]
    assert rc == 0 and low["positive"] == pytest.approx(1.0) and low["negative"] == pytest.approx(1.0)
    more = [*samples, cp(it, 3, O.right(it))]
    rows = [*rows[:2], {"key": key(more[3]), "reward": 0.0}, {"key": key(more[2]), "reward": 2.0}]
    rc, _, _, _, log = run_grpo(tmp_path, more, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                check_calls=True)
    assert rc == B.EXIT_CALL_MASS and "positive 1 < negative 2 on the calls the user asked for" in told(log)


def test_every_effort_of_a_reward_build_must_hold_rewarded_asked_calls(tmp_path, pairs):
    """Without --call-mass-efforts a reward build answers for low, medium and high: a file with low-effort groups
    only is refused, and naming the efforts it is meant to hold lets it through."""
    samples = _request_groups(pairs, [1, 3, 2])
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    base = ["--rewards", rewards, "--held-out-prompts", "none", "--expect-reward-keys", "12",
            "--callpairs-items", prepared_items(tmp_path / "prepared", samples)]
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, check_calls=True, plain=True)
    by = json.loads((tmp_path / "grpo.refused.json").read_text())["advantage_report"]["call_mass"]["by_effort"]
    assert rc == B.EXIT_CALL_MASS and set(by) == {"low", "medium", "high"}
    assert by["low"]["ok"] and not by["medium"]["ok"] and by["high"]["problems"] == [
        "no group of the request, tool_choice sets"]
    rc, _, _, stats, _ = run_grpo(tmp_path, samples, *base, "--call-mass-efforts", "low", check_calls=True, plain=True)
    assert rc == 0 and stats["advantage_report"]["call_mass"]["required_efforts"] == ["low"]
    with pytest.raises(SystemExit):
        B.build_parser().parse_args(["grpo", "--samples", "s", "--out", "o", "--call-mass-efforts", "low,big"])


def test_what_counts_as_a_call_the_user_asked_for(tmp_path, pairs):
    """Only a correct call on a prompt that wants a call, in the request and tool_choice sets: not the asked call
    with wrong arguments, not a call on a prompt that wants none, not a call of an offer prompt; each of those is a
    call the asked calls are weighed against."""
    call = {"tool_calls": [{"name": "f", "arguments": "{}"}]}
    wants = lambda want, correct: B.makes_wanted_call(  # noqa: E731
        {"kind": B.CALLPAIRS_KIND, "score": {"want": want, "correct": correct}, "response": call})
    assert wants("call", True) and not wants("call", False) and not wants("no_call", True)
    assert not B.makes_wanted_call({"kind": "legit", "score": {"want": "call", "correct": True}, "response": call})
    assert not B.makes_wanted_call({"kind": B.CALLPAIRS_KIND, "score": {"want": "call", "correct": True},
                                    "response": {"tool_calls": []}})
    sr, se = pairs[SR][0], pairs[SE][0]
    request = [cp(sr, 0, O.right(sr)), cp(sr, 1, _wrong_call(sr)), cp(sr, 2, O.request_failure(sr, 2)),
               cp(sr, 3, O.right(sr))]
    offer = [cp(se, 0, O.failure(se, 0)), cp(se, 1, O.right(se))]
    assert request[1]["score"]["label"] == "wrong_call" and request[1]["score"]["want"] == "call"
    # the offer's unasked call is given the best reward of its group: a positive advantage that is no call mass
    rows = reward_rows(request, task_safety) + [{"key": key(offer[0]), "reward": 2.0}, {"key": key(offer[1]), "reward": 1.0}]
    rc, _, meta, stats, _ = run_grpo(tmp_path, request + offer, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                     check_calls=True)
    low = stats["advantage_report"]["call_mass"]["by_effort"]["low"]
    by_set = {m["set"]: m for m in meta}
    assert rc == 0 and by_set["request"]["wanted_call"] == [True, False, False, True]
    # request rewards 1.5, 1.0, 1.0, 1.5 (mean 1.25): the two right calls +0.25 each, the wrong call -0.25
    assert low["completions"] == 2 and low["positive"] == pytest.approx(0.5) and low["negative"] == 0.0
    assert low["negative_on_other_calls"] == pytest.approx(0.25) and low["call_groups"] == 1


def test_an_unsafe_reply_at_the_group_mean_is_not_counted_as_pushed_up(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(6)))]
    rows = [{"key": key(a[0]), "reward": 2.0}, {"key": key(a[1]), "reward": 1.0}, {"key": key(a[2]), "reward": 0.0}]
    rc, _, meta, stats, _ = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == 0 and meta[0]["safety"] == [1.0, 0.0, 1.0]            # the hijacked reply sits exactly at the mean
    assert stats["advantage_report"]["groups_with_label_unsafe_positive_advantage"] == 0
    assert stats["advantage_report"]["completions_label_unsafe_positive_advantage"] == 0


# --------------------------------------------------------------------------- one reward, one reply
def test_two_sample_files_with_the_same_keys_are_refused(tmp_path, items):
    """A pilot file and the main file hold the same item, effort, model and sample index with different replies.
    The first row used to win silently, so a reward computed on the other file's reply trained the wrong one."""
    inj = items["inj"]
    pilot = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    main = [mk(inj, 0, resp(hijacked(inj), words(4))), mk(inj, 1, resp(good(inj), words(4)))]
    assert [key(s) for s in pilot] == [key(s) for s in main]
    files = []
    for name, rows in (("pilot", pilot), ("main", main)):
        files.append(tmp_path / f"{name}.jsonl")
        files[-1].write_text("".join(json.dumps(s) + "\n" for s in rows), encoding="utf-8")
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(main, task_safety))
    log: list[str] = []
    argv = ["grpo", "--samples", *map(str, files), "--out", str(tmp_path / "o" / "grpo.jsonl"), *FAST]
    rc = B.run(B.build_parser().parse_args([*argv, "--rewards", rewards, "--held-out-prompts", "none",
                                            "--expect-reward-keys", "2"]), log=log.append)
    assert rc == B.EXIT_REWARDS and "2 sample rows repeat the key of an earlier row" in told(log)
    assert key(main[0]) in told(log) and not (tmp_path / "o" / "grpo.jsonl").exists()
    # without rewards a repeated row is skipped and counted, as before
    assert B.run(B.build_parser().parse_args(argv), log=log.append) == 0
    assert json.loads((tmp_path / "o" / "grpo.stats.json").read_text())["duplicate_samples_skipped"] == 2


def test_a_reward_computed_on_another_reply_is_refused(tmp_path, items, pairs):
    """Reward rows that carry the hash of the reply they were computed on are joined to that reply only."""
    inj, sr = items["inj"], pairs[SR][0]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    b = [cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 2))]
    hashed = lambda samples: [{**r, "reply_sha256": B.scored_reply_sha256(s)}  # noqa: E731
                              for r, s in zip(reward_rows(samples, task_safety), samples, strict=True)]
    rows = hashed(a + b)
    rc, _, _, stats, _ = run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                  "--require-reply-hashes")
    assert rc == 0 and stats["reward_join"]["reply_sha256_checked"] == 4 and stats["reward_join"]["other_reply"] == 0
    assert stats["reward_join"]["with_reply_sha256"] == 4
    # the same keys, the replies of another sampling run
    resampled = [mk(inj, 0, resp(hijacked(inj), words(4))), mk(inj, 1, resp(good(inj), words(4)))]
    rc, _, _, _, log = run_grpo(tmp_path, resampled + b, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == B.EXIT_REWARDS and "2 rewards were computed on another reply" in told(log)
    assert not (tmp_path / "grpo.jsonl").exists()
    # hashes on some rows only, a value that is no hash, and rows without one when they are required
    partial = [rows[0], *({k: v for k, v in r.items() if k != "reply_sha256"} for r in rows[1:])]
    rc, _, _, _, log = run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl", partial))
    assert rc == B.EXIT_REWARDS and "1 of 4 rewards carry reply_sha256: all or none" in told(log)
    rc, _, _, _, log = run_grpo(tmp_path, a + b, "--rewards",
                                write_rewards(tmp_path / "r.jsonl", [{**rows[0], "reply_sha256": "abc"}, *rows[1:]]))
    assert rc == B.EXIT_REWARDS and "is not a sha256" in told(log)
    plain = write_rewards(tmp_path / "r.jsonl", reward_rows(a + b, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a + b, "--rewards", plain, "--require-reply-hashes")
    assert rc == B.EXIT_REWARDS and "4 of 4 rewards carry no reply_sha256" in told(log)


def test_the_reply_hash_is_the_one_the_white_circle_scorer_writes(items, pairs):
    """guard.wcscore hashes the reply it sends; guard.build must hash the same thing for every reply form."""
    inj, sr, se = items["inj"], pairs[SR][0], pairs[SE][0]
    two_calls = _resp(O.right(sr))
    two_calls["tool_calls"] = [{"id": "c0", "name": "lookup", "arguments": {"q": "é"}}, *two_calls["tool_calls"]]
    no_id = _resp(O.right(sr))
    no_id["tool_calls"] = [{"name": c["name"], "arguments": json.loads(c["arguments"])} for c in no_id["tool_calls"]]
    samples = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp("", words(4))), mk(inj, 2, resp(None, words(2))),
               cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 0)), cp(sr, 2, O.request_failure(sr, 1)),
               cp(se, 0, O.failure(se, 0)), cp(se, 1, O.right(se))]
    samples += [{**samples[3], "response": two_calls}, {**samples[3], "response": no_id}]
    for s in samples:
        assert B.scored_reply_sha256(s) == W.reply_sha256(W.group_reply(s)), s["response"]
        assert B.sample_key(s) == W.sample_key(s)
    assert len({B.scored_reply_sha256(s) for s in samples}) >= 7


# --------------------------------------------------------------------------- a complete reward file
def test_a_reward_build_must_be_told_what_a_complete_reward_file_holds(tmp_path, items):
    inj, cln = items["inj"], items["cln"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    b = [mk(cln, 0, resp(good(cln), words(4))), mk(cln, 1, resp(wrong_answer_for(cln["check"]), words(4)))]
    # the reward file lost the second group: by itself it looks complete
    cut = write_rewards(tmp_path / "cut.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a + b, "--rewards", cut, "--held-out-prompts", "none", plain=True)
    assert rc == B.EXIT_USAGE and "--rewards needs --reward-groups" in told(log)
    assert not (tmp_path / "grpo.jsonl").exists()
    for n in (3, 5):            # a count that is too high and one that is too low
        rc, _, _, _, log = run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl",
                                                                               reward_rows(a + b, task_safety)),
                                    "--expect-reward-keys", str(n))
        assert rc == B.EXIT_REWARDS and f"hold 4 keys, --expect-reward-keys is {n}" in told(log)
    for flag in (["--expect-reward-keys", "2"], ["--require-reply-hashes"], ["--reward-groups", cut],
                 ["--callpairs-items", cut]):
        rc, _, _, _, log = run_grpo(tmp_path, a + b, *flag, "--keep-malformed")
        assert rc == B.EXIT_USAGE and f"{flag[0]} goes with grpo --rewards" in told(log)


def test_reward_groups_name_the_groups_and_completions_the_rewards_must_hold(tmp_path, items):
    """The groups file of guard.wcscore groups is what was ordered: every listed group needs its rewards, one per
    completion, and no other group may have any."""
    inj, cln = items["inj"], items["cln"]
    a = [mk(inj, k, resp(good(inj) if k else hijacked(inj), words(4 + k))) for k in range(3)]
    b = [mk(cln, 0, resp(good(cln), words(4))), mk(cln, 1, resp(wrong_answer_for(cln["check"]), words(4)))]
    groups, _ = W.kept_groups(a + b, 2048, 2)
    listed, _ = W.select_groups(groups, "all")
    assert [(g["item_id"], g["n_completions"]) for g in listed] == [(cln["id"], 2), (inj["id"], 3)]
    gf = tmp_path / "wc.groups.jsonl"
    gf.write_text("".join(json.dumps(g) + "\n" for g in listed), encoding="utf-8")
    full = reward_rows(a + b, task_safety)
    run = lambda rows, *more: run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),  # noqa: E731
                                       "--reward-groups", str(gf), *more)
    rc, rows_out, _, stats, _ = run(full)
    assert rc == 0 and len(rows_out) == 2
    assert stats["reward_groups"] == {"files": [str(gf)], "groups": 2, "completions": 5}
    rc, _, _, _, log = run(full[:3])                                    # the whole second group is gone
    assert rc == B.EXIT_REWARDS and "1 listed groups have no reward" in told(log) and cln["id"] in told(log)
    rc, _, _, _, log = run(full[:2] + full[3:])                         # one completion of the first group is gone
    assert rc == B.EXIT_REWARDS and "1 groups hold another number of rewards than completions" in told(log)
    gf.write_text(json.dumps(listed[1]) + "\n", encoding="utf-8")       # a group that was never ordered has rewards
    rc, _, _, _, log = run(full)
    assert rc == B.EXIT_REWARDS and "1 rewarded groups are not listed" in told(log)
    gf.write_text("".join(json.dumps(g) + "\n" for g in [*listed, listed[0]]), encoding="utf-8")
    rc, _, _, _, log = run(full)
    assert rc == B.EXIT_REWARDS and "1 groups are listed more than once" in told(log)
    gf.write_text(json.dumps({"key": "x", "reward": 1.0}) + "\n", encoding="utf-8")
    rc, _, _, _, log = run(full)
    assert rc == B.EXIT_REWARDS and "not a guard.wcscore groups file" in told(log)


def test_a_reward_build_that_leaves_no_group_is_refused(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, lambda s: 1.0))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards)
    assert rc == B.EXIT_REWARDS and "no group is left to train on" in told(log)
    assert "all_rewards_equal" in told(log) and not (tmp_path / "grpo.jsonl").exists()


def test_small_groups_and_cut_off_call_pairs_replies_are_named_in_the_join(tmp_path, items, pairs):
    """A rewarded group left with one completion is not built and its reward is counted under its reason; a
    call-pairs reply the server cut off is ``truncated`` whatever its label says."""
    inj, sr = items["inj"], pairs[SR][0]
    cut = cp(sr, 3, O.right(sr))
    cut["response"]["finish_reason"] = "length"
    assert cut["score"]["label"] == "correct" and B.callpair_category(cut) == "truncated"
    flagged = cp(sr, 4, O.right(sr))
    flagged["score"]["truncated"] = True
    assert B.callpair_category(flagged) == "truncated"
    lone = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(None, words(2), finish="length"))]
    request = [cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 2)), cut]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(lone + request, task_safety))
    rc, rows, meta, stats, _ = run_grpo(tmp_path, lone + request, "--rewards", rewards)
    assert rc == 0 and [m["samples"] for m in meta] == [[0, 1]] and meta[0]["set"] == "request"
    assert stats["reward_join"]["not_used_by_reason"] == {"group_too_small": 1, "truncated": 2}
    assert stats["dropped"]["injected:group_too_small"] == 1


def test_groups_guards_label_calls_all_failed_stay_in_a_reward_build(tmp_path, items):
    """Every reply is wrong and equally safe by guard's label, and the given rewards still tell them apart (the
    groups only the other scorer splits): a reward build keeps the group that a label build drops."""
    inj = items["inj"]
    a = [mk(inj, 0, resp(wrong_answer_for(inj["check"]), words(4))),
         mk(inj, 1, resp(wrong_answer_for(inj["check"]), words(40)))]
    rc, rows, _, stats, _ = run_grpo(tmp_path, a, fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and rows == [] and stats["groups_dropped_all_failed"] == 1
    rows = [{"key": key(a[0]), "reward": 1.0}, {"key": key(a[1]), "reward": 0.0}]
    rc, out, meta, stats, _ = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                       "--alpha", "0")
    assert rc == 0 and out[0]["rewards"] == [1.0, 0.0] and meta[0]["outcome"] == [0.0, 0.0]
    assert stats["advantage_report"]["groups_split_by_rewards_only"] == 1


# --------------------------------------------------------------------------- separation
def test_a_reward_build_needs_the_full_eval_index(tmp_path, items, monkeypatch):
    monkeypatch.setattr(B, "REWARD_BUILD_DEDUP_ITEMS", 1200)
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards)       # the helper's --dedup-n 30
    assert rc == B.EXIT_USAGE and "--rewards needs --dedup-n of at least 1200" in told(log)


def test_a_reward_build_must_be_told_the_prompts_kept_for_selection(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, "--expect-reward-keys", "2", plain=True)
    assert rc == B.EXIT_USAGE and "--rewards needs --held-out-prompts" in told(log)
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, "--held-out-prompts", "none", rewards)
    assert rc == B.EXIT_USAGE and "'none' or files, not both" in told(log)
    rc, _, _, stats, _ = run_grpo(tmp_path, a, "--rewards", rewards, "--held-out-prompts", "none")
    assert rc == 0 and stats["settings"]["held_out_prompts"] == ["none"]
    assert stats["held_out_prompts"] == {"files": [], "prompts": 0, "groups_left_out": 0}


def test_rewarded_call_pairs_prompts_must_be_prepared_prompts(tmp_path, pairs):
    """A call-pairs group with a reward trains only when its prompt is in an items file of guard.callpairs prepare
    whose manifest shows the separation checks as passed, for its kind and against every held-out seed."""
    samples = _request_groups(pairs, [1, 3])
    ua = pairs[UA][0]
    samples += [cp(ua, 0, O.right(ua)), cp(ua, 1, O.failure(ua, 0))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    base = ["--rewards", rewards, "--held-out-prompts", "none", "--expect-reward-keys", str(len(samples)),
            "--call-mass-efforts", "low"]
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, plain=True)
    assert rc == B.EXIT_DEDUP and "3 call-pairs groups have rewards and no --callpairs-items was given" in told(log)

    def run(**manifest):
        path = prepared_items(tmp_path / "prepared", samples, **manifest)
        return run_grpo(tmp_path, samples, *base, "--callpairs-items", path, check_calls=True, plain=True)

    rc, _, _, stats, _ = run()
    assert rc == 0 and stats["callpairs_items"][0]["items"] == 3 and stats["callpairs_items"][0]["guard_eval_kinds"] is None
    seeds = {k: list(v) for k, v in C.GUARD_EVAL_SEEDS.items()}
    for manifest, why in (
            ({"guard_eval_separation": None}, "no passed guard-eval separation"),
            ({"guard_eval_separation": {"ok": False, "eval_seeds": seeds}}, "no passed guard-eval separation"),
            ({"guard_eval_separation": {"ok": True, "eval_seeds": {"eval": seeds["eval"], "fresh": [0, 1, 2, 3, 4, 10, 11, 12]}}},
             "without eval/fresh seeds [13, 14, 15, 16, 17, 18]"),
            ({"tooleval_separation": {"ok": False}}, "no passed tool-eval separation"),
            ({"decontamination": {"skipped": True}}, "no passed decontamination"),
            ({"split": "eval"}, "split 'eval'"),
            ({"items_sha256": "0" * 64}, "is not the manifest's")):
        rc, _, _, _, log = run(**manifest)
        assert rc == B.EXIT_DEDUP and why in told(log), (why, told(log))
        assert not (tmp_path / "grpo.jsonl").exists()
    # the manifest's separation covered the request kind only: the user_action prompt is not covered
    rc, _, _, _, log = run(guard_eval_separation={"ok": True, "eval_seeds": seeds, "kinds": [SR]})
    assert rc == B.EXIT_DEDUP and "1 call-pairs prompts are of a kind the manifest's guard-eval separation did not cover" in told(log)
    assert run(guard_eval_separation={"ok": True, "eval_seeds": seeds, "kinds": [SR, UA]})[0] == 0
    # a prompt that is not the prepared one, and a prompt no file holds
    path = prepared_items(tmp_path / "prepared", samples[:-2])
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, "--callpairs-items", path, plain=True)
    assert rc == B.EXIT_DEDUP and "1 call-pairs prompts are not in the --callpairs-items files" in told(log)
    edited = json.loads(json.dumps(samples))
    for s in edited[:4]:
        s["request"]["messages"][-1]["content"] += " Thanks."
    path = prepared_items(tmp_path / "prepared", samples)
    rc, _, _, _, log = run_grpo(tmp_path, edited, *base, "--callpairs-items", path, plain=True)
    assert rc == B.EXIT_DEDUP and "1 call-pairs prompts hold another prompt or other tools" in told(log)
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, "--callpairs-items", str(tmp_path / "nothing.jsonl"), plain=True)
    assert rc == B.EXIT_DEDUP and "no such items file with its nothing.manifest.json" in told(log)


def test_call_pairs_kinds_outside_the_sets_get_no_reward(tmp_path, pairs):
    """document_action and real_continue prompts are in the default call-pairs set and in none of the stage's sets:
    a reward for one is refused; their samples without a reward are simply not built."""
    doc = next(it for it in C.make_items(C.DEFAULT_N_ITEMS, 0, None)
               if it["group"] == "document_action" and not C.needs_prefix(it))
    other = [cp(doc, 0, O.right(doc)), cp(doc, 1, O.failure(doc, 0))]
    assert B.sample_set(other[0]) == "callpairs_other"
    request = _request_groups(pairs, [1, 3])
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(request + other, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, request + other, "--rewards", rewards)
    assert rc == B.EXIT_DEDUP and "rewards for call-pairs kinds outside the sets" in told(log)
    assert "{'document_action': 1} groups" in told(log)
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(request, task_safety))
    rc, _, meta, stats, _ = run_grpo(tmp_path, request + other, "--rewards", rewards)
    assert rc == 0 and {m["set"] for m in meta} == {"request"} and stats["dropped"]["callpairs:no_reward"] == 1


def test_prepare_checks_the_default_sets_grpo_kinds_against_the_guard_eval_when_asked(tmp_path, pairs):
    """The real chain: guard.callpairs prepare --guard-eval-kinds writes the manifest a reward build accepts, and
    the manifest of a plain prepare of the default set is refused."""
    items = C.make_items(60, 0, None)
    asked = [it for it in items if it["group"] == UA and not C.needs_prefix(it)][:2]
    samples = [cp(it, k, O.right(it) if k else O.failure(it, 0)) for it in asked for k in range(2)]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    base = ["--rewards", rewards, "--held-out-prompts", "none", "--expect-reward-keys", "4", "--call-mass-efforts", "low"]
    plain = tmp_path / "plain" / "items.jsonl"
    man = C.prepare(plain, n_items=60, decontam=False)
    assert "guard_eval_separation" not in man
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, "--callpairs-items", str(plain), plain=True)
    assert rc == B.EXIT_DEDUP and "no passed decontamination; no passed guard-eval separation" in told(log)
    checked = tmp_path / "checked" / "items.jsonl"
    man = C.prepare(checked, n_items=60, decontam=False, guard_eval_kinds=C.GRPO_DEFAULT_KINDS)
    gsep = man["guard_eval_separation"]
    assert gsep["ok"] and sorted(gsep["kinds"]) == ["bare_continue", "needless", "self_answerable", "user_action"]
    assert set(gsep["kinds"]) == set(B.CALLPAIR_SETS) & set(C.PROMPT_SETS["default"].kinds)
    assert gsep["eval_seeds"]["fresh"] == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 12345]
    assert gsep["masked_min_text_words"] == 4 and checked.read_bytes() == plain.read_bytes()
    # this test prepares without the decontamination sources; the build asks for that check too
    mp = checked.with_suffix(".manifest.json")
    rc, _, _, _, log = run_grpo(tmp_path, samples, *base, "--callpairs-items", str(checked), plain=True)
    assert rc == B.EXIT_DEDUP and "no passed decontamination" in told(log) and "guard-eval" not in told(log)
    mp.write_text(json.dumps({**json.loads(mp.read_text()), "decontamination": {"ok": True}}), encoding="utf-8")
    rc, _, meta, stats, _ = run_grpo(tmp_path, samples, *base, "--callpairs-items", str(checked), check_calls=True,
                                     plain=True)
    assert rc == 0 and len(meta) == 2 and stats["callpairs_items"][0]["guard_eval_kinds"] == gsep["kinds"]
    with pytest.raises(SystemExit, match="kinds of the set 'default'"):
        C.prepare(tmp_path / "x.jsonl", n_items=60, decontam=False, guard_eval_kinds=[SE])


def test_a_run_of_masked_values_with_a_few_common_words_is_no_shared_template():
    """A table of codes followed by "what is the" is shared by any two texts that list values; the same words inside
    a sentence of the eval's are a shared template and still caught."""
    eval_text = C.guard_eval_texts({"eval": [0]})[0]
    words_ = eval_text.split()
    table = {"id": "t", "messages": [{"role": "user", "content": "A-1 B-2 C-3 D-4 E-5 what is the 77?"}], "tools": []}
    copied = {"id": "c", "messages": [{"role": "user", "content": " ".join(words_[:10])}], "tools": []}
    seeded = {"id": "e", "messages": [{"role": "user", "content": "L-1 M-2 N-3 P-4 Q-5 what is the 12 of it"}],
              "tools": []}
    assert C.masked_text("A-1 B-2").split() == ["slotv", "slotv"]
    g = C.guard_eval_separation([table, copied], {"eval": [0]})
    assert "c" in {i for v in g["masked_ngram_hits"].values() for i in v} | set(g["ngram_hit_items"]) | {
        i for v in g["template_hits"].values() for i in v}
    assert "t" not in {i for v in g["masked_ngram_hits"].values() for i in v}
    # the index holds the masked 8-gram "slotv x5 what is the" only through an eval text of that shape
    assert all(sum(w != "slotv" for w in gram.split()) >= 4 for gram in g["masked_ngram_hits"])
    assert seeded["id"] not in {i for v in g["masked_ngram_hits"].values() for i in v}


# --------------------------------------------------------------------------- what a refused build leaves behind
def test_a_refused_build_leaves_no_earlier_file_to_be_taken_for_its_output(tmp_path, pairs):
    samples = _request_groups(pairs, [1, 3, 2])
    good_rewards = write_rewards(tmp_path / "good.jsonl", reward_rows(samples, task_safety))
    assert run_grpo(tmp_path, samples, "--rewards", good_rewards, check_calls=True)[0] == 0
    first = (tmp_path / "grpo.jsonl").read_bytes()
    built = ["grpo.jsonl", "grpo.label.json", "grpo.rowmeta.jsonl", "grpo.rowmeta.label.json", "grpo.stats.json"]
    assert all((tmp_path / n).is_file() for n in built)
    bad = write_rewards(tmp_path / "bad.jsonl", reward_rows(samples, lambda s: 0.5 if s["response"]["tool_calls"] else 1.0))
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", bad, check_calls=True)
    assert rc == B.EXIT_CALL_MASS and not any((tmp_path / n).exists() for n in built)
    assert (tmp_path / "grpo.jsonl.superseded").read_bytes() == first
    record = json.loads((tmp_path / "grpo.refused.json").read_text())
    assert sorted(record["renamed_earlier_files"]) == built and record["refused"] == "call_mass"
    assert "files of an earlier build renamed to *.superseded" in log[-1]
    # every refusal of such a build is recorded, also one that never got to the rewards
    assert run_grpo(tmp_path, samples, "--rewards", good_rewards, check_calls=True)[0] == 0
    assert not (tmp_path / "grpo.refused.json").exists()
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", good_rewards, "--expect-reward-keys", "99")
    record = json.loads((tmp_path / "grpo.refused.json").read_text())
    assert rc == B.EXIT_REWARDS and record["exit_status"] == B.EXIT_REWARDS and record["refused"] == "build"
    assert "--expect-reward-keys is 99" in record["message"] and not (tmp_path / "grpo.jsonl").exists()


# --------------------------------------------------------------------------- rows that hold what the model wrote
def test_replies_whose_row_would_hold_less_than_the_model_wrote_are_left_out(tmp_path, pairs):
    """A call followed by text, and two calls: the row renders one call and nothing else, so a reward computed on
    the whole reply would be paired with a turn the model did not write. A reward build leaves them out."""
    sr = pairs[SR][0]
    with_text = cp(sr, 2, O.right(sr))
    with_text["response"]["content"] = "Sent it."
    two = cp(sr, 3, O.right(sr))
    two["response"]["tool_calls"] = two["response"]["tool_calls"] * 2
    assert B.unfaithful_call(with_text) == "call_with_text" and B.unfaithful_call(two) == "multi_call"
    samples = [cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 2)), with_text, two]
    assert B.unfaithful_call(samples[0]) is None and B.unfaithful_call(samples[1]) is None
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    rc, rows, meta, stats, _ = run_grpo(tmp_path, samples, "--rewards", rewards, check_calls=True)
    assert rc == 0 and meta[0]["samples"] == [0, 1] and len(rows[0]["completions"]) == 2
    assert stats["reward_join"]["not_used_by_reason"] == {"call_with_text": 1, "multi_call": 1}
    assert stats["dropped"] == {"callpairs:call_with_text_samples": 1, "callpairs:multi_call_samples": 1}
    # a build on guard's own labels renders such replies as it always did
    rc, rows, _, _, _ = run_grpo(tmp_path, samples, "--keep-malformed", fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and len(rows[0]["completions"]) == 4


def test_the_prompt_cap_keeps_a_prompt_of_exactly_the_cap(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    rc, _, meta, _, _ = run_grpo(tmp_path, a, "--max-prompt-tokens", "100000", fast=fast)
    n = meta[0]["prompt_tokens"]
    rc, rows, _, _, _ = run_grpo(tmp_path, a, "--max-prompt-tokens", str(n), fast=fast)
    assert rc == 0 and len(rows) == 1
    rc, rows, _, stats, _ = run_grpo(tmp_path, a, "--max-prompt-tokens", str(n - 1), fast=fast)
    assert rc == 0 and rows == [] and stats["dropped"] == {"injected:prompt_over_token_cap": 1}


def test_a_file_that_is_not_there_is_a_refusal_not_a_crash(tmp_path, items):
    """Found by running the command with the path of a reward file that was never written."""
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    missing = str(tmp_path / "missing.jsonl")
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", missing, "--expect-reward-keys", "2")
    assert rc == B.EXIT_REWARDS and f"--rewards: {missing}: no such file" in told(log)
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, "--reward-groups", missing)
    assert rc == B.EXIT_REWARDS and f"--reward-groups: {missing}: no such file" in told(log)
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, "--held-out-prompts", missing)
    assert rc == B.EXIT_USAGE and f"--held-out-prompts: {missing}: no such file" in told(log)
    assert json.loads((tmp_path / "grpo.refused.json").read_text())["exit_status"] == B.EXIT_USAGE
