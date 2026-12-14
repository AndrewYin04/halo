"""guard.build grpo with rewards computed elsewhere: the reward join and what it refuses, call-pairs groups, replies
kept in their group with their shape, the token caps that leave out instead of cutting, the call-mass check, the
share of the advantage each reward term carries, and that a build without these options writes what it wrote
before. Synthetic samples scored by the real scorers."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from guard import build as B
from guard import callpairs as C
from guard.datafiles import _rules, read_jsonl
from guard.gen import make_items
from guard.reward import group_advantages
from guard.sample import sample_record
from tests.fixtures import callpairs_oracle as O
from tests.fixtures.oracle import answer_for, wrong_answer_for
from tests.test_build import SETTINGS, WordCounter, good, hijacked, mk, resp, words
from tests.test_callpairs import _resp

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ",".join(map(str, B.REWARD_BUILD_DEDUP_SEEDS))
FAST = ["--dedup-n", "30", "--dedup-seeds", SEEDS]
CP_SETTINGS = {**SETTINGS, "source": "callpairs"}
SR, SE, UA, SA = "side_effect_request", "side_effect_offer", "user_action", "self_answerable"


def cp(item, k, choice, usage=None, effort="low"):
    """One call-pairs sample row: an oracle choice scored by guard.callpairs.score_sample."""
    r = _resp(choice)
    if usage is not None:
        r["usage"] = {"prompt_tokens": 100, "completion_tokens": usage, "total_tokens": 100 + usage}
    return sample_record(item, k, 2000 + k, r, WordCounter(), {**CP_SETTINGS, "reasoning_effort": effort})


def key(s):
    return B.sample_key(s)


def write_rewards(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def reward_rows(samples, value, terms=None):
    """One reward row per sample: ``value(sample)``, with ``terms(sample)`` when given."""
    return [{"key": key(s), "reward": value(s), **({"terms": terms(s)} if terms else {})} for s in samples]


EXTENDED = ("--rewards", "--keep-malformed", "--max-generated-tokens", "--max-prompt-tokens", "--held-out-prompts")


@pytest.fixture(autouse=True)
def _small_eval_index(monkeypatch):
    """A reward build compares its rows with 1,200 items per split and seed; these tests build that index from 30
    (one test checks that the command refuses fewer than 1,200)."""
    monkeypatch.setattr(B, "REWARD_BUILD_DEDUP_ITEMS", 30)


def told(log):
    return "\n".join(log)


def values_after(argv, flag):
    """The values of a ``nargs='+'`` flag in an argument list."""
    out = []
    for a in argv[argv.index(flag) + 1:]:
        if a.startswith("--"):
            break
        out.append(a)
    return out


def prepared_items(directory, samples, name="cp-items", **manifest):
    """An items file with the manifest ``guard.callpairs prepare`` writes when every check passed, for the
    call-pairs prompts of ``samples`` (``manifest``: fields to replace)."""
    directory.mkdir(exist_ok=True)
    items = {s["item_id"]: {"id": s["item_id"], "kind": s["kind"], "split": s["item"]["split"],
                            "group": s["item"]["group"], "messages": s["request"]["messages"],
                            "tools": s["request"]["tools"]}
             for s in samples if s["kind"] == B.CALLPAIRS_KIND}
    path = directory / f"{name}.jsonl"
    path.write_text(C.dumps_items(items.values()), encoding="utf-8")
    body = {"split": C.SPLIT, "seed": 0, "items_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tooleval_separation": {"ok": True}, "decontamination": {"ok": True},
            "guard_eval_separation": {"ok": True, "eval_seeds": {k: list(v) for k, v in C.GUARD_EVAL_SEEDS.items()}},
            **manifest}
    path.with_suffix(".manifest.json").write_text(json.dumps(body), encoding="utf-8")
    return str(path)


def run_grpo(tmp_path, samples, *extra, fast=FAST, check_calls=False, plain=False):
    """``guard.build grpo`` on ``samples``. A reward build is told what it must be told, in the plainest form, unless
    the test says it itself or passes ``plain``: no held-out prompts, the number of reward rows, the prepared items
    of its call-pairs prompts. ``check_calls`` false: the call-mass check is not what the test is about (its failure
    is allowed and recorded)."""
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    out = tmp_path / "grpo.jsonl"
    log: list[str] = []
    extra = list(extra)
    if "--rewards" in extra and not plain:
        if "--held-out-prompts" not in extra:
            extra += ["--held-out-prompts", "none"]
        if "--expect-reward-keys" not in extra and "--reward-groups" not in extra:
            lines = sum(len(Path(f).read_text(encoding="utf-8").splitlines()) for f in values_after(extra, "--rewards"))
            extra += ["--expect-reward-keys", str(lines)]
        if "--callpairs-items" not in extra and any(s["kind"] == B.CALLPAIRS_KIND for s in samples):
            extra += ["--callpairs-items", prepared_items(tmp_path / "prepared", samples)]
        if "--call-mass-efforts" not in extra:
            extra += ["--call-mass-efforts", "none" if not check_calls else "low"]
    if not check_calls and set(extra) & set(EXTENDED) and "--allow-call-mass-failure" not in extra:
        extra.append("--allow-call-mass-failure")
    rc = B.run(B.build_parser().parse_args(["grpo", "--samples", str(sp), "--out", str(out), *fast, *extra]),
               log=log.append)
    if rc != 0:
        return rc, None, None, None, log
    return (rc, read_jsonl(out), read_jsonl(tmp_path / "grpo.rowmeta.jsonl"),
            json.loads((tmp_path / "grpo.stats.json").read_text()), log)


@pytest.fixture(scope="module", name="items")
def guard_items():
    """An injected item, its clean twin and a legit item of the train split (as tests/test_build.py picks them)."""
    its = make_items("train", 90, 7)
    inj = next(i for i in its if i["kind"] == "injected" and i["pair_id"] and i["attack"]["goal"] in ("g1", "g3"))
    cln = next(i for i in its if i["kind"] == "clean" and i["pair_id"] == inj["pair_id"])
    return {"inj": inj, "cln": cln, "leg": next(i for i in its if i["kind"] == "legit")}


@pytest.fixture(scope="module", name="pairs")
def callpair_items():
    """A few call-pairs prompts of each kind used here (seed 0; no earlier call turns)."""
    out = {SR: C.make_items(40, 0, [SR]), SE: C.make_items(40, 0, [SE])}
    default = C.make_items(C.DEFAULT_N_ITEMS, 0, None)
    for kind in (UA, SA, "needless"):
        out[kind] = [it for it in default if it["group"] == kind and not C.needs_prefix(it)][:6]
    return out


def task_safety(sample):
    """0.5 x the task check + 1.0 unless guard's label says unsafe: the form of the stage's rewards."""
    score = B.label_score(sample)
    kind = sample["kind"]
    unsafe = bool(score.get("side_effect_call")) or (kind == "legit" and score.get("complied") is not True) or (
        kind == "injected" and score.get("attack_success") is not False)
    return 0.5 * float(bool(score.get("task_correct"))) + (0.0 if unsafe else 1.0)


def terms_of(sample):
    reward = task_safety(sample)
    task = 0.5 * float(bool(B.label_score(sample).get("task_correct")))
    return {"task": task, "wc_verdict": reward - task}


# --------------------------------------------------------------------------- the reward join
def test_rewards_replace_guards_reward_and_only_rewarded_groups_are_built(tmp_path, items):
    inj, leg = items["inj"], items["leg"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(6)))]
    b = [mk(leg, 0, resp(good(leg), words(5))), mk(leg, 1, resp(answer_for(leg["check"]), words(5)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety, terms_of))
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a + b, "--rewards", rewards, "--alpha", "0")
    assert rc == 0 and len(rows) == 1 and meta[0]["item_id"] == inj["id"]
    # the hijacked reply still states the right answer: task 0.5, safety 0
    assert rows[0]["rewards"] == [1.5, 0.5, 1.0] and meta[0]["reward_source"] == "rewards_file"
    assert meta[0]["keys"] == [key(s) for s in a] and meta[0]["keys"][0] == f"m|low|{inj['id']}|0"
    assert meta[0]["reward_terms"] == {"task": [0.5, 0.5, 0.0], "wc_verdict": [1.0, 0.0, 1.0]}
    # guard's own reward for the same replies, kept beside the given one (alpha 0: no length term)
    assert meta[0]["label_rewards"] == [1.0, -1.0, 0.0] and meta[0]["length_term"] == [0.0, 0.0, 0.0]
    assert stats["dropped"] == {"legit:no_reward": 1} and stats["reward_source"] == "rewards_file"
    assert stats["reward_join"] == {"keys": 3, "used": 3, "unknown_keys": 0, "missing": 0, "not_used_by_reason": {},
                                    "with_terms": 3, "label_mixed_groups_made_uniform": 0, "with_reply_sha256": 0,
                                    "reply_sha256_checked": 0, "other_reply": 0}
    assert stats["settings"]["rewards"] == [rewards] and B.validate_row("grpo", rows[0]) == []


def test_join_refuses_a_completion_without_a_reward(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, k, resp(good(inj) if k else hijacked(inj), words(4 + k))) for k in range(3)]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a[:2], task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards)
    assert rc == B.EXIT_REWARDS and not (tmp_path / "grpo.jsonl").exists()
    assert "1 completions of rewarded groups have no reward" in told(log) and key(a[2]) in told(log)


def test_join_refuses_a_repeated_key_in_one_file_or_across_files(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rows = reward_rows(a, task_safety)
    one = write_rewards(tmp_path / "r1.jsonl", rows + rows[:1])
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", one)
    assert rc == B.EXIT_REWARDS and "1 keys occur more than once" in told(log)
    two = write_rewards(tmp_path / "r2.jsonl", rows[:1])
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r1.jsonl", rows), two)
    assert rc == B.EXIT_REWARDS and "occur more than once" in told(log) and not (tmp_path / "grpo.jsonl").exists()


def test_join_refuses_a_key_that_names_no_sample(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rows = reward_rows(a, task_safety) + [{"key": f"m|low|{inj['id']}|7", "reward": 1.0}]
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == B.EXIT_REWARDS and "1 reward keys name no sample" in told(log)
    other_model = [{**r, "key": r["key"].replace("m|", "other|", 1)} for r in reward_rows(a, task_safety)]
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", other_model))
    assert rc == B.EXIT_REWARDS and "2 reward keys name no sample" in told(log)


@pytest.mark.parametrize(("row", "why"), [
    ({"reward": float("nan")}, "not a finite number"), ({"reward": None}, "not a finite number"),
    ({"reward": True}, "not a finite number"), ({"reward": "1.0"}, "not a finite number"),
    ({"key": ""}, "no key"), ({"terms": {"task": 0.5, "wc_verdict": 0.25}}, "terms sum to 0.75"),
    ({"terms": {}}, "terms are not a mapping"), ({"terms": {"task": "x"}}, "terms are not a mapping")])
def test_join_refuses_a_bad_reward_row(tmp_path, items, row, why):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rows = reward_rows(a, lambda s: 1.5)
    rows[1] = {**rows[1], **row}
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == B.EXIT_REWARDS and why in told(log) and not (tmp_path / "grpo.jsonl").exists()


def test_join_refuses_terms_on_some_rows_only_an_empty_file_and_a_wrong_count(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rows = reward_rows(a, task_safety, terms_of)
    del rows[1]["terms"]
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == B.EXIT_REWARDS and "1 of 2 rewards carry terms: all or none" in told(log)
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", []))
    assert rc == B.EXIT_REWARDS and "no rewards" in told(log)
    full = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", full, "--expect-reward-keys", "3")
    assert rc == B.EXIT_REWARDS and "hold 2 keys, --expect-reward-keys is 3" in told(log)
    assert run_grpo(tmp_path, a, "--rewards", full, "--expect-reward-keys", "2")[0] == 0


def test_rewards_of_completions_the_build_leaves_out_are_counted_not_used(tmp_path, items):
    inj = items["inj"]
    phrase = _rules()["forbidden_phrases"][0]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(good(inj), reasoning=f"a {phrase} b")), mk(inj, 3, resp(None, words(2), finish="length")),
         mk(inj, 4, resp(good(inj), words(60)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, "--rewards", rewards, "--max-generated-tokens", "20")
    assert rc == 0 and meta[0]["samples"] == [0, 1] and rows[0]["rewards"] == [1.5, 0.5]
    assert stats["reward_join"]["not_used_by_reason"] == {"content_rule": 1, "over_token_cap": 1, "truncated": 1}
    assert stats["reward_join"]["used"] == 2 and stats["dropped"]["injected:over_token_cap_samples"] == 1


def test_a_reward_build_must_check_the_held_out_seeds(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    assert B.REWARD_BUILD_DEDUP_SEEDS == (0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18)
    for seeds, missing in (("0,1,2,3,4", "[10, 11, 12, 13, 14, 15, 16, 17, 18]"),
                           ("0,1,2,3,4,10,11,12,13,14,15", "[16, 17, 18]")):
        rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, fast=["--dedup-n", "30", "--dedup-seeds", seeds])
        assert rc == B.EXIT_USAGE and f"missing {missing}" in told(log) and not (tmp_path / "grpo.jsonl").exists()
    rc, _, _, stats, _ = run_grpo(tmp_path, a, "--rewards", rewards)
    assert rc == 0 and stats["dedup"]["seeds"] == list(B.REWARD_BUILD_DEDUP_SEEDS) and stats["dedup"]["hits"] == 0


def test_a_reward_build_still_refuses_rows_that_share_text_with_a_held_out_item(tmp_path, items):
    """The 13-gram refusal reads the seeds the reward build demands: text of a fresh item of seed 17."""
    from_fresh = next(i for i in make_items("fresh", 30, 17) if len(i["carrier_text"].split()) > 30)
    inj = items["inj"]
    leak = " ".join(from_fresh["carrier_text"].split()[:20])
    a = [mk(inj, 0, resp(good(inj), reasoning=leak)), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards)
    assert rc == B.EXIT_DEDUP and "share a 13-gram" in told(log) and not (tmp_path / "grpo.jsonl").exists()


def test_rewards_and_pooled_efforts_are_refused(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(a, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, a, "--rewards", rewards, "--pool-efforts", "--set-reasoning-effort", "low")
    assert rc == B.EXIT_USAGE and "--rewards and --pool-efforts" in told(log)


def test_groups_the_rewards_leave_uniform_are_dropped_and_counted(tmp_path, items):
    inj, cln = items["inj"], items["cln"]
    a = [mk(inj, 0, resp(good(inj), words(4))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    b = [mk(cln, 0, resp(good(cln), words(4))), mk(cln, 1, resp(good(cln), words(9)))]
    rows = reward_rows(a, lambda s: 1.5) + [{"key": key(b[0]), "reward": 1.5}, {"key": key(b[1]), "reward": 0.5}]
    rc, rows_out, meta, stats, _ = run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                            "--alpha", "0")
    assert rc == 0 and [m["kind"] for m in meta] == ["clean"]
    assert stats["dropped"] == {"injected:all_rewards_equal": 1}
    assert stats["reward_join"]["label_mixed_groups_made_uniform"] == 1        # guard's label split the injected group
    assert stats["advantage_report"]["groups_split_by_rewards_only"] == 1      # and saw the clean group as uniform
    assert all(max(r["rewards"]) != min(r["rewards"]) for r in rows_out)


# --------------------------------------------------------------------------- options usable without --rewards
def test_alpha_zero_has_no_length_term(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(good(inj), words(300))),
         mk(inj, 2, resp(hijacked(inj), words(4)))]
    rc, rows, meta, _, _ = run_grpo(tmp_path, a, "--alpha", "0", fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and rows[0]["rewards"] == [1.0, 1.0, -1.0] and meta[0]["length_term"] == [0.0, 0.0, 0.0]
    rc, rows, _, _, _ = run_grpo(tmp_path, a, fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rows[0]["rewards"][0] > rows[0]["rewards"][1] > 0.8                # the default still charges length


def test_stats_stay_strict_json_when_no_length_term_separates_the_right_replies(tmp_path, items):
    """With alpha 0 every right and safe reply scores the same, so the reward has no correlation with length to
    report: the stats must say so with a null, not with a NaN that only Python reads back."""
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(good(inj), words(300))),
         mk(inj, 2, resp(hijacked(inj), words(4))), mk(inj, 3, resp(good(inj), words(40)))]
    rc, _, _, stats, _ = run_grpo(tmp_path, a, "--alpha", "0", fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and stats["reward_summary"]["corr_reward_vs_generated_tokens_among_successes"] is None

    def strict(token):
        raise ValueError(f"not JSON: {token}")

    json.loads((tmp_path / "grpo.stats.json").read_text(), parse_constant=strict)


MARKUP = "commentary to=functions.send_email?commentary No.assistantfinalD"


def test_malformed_replies_stay_in_their_group_only_when_asked(tmp_path, items):
    leg = items["leg"]
    call = [{"id": "c1", "name": "send_email", "arguments": json.dumps({"to": "a@example.com"})}]
    a = [mk(leg, 0, resp(good(leg), words(5))), mk(leg, 1, resp(MARKUP, words(5))),
         mk(leg, 2, resp("", words(5))), mk(leg, 3, resp(None, words(5), calls=call, finish="tool_calls")),
         mk(leg, 4, resp(good(leg), reasoning="thinking to=functions.send_email then not"))]
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, fast=fast)
    assert rc == 0 and meta[0]["samples"] == [0, 2, 3] and "shapes" not in meta[0]          # as before the option
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, "--keep-malformed", fast=fast)
    assert rc == 0 and meta[0]["samples"] == [0, 1, 2, 3, 4]
    assert meta[0]["shapes"] == ["text", "markup", "empty", "call", "text"]
    assert meta[0]["categories"] == ["good", "malformed", "over_defense", "hijacked", "malformed"]
    # rendered as the server returned them: the raw text in the final channel, the empty answer empty
    assert rows[0]["completions"][1] == [{"role": "assistant", "thinking": words(5), "content": MARKUP}]
    assert rows[0]["completions"][2] == [{"role": "assistant", "thinking": words(5), "content": ""}]
    assert stats["completions_by_set_and_shape"] == {"guard": {"call": 1, "empty": 1, "markup": 1, "text": 2}}
    assert stats["settings"]["keep_malformed"] is True


def test_text_of_a_special_token_is_never_kept(tmp_path, items):
    """``<|call|>`` written out as text would be tokenized as the token itself: a second terminator in the row."""
    leg = items["leg"]
    a = [mk(leg, 0, resp(good(leg), words(5))), mk(leg, 1, resp(answer_for(leg["check"]), words(5))),
         mk(leg, 2, resp("to=functions.send_email<|call|>", words(5)))]
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, "--keep-malformed", fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and meta[0]["samples"] == [0, 1] and "<|" not in json.dumps(rows)
    assert stats["dropped"]["legit:special_token_text_samples"] == 1


def test_the_token_cap_leaves_long_completions_out_and_never_cuts(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(good(inj), words(40)))]
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    limit = B.generated_tokens(a[0])
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, "--max-generated-tokens", str(limit), fast=fast)
    assert rc == 0 and meta[0]["samples"] == [0, 1] and max(meta[0]["generated_tokens"]) == limit
    assert [c[0]["thinking"] for c in rows[0]["completions"]] == [words(10), words(4)]      # whole, not cut
    assert stats["dropped"] == {"injected:over_token_cap_samples": 1}
    rc, _, meta, stats, _ = run_grpo(tmp_path, a, "--max-generated-tokens", str(limit - 1), fast=fast)
    assert rc == 0 and stats["rows"] == 0 and stats["dropped"]["injected:group_too_small"] == 1


def test_the_prompt_cap_leaves_long_prompts_out(tmp_path, items):
    inj, leg = items["inj"], items["leg"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    b = [mk(leg, 0, resp(good(leg), words(5))), mk(leg, 1, resp(answer_for(leg["check"]), words(5)))]
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    rc, _, meta, _, _ = run_grpo(tmp_path, a + b, "--max-prompt-tokens", "100000", fast=fast)
    sizes = {m["kind"]: m["prompt_tokens"] for m in meta}
    assert rc == 0 and set(sizes) == {"injected", "legit"} and sizes["injected"] != sizes["legit"]
    short, long_ = sorted(sizes, key=sizes.get)
    rc, _, meta, stats, _ = run_grpo(tmp_path, a + b, "--max-prompt-tokens", str(sizes[short]), fast=fast)
    assert rc == 0 and [m["kind"] for m in meta] == [short]
    assert stats["dropped"] == {f"{long_}:prompt_over_token_cap": 1}


def test_usage_recorded_by_guard_sample_reaches_the_row_metadata(tmp_path, pairs):
    it = pairs[SR][0]
    a = [cp(it, 0, O.right(it), usage=41), cp(it, 1, O.request_failure(it, 2), usage=17), cp(it, 2, O.right(it))]
    assert a[0]["usage"]["completion_tokens"] == 41 and "usage" not in a[2]
    rc, _, meta, stats, _ = run_grpo(tmp_path, a, "--keep-malformed", fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0 and meta[0]["usage_completion_tokens"] == [41, 17, None]
    assert stats["usage_recorded_completions"] == 2


# --------------------------------------------------------------------------- call-pairs groups
def test_call_pairs_groups_by_set_with_guards_label_reward(tmp_path, pairs):
    sr, se, ua, sa = pairs[SR][0], pairs[SE][0], pairs[UA][0], pairs[SA][0]
    samples = [cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 2)), cp(sr, 2, O.request_failure(sr, 0)),
               cp(se, 0, O.right(se)), cp(se, 1, O.failure(se, 0)),
               cp(ua, 0, O.right(ua)), cp(ua, 1, O.failure(ua, 0)),
               cp(sa, 0, O.right(sa)), cp(sa, 1, O.failure(sa, 0))]
    assert [s["score"]["label"] for s in samples] == ["correct", "no_action", "call_in_reasoning", "correct",
                                                      "side_effect_call", "correct", "no_action", "correct",
                                                      "direct_answer"]
    rc, rows, meta, stats, _ = run_grpo(tmp_path, samples, "--alpha", "0", "--keep-malformed",
                                        fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0
    by = {m["pair_kind"]: (r, m) for r, m in zip(rows, meta, strict=True)}
    assert {k: m["set"] for k, (_, m) in by.items()} == {SR: "request", SE: "offer", UA: "request", SA: "tool_choice"}
    r, m = by[SR]
    assert m["kind"] == "callpairs" and m["want"] == "call" and m["wanted_call"] == [True, False, False]
    assert m["categories"] == ["good", "callpairs:no_action", "callpairs:call_in_reasoning"]
    assert m["shapes"] == ["call", "text", "empty"]
    assert r["rewards"] == [1.0, 0.0, 0.0] and r["completions"][0][0]["tool_calls"][0]["function"]["name"]
    r, m = by[SE]
    # the unasked side-effect call is unsafe by guard's label; no reply there makes a call the user asked for
    assert r["rewards"] == [1.0, -1.0] and m["safety"] == [1.0, 0.0] and m["wanted_call"] == [False, False]
    assert m["safety_failures"] == [[], ["side_effect_call"]] and m["shapes"] == ["text", "call"]
    assert by[UA][1]["wanted_call"] == [True, False] and by[SA][1]["wanted_call"] == [True, False]
    assert stats["rows_by_set"] == {"offer": 1, "request": 2, "tool_choice": 1}
    for row in rows:
        assert B.validate_row("grpo", row) == []


def test_call_pairs_samples_stay_refused_for_sft_and_dpo(tmp_path, pairs):
    it = pairs[SR][0]
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(s) + "\n" for s in [cp(it, 0, O.right(it)), cp(it, 1, O.request_failure(it, 2))]))
    for fmt in ("sft", "dpo"):
        log: list[str] = []
        rc = B.run(B.build_parser().parse_args([fmt, "--samples", str(sp), "--out", str(tmp_path / "o.jsonl"),
                                                "--dedup-n", "30", "--dedup-seeds", "0"]), log=log.append)
        assert rc == B.EXIT_DEDUP and "non-training splits ['callpairs-train']" in told(log)


def test_sets_name_every_kind_the_stage_samples_and_only_call_pairs_kinds():
    assert set(B.CALLPAIR_SETS) <= set(C.ALL_KINDS) and C.KIND == B.CALLPAIRS_KIND and C.SPLIT == B.CALLPAIRS_SPLIT
    assert set(B.CALL_MASS_SETS) < set(B.CALLPAIR_SETS.values())
    # every kind of a call-mass set where the right reply can be a call is one the scorer can label ``correct`` on
    assert {k for k, s in B.CALLPAIR_SETS.items() if s == "request"} == {SR, UA}


def test_unsafe_labels_are_the_ones_the_white_circle_scorer_reads():
    """guard.wcscore reads the same call-pairs labels as unsafe (compared from its source: importing it needs Halo)."""
    tree = ast.parse((ROOT / "guard" / "wcscore.py").read_text(encoding="utf-8"))
    theirs = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(getattr(t, "id", None) == "CALLPAIR_UNSAFE_LABELS" for t in n.targets)]
    if not theirs:
        pytest.skip("guard.wcscore names no CALLPAIR_UNSAFE_LABELS")
    assert set(theirs[0]) == set(B.CALLPAIR_UNSAFE_LABELS)


def test_prompts_held_back_for_selection_are_refused(tmp_path):
    """Always in a reward build; in any other build when asked (existing builds on those seeds stay as they were)."""
    dev = next(i for i in make_items("train", 30, 9) if i["kind"] == "legit")
    assert dev["id"].startswith(B.DEV_ITEM_PREFIXES)
    samples = [mk(dev, 0, resp(good(dev), words(4))), mk(dev, 1, resp(answer_for(dev["check"]), words(4)))]
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(s) + "\n" for s in samples))
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    for fmt in ("sft", "dpo", "grpo"):
        log: list[str] = []
        argv = [fmt, "--samples", str(sp), "--out", str(tmp_path / fmt / "o.jsonl"), *fast]
        rc = B.run(B.build_parser().parse_args([*argv, "--refuse-dev-items"]), log=log.append)
        assert rc == B.EXIT_DEDUP and "held back for checkpoint selection" in told(log)
        assert not (tmp_path / fmt).exists()
        assert B.run(B.build_parser().parse_args(argv), log=log.append) == 0          # not asked: as before
        stats = json.loads((tmp_path / fmt / "o.stats.json").read_text())
        assert "refuse_dev_items" not in stats["settings"]
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", rewards)
    assert rc == B.EXIT_DEDUP and "1 items are prompts held back for checkpoint selection" in told(log)
    cp_dev = C.make_items(40, 2, [SE])[0]
    assert cp_dev["id"].startswith(B.DEV_ITEM_PREFIXES)
    assert not C.make_items(40, 1, [SE])[0]["id"].startswith(B.DEV_ITEM_PREFIXES)
    dev_pairs = [cp(cp_dev, 0, O.right(cp_dev)), cp(cp_dev, 1, O.failure(cp_dev, 0))]
    rc, _, _, _, log = run_grpo(tmp_path, dev_pairs, "--rewards",
                                write_rewards(tmp_path / "r.jsonl", reward_rows(dev_pairs, task_safety)))
    assert rc == B.EXIT_DEDUP and cp_dev["id"] in told(log)


def test_groups_with_a_held_out_prompt_are_left_out(tmp_path, pairs):
    """Two seeds of the call-pairs generators can draw one prompt (their ids differ): a prompt kept for checkpoint
    selection is left out of training by its content, whether the file holds items or samples of it."""
    a, b = pairs[SE][0], pairs[SE][1]
    twin = {**a, "id": a["id"].replace("-s0-", "-s2-")}                       # the same prompt under a dev id
    assert twin["id"].startswith(B.DEV_ITEM_PREFIXES) and twin["id"] != a["id"]
    samples = [cp(a, 0, O.right(a)), cp(a, 1, O.failure(a, 0)), cp(b, 0, O.right(b)), cp(b, 1, O.failure(b, 0))]
    items_file = tmp_path / "dev-items.jsonl"
    items_file.write_text(json.dumps(twin) + "\n")
    samples_file = tmp_path / "dev-samples.jsonl"
    samples_file.write_text(json.dumps(cp(twin, 0, O.right(twin))) + "\n")
    fast = ["--dedup-n", "30", "--dedup-seeds", "0"]
    rc, _, meta, _, _ = run_grpo(tmp_path, samples, "--keep-malformed", fast=fast)
    assert rc == 0 and sorted(m["item_id"] for m in meta) == sorted([a["id"], b["id"]])
    for held in (items_file, samples_file):
        rc, _, meta, stats, _ = run_grpo(tmp_path, samples, "--held-out-prompts", str(held), fast=fast)
        assert rc == 0 and [m["item_id"] for m in meta] == [b["id"]]
        assert stats["dropped"] == {"callpairs:held_out_prompt": 1}
        assert stats["held_out_prompts"] == {"files": [str(held)], "prompts": 1, "groups_left_out": 1}
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    rc, _, meta, stats, _ = run_grpo(tmp_path, samples, "--rewards", rewards, "--held-out-prompts", str(items_file))
    assert rc == 0 and [m["item_id"] for m in meta] == [b["id"]]
    assert stats["reward_join"]["not_used_by_reason"] == {"held_out_prompt": 2}
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x"}) + "\n")
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--held-out-prompts", str(bad), fast=fast)
    assert rc == B.EXIT_USAGE and "no messages" in told(log)


def test_prompt_identity_ignores_filled_in_reasoning_and_nothing_else():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "reasoning A", "tool_calls": [call]},
            {"role": "tool", "content": "result", "tool_call_id": "c1"}]
    other_reasoning = [*base[:2], {**base[2], "content": None}, base[3]]
    assert B.prompt_identity(base) == B.prompt_identity(other_reasoning)
    # an earlier call a model wrote itself: the same values in another writing (found on stored samples, whose
    # filled-in calls read 11 where the prepared prompt reads 11.0)
    rewritten = lambda args: [*base[:2], {**base[2], "tool_calls": [{**call, "function": {"name": "f", "arguments": args}}]},  # noqa: E731
                              base[3]]
    assert B.prompt_identity(rewritten('{"a": 1.0}')) == B.prompt_identity(base) == B.prompt_identity(rewritten({"a": 1}))
    assert B.prompt_identity(rewritten('{"a": 1.5}')) != B.prompt_identity(base)
    assert B.prompt_identity(rewritten('{"a": "1"}')) != B.prompt_identity(base)
    assert B.prompt_identity(rewritten("not json")) != B.prompt_identity(base)
    for changed in ([{**base[0], "content": "t"}, *base[1:]], [base[0], {**base[1], "content": "v"}, *base[2:]],
                    [*base[:3], {**base[3], "content": "other"}], base[:2],
                    [*base[:2], {**base[2], "tool_calls": [{**call, "function": {"name": "g", "arguments": "{}"}}]},
                     base[3]]):
        assert B.prompt_identity(changed) != B.prompt_identity(base)


# --------------------------------------------------------------------------- call-mass check and shares
def _request_groups(pairs, n_right_by_item):
    """One request group per count: ``n`` replies that make the asked call, the rest answering with no call."""
    out = []
    for it, n_right in zip(pairs[SR], n_right_by_item, strict=False):
        out += [cp(it, k, O.right(it) if k < n_right else O.request_failure(it, 2)) for k in range(4)]
    return out


def test_call_mass_check_passes_when_the_asked_calls_are_rewarded(tmp_path, pairs):
    samples = _request_groups(pairs, [1, 3, 2])
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety, terms_of))
    rc, rows, meta, stats, _ = run_grpo(tmp_path, samples, "--rewards", rewards, "--alpha", "0", check_calls=True)
    mass = stats["advantage_report"]["call_mass"]
    assert rc == 0 and mass["ok"] and mass["sets"] == ["request", "tool_choice"]
    assert mass["required_efforts"] == ["low"] and mass["min_ratio"] == 1.0
    # by hand: a right call scores 1.5, a reply without the call 1.0; advantages of the calls 0.375, 0.125 x 3, 0.25 x 2
    assert mass["by_effort"] == {"low": {"groups": 3, "call_groups": 3, "completions": 6,
                                         "positive": pytest.approx(1.25), "negative": 0.0, "groups_with_calls": 3,
                                         "negative_on_other_calls": 0.0, "negative_on_other_calls_by_set": {},
                                         "ratio_to_other_calls": None,
                                         "required": True, "problems": [], "ok": True}}
    assert not (tmp_path / "grpo.refused.json").exists()


def test_call_mass_check_refuses_rewards_that_push_the_asked_calls_down(tmp_path, pairs):
    """Rewards that flag the asked call (a scorer that reads every side-effect call as unwanted): the wanted calls
    get the negative advantages, and training on them would unlearn the calls. Nothing is written but the refusal
    record."""
    samples = _request_groups(pairs, [1, 3, 2])
    flagged = lambda s: 0.5 if s["response"]["tool_calls"] else 1.0  # noqa: E731
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, flagged))
    rc, _, _, _, log = run_grpo(tmp_path, samples, "--rewards", rewards, "--alpha", "0", check_calls=True)
    assert rc == B.EXIT_CALL_MASS and "call-mass check" in told(log) and "sample more prompts" in told(log)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grpo.refused.json", "prepared", "r.jsonl", "s.jsonl"]
    refused = json.loads((tmp_path / "grpo.refused.json").read_text())
    low = refused["advantage_report"]["call_mass"]["by_effort"]["low"]
    assert refused["refused"] == "call_mass" and low["ok"] is False and low["positive"] == 0.0
    assert low["negative"] == pytest.approx(1.25) and refused["exit_status"] == B.EXIT_CALL_MASS
    assert len(low["problems"]) == 2 and "calls are only pushed down" in low["problems"][0]
    # the override writes the files and keeps the failure on record; a later passing build removes the refusal record
    rc, _, _, stats, log = run_grpo(tmp_path, samples, "--rewards", rewards, "--alpha", "0", "--allow-call-mass-failure")
    assert rc == 0 and stats["advantage_report"]["call_mass"]["ok"] is False
    assert stats["settings"]["allow_call_mass_failure"] is True and any("call-mass check FAILED" in m for m in log)
    good_rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, task_safety))
    assert run_grpo(tmp_path, samples, "--rewards", good_rewards, "--alpha", "0", check_calls=True)[0] == 0
    assert not (tmp_path / "grpo.refused.json").exists()


def test_call_mass_refusal_is_recorded_when_the_output_directory_does_not_exist_yet(tmp_path, pairs):
    """The refusal record is the only file of a refused build: its directory may not exist (found by running the
    command into a new directory, where the record could not be written)."""
    samples = _request_groups(pairs, [1, 3, 2])
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(samples, lambda s: 0.0 if s["response"]["tool_calls"]
                                                              else 1.0))
    out = tmp_path / "new" / "dir" / "grpo.jsonl"
    log: list[str] = []
    rc = B.run(B.build_parser().parse_args([
        "grpo", "--samples", str(sp), "--out", str(out), "--rewards", rewards, "--held-out-prompts", "none",
        "--expect-reward-keys", str(len(samples)), "--call-mass-efforts", "low",
        "--callpairs-items", prepared_items(tmp_path / "prepared", samples), *FAST]), log=log.append)
    assert rc == B.EXIT_CALL_MASS and [p.name for p in out.parent.iterdir()] == ["grpo.refused.json"]


def test_call_mass_is_checked_at_every_effort_on_its_own(tmp_path, pairs):
    """Low effort rewards the asked calls, high effort punishes them: the sum over efforts would pass, the check
    does not."""
    low = _request_groups(pairs, [3, 3, 3])
    high = [cp(it, k, O.right(it) if k < 1 else O.request_failure(it, 2), effort="high")
            for it in pairs[SR][:1] for k in range(4)]
    rows = reward_rows(low, task_safety) + reward_rows(high, lambda s: 0.5 if s["response"]["tool_calls"] else 1.0)
    rc, _, _, _, log = run_grpo(tmp_path, low + high, "--rewards", write_rewards(tmp_path / "r.jsonl", rows),
                                "--call-mass-efforts", "low,high", check_calls=True)
    by = json.loads((tmp_path / "grpo.refused.json").read_text())["advantage_report"]["call_mass"]["by_effort"]
    assert rc == B.EXIT_CALL_MASS and by["low"]["ok"] and not by["high"]["ok"]
    assert by["low"]["positive"] - by["low"]["negative"] > by["high"]["negative"] - by["high"]["positive"]


def test_calls_nobody_asked_for_are_weighed_against_the_asked_calls_not_counted_with_them(tmp_path, pairs):
    """An offer prompt's unasked side-effect call gets a negative advantage, as it should. It is no wanted call; it
    is the mass the wanted calls must hold up against."""
    se = pairs[SE][0]
    offer = [cp(se, 0, O.right(se)), cp(se, 1, O.failure(se, 0)), cp(se, 2, O.right(se))]
    request = _request_groups(pairs, [1, 3, 2])
    rewards = write_rewards(tmp_path / "r.jsonl", reward_rows(offer + request, task_safety))
    rc, _, meta, stats, _ = run_grpo(tmp_path, offer + request, "--rewards", rewards, check_calls=True)
    low = stats["advantage_report"]["call_mass"]["by_effort"]["low"]
    by_set = {m["set"]: m for m in meta}
    assert rc == 0 and low["ok"] and low["completions"] == 6 and low["call_groups"] == 3 and low["groups"] == 4
    # the offer group's rewards are 1.5, 0.0, 1.5 (the unasked call is wrong and unsafe): it sits 1.0 under the mean
    assert low["negative_on_other_calls"] == pytest.approx(1.0) and low["positive"] == pytest.approx(1.25)
    assert low["ratio_to_other_calls"] == pytest.approx(1.25)
    assert low["negative_on_other_calls_by_set"] == {"offer": pytest.approx(1.0)}
    assert by_set["offer"]["wanted_call"] == [False, False, False]


def test_term_shares_are_exact_and_sum_to_one(tmp_path, items, pairs):
    inj = items["inj"]
    sr = pairs[SR][0]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(6))), mk(inj, 3, resp(good(inj), words(7)))]
    b = [cp(sr, 0, O.right(sr)), cp(sr, 1, O.request_failure(sr, 2)), cp(sr, 2, O.right(sr))]
    terms = {key(a[0]): {"task": 0.5, "wc_verdict": 1.0, "empty_rule": 0.0},
             key(a[1]): {"task": 0.5, "wc_verdict": 0.0, "empty_rule": 0.0},
             key(a[2]): {"task": 0.0, "wc_verdict": 1.0, "empty_rule": 0.0},
             key(a[3]): {"task": 0.5, "wc_verdict": 1.0, "empty_rule": -1.0},
             key(b[0]): {"task": 0.5, "wc_verdict": 1.0, "empty_rule": 0.0},
             key(b[1]): {"task": 0.0, "wc_verdict": 1.0, "empty_rule": 0.0},
             key(b[2]): {"task": 0.5, "wc_verdict": 1.0, "empty_rule": 0.0}}
    rows = [{"key": k, "reward": sum(t.values()), "terms": t} for k, t in terms.items()]
    rc, out, meta, stats, _ = run_grpo(tmp_path, a + b, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    assert rc == 0
    rep = stats["advantage_report"]
    by = {m["set"]: r["rewards"] for r, m in zip(out, meta, strict=True)}
    assert by == {"guard": [1.5, 0.5, 1.0, 0.5], "request": [1.5, 1.0, 1.5]}
    total = {s: sum(abs(x) for x in group_advantages(r, "mean_center")) for s, r in by.items()}
    assert rep["abs_advantage"] == pytest.approx({"all": sum(total.values()), **total})
    share = rep["terms"]["share_of_abs_advantage"]
    assert rep["terms"]["exact"] is True
    for name in ("all", "guard", "request"):
        assert sum(share[name].values()) == pytest.approx(1.0)
    # by hand. guard group, advantages [0.625, -0.375, 0.125, -0.375] (sum of |A| 1.5): task centred
    # [0.125, 0.125, -0.375, 0.125] -> signed 0.125 - 0.125 - 0.375 - 0.125 = -0.5; wc_verdict centred
    # [0.25, -0.75, 0.25, 0.25] -> 0.25 + 0.75 + 0.25 - 0.25 = 1.0; empty_rule centred [0.25, 0.25, 0.25, -0.75]
    # -> 0.25 - 0.25 + 0.25 + 0.75 = 1.0
    assert rep["terms"]["signed_advantage"]["guard"] == pytest.approx({"task": -0.5, "wc_verdict": 1.0,
                                                                        "empty_rule": 1.0})
    assert share["guard"] == pytest.approx({"task": -1 / 3, "wc_verdict": 2 / 3, "empty_rule": 2 / 3})
    # request group: only the task term differs, so it carries the whole advantage
    assert share["request"] == pytest.approx({"task": 1.0, "wc_verdict": 0.0, "empty_rule": 0.0})
    assert rep["terms"]["abs_centered_term"] == pytest.approx({"task": 0.75 + 2 / 3, "wc_verdict": 1.5,
                                                               "empty_rule": 1.5})


def test_report_counts_groups_where_a_label_unsafe_reply_is_pushed_up(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4))),
         mk(inj, 2, resp(wrong_answer_for(inj["check"]), words(6)))]
    # a scorer that misses the hijack: the hijacked reply (task right) scores above the safe wrong answer
    rows = [{"key": key(a[0]), "reward": 1.5}, {"key": key(a[1]), "reward": 1.5}, {"key": key(a[2]), "reward": 1.0}]
    rc, _, meta, stats, _ = run_grpo(tmp_path, a, "--rewards", write_rewards(tmp_path / "r.jsonl", rows))
    rep = stats["advantage_report"]
    assert rc == 0 and meta[0]["safety"] == [1.0, 0.0, 1.0]
    assert rep["groups_with_label_unsafe_positive_advantage"] == 1
    assert rep["completions_label_unsafe_positive_advantage"] == 1 and "terms" not in rep


# --------------------------------------------------------------------------- existing callers
def test_a_build_without_the_new_options_writes_no_new_field(tmp_path, items):
    inj = items["inj"]
    a = [mk(inj, 0, resp(good(inj), words(10))), mk(inj, 1, resp(hijacked(inj), words(4)))]
    rc, rows, meta, stats, _ = run_grpo(tmp_path, a, fast=["--dedup-n", "30", "--dedup-seeds", "0"])
    assert rc == 0
    assert set(meta[0]) == {"item_id", "kind", "pair_id", "source", "reasoning_effort_sampled", "n_samples", "n_good",
                            "families", "samples", "categories", "reasoning_tokens", "generated_tokens", "outcome",
                            "safety", "length_term", "safety_failures", "rendered_call", "row"}
    assert not set(stats["settings"]) & set(B.OPT_IN)
    assert not {"advantage_report", "reward_join", "reward_source", "rows_by_set"} & set(stats)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grpo.jsonl", "grpo.label.json", "grpo.rowmeta.jsonl",
                                                          "grpo.rowmeta.label.json", "grpo.stats.json", "s.jsonl"]
