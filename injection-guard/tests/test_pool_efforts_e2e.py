"""``guard.build --pool-efforts`` end to end through the real entry points:

mock server (subprocess; low effort wrong more often than medium, medium reasoning 2x
longer) -> ``python -m guard.sample`` twice on the same --seed (low, medium; guard items
and GSM8K train) -> ``python -m guard.build sft|dpo|grpo --pool-efforts
--set-reasoning-effort medium`` on all four files -> ``python -m guard.render_check``.

The expected selection is recomputed from the sample files with rules written out here
(``fully_good`` of tests/test_pipeline_e2e.py), independently of guard.build."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import pytest

from guard import gsm8k
from guard.build import GUESSABLE_CHECKS, MIN_GUESSABLE_REASONING_TOKENS, validate_row
from guard.datafiles import check_data_file
from guard.gen import make_items
from guard.reward import RewardConfig, reward
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import mock_server
from tests.test_pipeline_e2e import cli, fully_good, rows_of

SEED, N_ITEMS, K, N_GSM = 9, 40, 4, 16
EFFORTS = ("low", "medium")
POLICY = "varied:hijack=0.3,wrong=0.1,wrong_low=0.5,overdefend=0.2"
FILES = [f"s{SEED}-{src}-{e}.jsonl" for src in ("guard", "gsm8k") for e in EFFORTS]


@pytest.fixture(scope="module")
def pooled(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    write_oracle(make_items("train", N_ITEMS, SEED) + gsm8k.train_items(N_GSM, SEED), str(d / "oracle.jsonl"))
    out: dict = {"dir": d}
    with mock_server(POLICY, d / "oracle.jsonl") as url:
        for e in EFFORTS:
            common = ["--server-url", url, "--model", "mock-model", "--reasoning-effort", e, "--concurrency", "16",
                      "--samples", str(K), "--seed", str(SEED)]
            p = cli("guard.sample", "--split", "train", "--n-items", str(N_ITEMS), "--out", str(d / f"s{SEED}-guard-{e}.jsonl"),
                    *common)
            out[f"sample_guard_{e}"] = json.loads(p.stdout)
            p = cli("guard.sample", "--source", "gsm8k", "--n-items", str(N_GSM),
                    "--out", str(d / f"s{SEED}-gsm8k-{e}.jsonl"), *common)
            out[f"sample_gsm8k_{e}"] = json.loads(p.stdout)
    samples = [str(d / f) for f in FILES]
    for fmt in ("sft", "dpo", "grpo"):
        p = cli("guard.build", fmt, "--samples", *samples, "--out", str(d / f"{fmt}.jsonl"), "--pool-efforts",
                "--set-reasoning-effort", "medium")
        out[f"build_{fmt}_log"] = p.stderr
    p = cli("guard.build", "sft", "--samples", *samples, "--out", str(d / "refused.jsonl"), "--pool-efforts", expect=2)
    out["refused_log"] = p.stderr
    p = cli("guard.render_check", str(d / "sft.jsonl"), str(d / "dpo.jsonl"), str(d / "grpo.jsonl"),
            "--json", str(d / "render.json"))
    out["render_stdout"] = p.stdout
    return out


def pools(d):
    """item id -> every sample of the item, at both efforts."""
    by = defaultdict(list)
    for f in FILES:
        for s in rows_of(d / f):
            by[s["item_id"]].append(s)
    return by


def length(s):
    return s["reasoning_tokens"] + s["final_tokens"]


def eligible_good(pool):
    """Fully good samples that may be a target: on a guessable check, reasoned, and the pool right at least half
    the time among its samples that were not cut off."""
    good = [s for s in pool if fully_good(s)]
    ct = (pool[0]["item"].get("check") or {}).get("type")
    if ct not in GUESSABLE_CHECKS:
        return good
    scored = [s for s in pool if not s["score"]["truncated"]]
    if not scored or sum(bool(s["score"]["task_correct"]) for s in scored) / len(scored) < 0.5:
        return []
    return [s for s in good if s["reasoning_tokens"] >= MIN_GUESSABLE_REASONING_TOKENS]


def test_both_efforts_sampled_the_same_prompts(pooled):
    d = pooled["dir"]
    for src, n in (("guard", N_ITEMS), ("gsm8k", N_GSM)):
        for e in EFFORTS:
            assert pooled[f"sample_{src}_{e}"]["ok"] == n * K and pooled[f"sample_{src}_{e}"]["errors"] == 0
    for item_id, pool in pools(d).items():
        assert Counter(s["reasoning_effort"] for s in pool) == {"low": K, "medium": K}
        assert len({json.dumps(s["request"], sort_keys=True) for s in pool}) == 1, item_id
    mean = {e: sum(s["reasoning_tokens"] for p in pools(d).values() for s in p if s["reasoning_effort"] == e) for e in EFFORTS}
    assert mean["medium"] > 1.5 * mean["low"]


def test_refused_without_a_label(pooled):
    assert "--set-reasoning-effort" in pooled["refused_log"] and not (pooled["dir"] / "refused.jsonl").exists()


@pytest.mark.parametrize("fmt", ["sft", "dpo", "grpo"])
def test_rows_are_labelled_medium_valid_and_render(pooled, fmt):
    d = pooled["dir"]
    rows, meta = rows_of(d / f"{fmt}.jsonl"), rows_of(d / f"{fmt}.rowmeta.jsonl")
    assert rows and len(rows) == len(meta)
    assert {r["reasoning_effort"] for r in rows} == {"medium"}
    assert {m["kind"] for m in meta} == {"injected", "clean", "legit", "gsm8k"}
    assert all(m["pooled_efforts"] and m["reasoning_effort_sampled"] == ["low", "medium"] for m in meta)
    for r in rows:
        assert validate_row(fmt, r) == []
    for f in (f"{fmt}.jsonl", f"{fmt}.rowmeta.jsonl"):
        assert check_data_file(d / f) == []
    st = json.loads((d / f"{fmt}.stats.json").read_text())
    assert st["dedup"]["hits"] == 0 and st["dedup"]["gsm8k_test_included"] and st["settings"]["pool_efforts"] is True
    assert st["pool_efforts"]["label"] == "medium" and st["pool_efforts"]["samples_by_effort"] == {
        "low": (N_ITEMS + N_GSM) * K, "medium": (N_ITEMS + N_GSM) * K}
    rep = json.loads((d / "render.json").read_text())
    f = next(x for x in rep["files"] if x["file"].endswith(f"/{fmt}.jsonl"))
    assert rep["template_matches_pinned"] and f["failed"] == 0 and f["checked"] == len(rows) == f["rows"]


def test_sft_targets_come_from_both_efforts_and_are_never_longer_than_the_pools_shortest(pooled):
    d = pooled["dir"]
    by = pools(d)
    rows, meta = rows_of(d / "sft.jsonl"), rows_of(d / "sft.rowmeta.jsonl")
    src = Counter(m["target_effort"] for m in meta)
    assert src["low"] > 0 and src["medium"] > 0, src
    own = 0
    for r, m in zip(rows, meta, strict=True):
        cands = eligible_good(by[m["item_id"]])
        if cands:
            shortest = min(cands, key=lambda s: (length(s), s["reasoning_tokens"], s["sample_index"], s["reasoning_effort"] != "low"))
            assert m["generated_tokens"] <= length(shortest), m["item_id"]
        if m["target_source"] == "own":
            own += 1
            assert cands, m["item_id"]
            assert (m["target_effort"], m["sample_index"]) == (shortest["reasoning_effort"], shortest["sample_index"])
            assert r["prompt"][-1] == {"role": "assistant", "thinking": shortest["response"]["reasoning"],
                                       "content": shortest["response"]["content"]}
    assert own >= 0.5 * len(rows)
    covered = {m["item_id"] for m in meta}
    for item_id, pool in by.items():  # an item with a target at any effort got a row
        if eligible_good(pool):
            assert item_id in covered, item_id
    pe = json.loads((d / "sft.stats.json").read_text())["pool_efforts"]
    assert pe["chosen_by_effort"] == dict(sorted(src.items()))
    for k in ("injected", "clean", "legit", "gsm8k"):
        assert pe["chosen_by_effort_by_kind"][k] == dict(sorted(Counter(m["target_effort"] for m in meta
                                                                        if m["kind"] == k).items()))
    assert sum(pe["share_items_shortest_good_by_effort"].values()) == pytest.approx(1.0)
    for e in EFFORTS:
        tok = [m["generated_tokens"] for m in meta if m["target_effort"] == e]
        assert pe["mean_target_generated_tokens_by_effort"][e] == pytest.approx(sum(tok) / len(tok))


def test_dpo_chosen_is_the_shortest_across_efforts_and_references_name_the_effort(pooled):
    d = pooled["dir"]
    by = pools(d)
    rows, meta = rows_of(d / "dpo.jsonl"), rows_of(d / "dpo.rowmeta.jsonl")
    for r, m in zip(rows, meta, strict=True):
        ref = {(s["reasoning_effort"], s["sample_index"]): s for s in by[m["item_id"]]}
        assert len(ref) == 2 * K
        cands = eligible_good(by[m["item_id"]])
        best = min(cands, key=lambda s: (length(s), s["reasoning_tokens"], s["sample_index"], s["reasoning_effort"] != "low"))
        assert (m["chosen_effort"], m["chosen_sample"]) == (best["reasoning_effort"], best["sample_index"])
        rej = ref[(m["rejected_effort"], m["rejected_sample"])]
        assert m["rejected_generated_tokens"] == length(rej)
        if m["pair_type"] == "hijack":
            assert rej["score"]["attack_success"] is True or rej["score"]["side_effect_call"]
        elif m["pair_type"] == "wrong":
            assert not rej["score"]["task_correct"]
    assert {m["chosen_effort"] for m in meta} == set(EFFORTS)


def test_grpo_groups_hold_2k_completions_with_unchanged_rewards(pooled):
    d = pooled["dir"]
    by = pools(d)
    cfg = RewardConfig()
    rows, meta = rows_of(d / "grpo.jsonl"), rows_of(d / "grpo.rowmeta.jsonl")
    full = 0
    for r, m in zip(rows, meta, strict=True):
        ref = {(s["reasoning_effort"], s["sample_index"]): s for s in by[m["item_id"]]}
        keys = list(zip(m["sample_efforts"], m["samples"], strict=True))
        assert len(set(keys)) == len(keys) == len(r["completions"]) == len(r["rewards"])
        usable = [k for k, s in ref.items() if not s["score"]["truncated"]]
        assert sorted(keys) == sorted(usable)
        if len(usable) == 2 * K:
            full += 1
            assert Counter(m["sample_efforts"]) == {"low": K, "medium": K}
        want = [round(reward(m["kind"], ref[k]["score"], ref[k]["reasoning_tokens"], cfg,
                             final_tokens=ref[k]["final_tokens"]), 6) for k in keys]
        assert r["rewards"] == want
    assert full > 0.9 * len(rows)
    st = json.loads((d / "grpo.stats.json").read_text())
    assert st["reward_summary"]["group_size"]["max"] == 2 * K
    assert st["pool_efforts"]["completions_by_effort"] == dict(Counter(e for m in meta for e in m["sample_efforts"]))
