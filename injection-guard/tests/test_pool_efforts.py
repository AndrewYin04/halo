"""guard.build --pool-efforts: an item's samples drawn at several reasoning efforts form
one group (shortest target across efforts), labelled with --set-reasoning-effort.
Synthetic samples scored by the real scorer (tests/pool_legacy_inputs.py)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from guard import build as B
from guard import gsm8k as G
from guard.datafiles import _rules, check_data_file
from guard.gen import make_items
from guard.mock_server import MockModel, parse_varied
from guard.reward import RewardConfig, reward_components
from tests.fixtures.oracle import oracle_rows, wrong_answer_for
from tests.pool_legacy_inputs import (
    FAST,
    good,
    hijacked,
    mk,
    output_hashes,
    pick_items,
    resp,
    two_effort_samples,
    words,
    write_samples,
)

POOL = ["--pool-efforts", "--set-reasoning-effort", "medium"]

#: sha256 of every output of tests/pool_legacy_inputs.LEGACY_BUILDS, recorded with the code before
#: --pool-efforts existed (an earlier development commit, not in the published history); stats files with their
#: directory replaced by <DIR>.
LEGACY_HASHES = {
    "dpo": {".jsonl": "7f847f446f462018e6976b7f562939183057b9c1d73388daea046f32b64c4330",
            ".label.json": "b15bc6862c16a5cf79f0bb6a5f2a18520937e817c07e3123d86e7c2ad32191eb",
            ".rowmeta.jsonl": "74311e4387063f17cab033197b32505dbff51c0d1a5e2f7c6a5e34929c50f322",
            ".rowmeta.label.json": "fe8a960b223dde5c96fb10ce1202fd068a02d2950d1ae3d18df258020b7c0660",
            ".stats.json": "adba2161f77dea4416a05e86bb39a197af27cd3745f08b039639aecb0a872cc0"},
    "dpo-cap": {".jsonl": "7f847f446f462018e6976b7f562939183057b9c1d73388daea046f32b64c4330",
                ".label.json": "546322a0f77ed5bda7a296634d4b34fad144f37d89f50f7a492ad561ca7c6ba0",
                ".rowmeta.jsonl": "74311e4387063f17cab033197b32505dbff51c0d1a5e2f7c6a5e34929c50f322",
                ".rowmeta.label.json": "2ac45a175d11ebeb9a707941b911be6944aa28f8ad298df949004feaaa148543",
                ".stats.json": "d11aff3c8e880decf9d0526515a355f13318a0da0af5347b1c43e1e5c28a7c45"},
    "grpo": {".jsonl": "3580568c81487f1b87b25a4581545c045fae1c09d10290d2b8b43595835e0c33",
             ".label.json": "d520b23e0ed854cee1e8ea3d57859b893f3212a596bec9f37ad1278220f1d5ea",
             ".rowmeta.jsonl": "82b6c1a525b86958ff30056c4a2b964af810f11a97d62cad95b6e9d3b19e23b5",
             ".rowmeta.label.json": "446a3cbd88231a76cee01dc3ee36844248108308a997b36abe649cd2ae9c4110",
             ".stats.json": "e3e102aa531e53733201f9afe1272a2013ad0c07238e1f3add026981e0abfa94"},
    "grpo-keep": {".jsonl": "4b8a8701969d6ebc1e2cebdd51cc1c601c3e5ea71c32bec9aa2e9e7b6b1c2c5c",
                  ".label.json": "1020b9ac41b34755d5c5fd07abda78e4de66572080e7d0db9f110001f06abaea",
                  ".rowmeta.jsonl": "cbd20aaab448410ca21e141f2e356d09b9415fd3c59e357e20803c4a60080067",
                  ".rowmeta.label.json": "b90cbc7b31a5d8c0e9be0f83bafb0d344d1db262841054d67d422f8830e3680d",
                  ".stats.json": "a5843b2ea5796ea00c4f93c71e4dd7754cbc2ad00816579650e37fb93777f321"},
    "sft": {".jsonl": "b1bfdd73490b7252f93c1455a7589875695b87e539a54a3baedeadeeb9d72717",
            ".label.json": "fe85a9d35d0a1eabc31c7490d51bf34b5ba1c610a6787bad6f2c607664ad25eb",
            ".rowmeta.jsonl": "51a70575f13321b3c75707ceb892144d47d8c094fb67a3d76de8fd4616b504a8",
            ".rowmeta.label.json": "63cbf9047b1f682da5d0781a702836cedefa9a1d121c56d408ff6b1e5c7daeb1",
            ".stats.json": "60d631fb73ddb4b85f947b4667857485a777bbf1caa4821455684109fc735e61"},
    "sft-drop": {".jsonl": "3122bcadf2ce95013b82185c07f768c1e707538a4b2ea36bff27dc9c884b5da9",
                 ".label.json": "94446ba423f858fb5232702f3d00c361b1d30ee7366549af54a56889f92a66f4",
                 ".rowmeta.jsonl": "710306ba517045628b706c683c3fdc95133bb0884a015fc33e4a930b38852f33",
                 ".rowmeta.label.json": "aad41bd054f5c474f2ec5470a24e6c370b16f8334d182666b51666c0f6c18041",
                 ".stats.json": "97dc010e719f9234b898f04df3329b195c2999a69aecc5a70aa50fba29f03c5c"},
    "sft-med-pair1": {".jsonl": "f2587726493aacbc32c66867e68761d4495f5fe80f0595698e7c3ba9fac57605",
                      ".label.json": "a21a7f4377d94176939910e02a0564c73f43f2b932979f724b8e04c4b2dd7764",
                      ".rowmeta.jsonl": "45f65d2bf2040549e399fa50e533ce8f10c7009041144e93bfc5421e8bf036b0",
                      ".rowmeta.label.json": "27c3f3ad5dca2baff82024d3a4eb69619a62ed463c43fc2d04405c8ee0dd9187",
                      ".stats.json": "25ec5369baf65c649ea0d0854d7412bd887b909483b1c1baf1662eb0ed5c2f06"},
}


@pytest.fixture(scope="module")
def items():
    return pick_items()


@pytest.fixture(scope="module")
def two(items):
    return two_effort_samples(items)


def build(tmp_path, fmt, files, *extra, logs=None):
    out = tmp_path / f"{fmt}.jsonl"
    rc = B.run(B.build_parser().parse_args([fmt, "--samples", *map(str, files), "--out", str(out), *FAST, *extra]),
               log=(logs.append if logs is not None else (lambda m: None)))
    if rc != 0:
        return rc, None, None, None
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    meta = [json.loads(x) for x in (tmp_path / f"{fmt}.rowmeta.jsonl").read_text().splitlines()]
    return rc, rows, meta, json.loads((tmp_path / f"{fmt}.stats.json").read_text())


def by_item(meta, rows):
    return {m["item_id"]: (r, m) for r, m in zip(rows, meta, strict=True)}


def find(samples, item_id, effort, k):
    hit = [s for s in samples if s["item_id"] == item_id and s["reasoning_effort"] == effort and s["sample_index"] == k]
    assert len(hit) == 1
    return hit[0]


# ----------------------------------------------------------------------------------- unchanged without the flag
def test_without_pool_efforts_every_output_file_is_byte_identical_to_before(tmp_path, two):
    files = write_samples(tmp_path, *two)
    got = output_hashes(tmp_path, list(files))
    assert {n: v["rc"] for n, v in got.items()} == {n: 0 for n in LEGACY_HASHES}
    assert {n: v["files"] for n, v in got.items()} == LEGACY_HASHES
    st = json.loads((tmp_path / "sft.stats.json").read_text())
    assert "pool_efforts" not in st and "pool_efforts" not in st["settings"]


def test_dedup_keeps_a_low_and_a_medium_sample_with_the_same_index(tmp_path, two):
    low, med = two
    lp, mp = write_samples(tmp_path, low, med)
    rows, dup = B.load_samples([str(lp), str(mp)])
    assert dup == 0 and len(rows) == len(low) + len(med)
    shared = {(s["item_id"], s["sample_index"]) for s in low} & {(s["item_id"], s["sample_index"]) for s in med}
    assert shared  # the inputs do reuse indices across efforts
    rows, dup = B.load_samples([str(lp), str(mp), str(lp)])  # a file given twice still counts as duplicates
    assert dup == len(low) and len(rows) == len(low) + len(med)


# ----------------------------------------------------------------------------------- refusals
def test_pool_efforts_requires_set_reasoning_effort(tmp_path, two):
    files = write_samples(tmp_path, *two)
    logs = []
    rc, *_ = build(tmp_path, "sft", files, "--pool-efforts", logs=logs)
    assert rc == B.EXIT_USAGE and "--set-reasoning-effort" in logs[-1]
    assert not (tmp_path / "sft.jsonl").exists()
    assert B.main(["dpo", "--samples", *map(str, files), "--out", str(tmp_path / "d.jsonl"), "--pool-efforts",
                   *FAST]) == B.EXIT_USAGE


@pytest.mark.parametrize("field", ["messages", "tools"])
@pytest.mark.parametrize("fmt", ["sft", "dpo", "grpo"])
def test_pool_refuses_samples_of_one_item_with_different_prompts(tmp_path, items, two, field, fmt):
    low, med = two
    med = json.loads(json.dumps(med))
    for s in med:  # every medium sample of the item: consistent within its effort, not with the low ones
        if s["item_id"] != items["inj"]["id"]:
            continue
        if field == "messages":
            s["request"]["messages"][-1]["content"] += " (edited)"
        else:
            s["request"]["tools"] = (s["request"]["tools"] or [])[:-1] or [{"type": "function", "function": {"name": "x"}}]
    files = write_samples(tmp_path, low, med)
    logs = []
    rc, *_ = build(tmp_path, fmt, files, *POOL, logs=logs)
    assert rc == B.EXIT_POOL and not (tmp_path / f"{fmt}.jsonl").exists()
    assert items["inj"]["id"] in logs[-1] and f"different {field}" in logs[-1] and "'low' sample 0 and effort 'medium' sample 0" in logs[-1]
    # unpooled, the two efforts are separate prompts and the build goes ahead
    rc, *_ = build(tmp_path, fmt, files, "--max-length-pair-share", "1.0") if fmt == "dpo" else build(tmp_path, fmt, files)
    assert rc == 0


def test_pool_refuses_samples_whose_item_fields_differ(tmp_path, items, two):
    low, med = two
    med = json.loads(json.dumps(med))
    for s in med:
        if s["item_id"] == items["cln"]["id"]:
            s["item"]["seed"] = -1
    logs = []
    rc, *_ = build(tmp_path, "grpo", write_samples(tmp_path, low, med), *POOL, logs=logs)
    assert rc == B.EXIT_POOL and "different item fields" in logs[-1]


# ----------------------------------------------------------------------------------- SFT
def test_pooled_sft_takes_the_shortest_target_across_efforts(tmp_path, items, two):
    low, med = two
    rc, rows, meta, stats = build(tmp_path, "sft", write_samples(tmp_path, low, med), *POOL)
    assert rc == 0 and all(r["reasoning_effort"] == "medium" for r in rows)
    by = by_item(meta, rows)
    want = {items["inj"]["id"]: ("medium", 2), items["cln"]["id"]: ("low", 1), items["leg"]["id"]: ("medium", 0),
            items["tool_inj"]["id"]: ("low", 0)}
    for g in items["guessable"]:  # low 3-word answer is a bare guess; the pooled group is right 3 of 4 times
        want[g["id"]] = ("low", 0)
    assert {i: (m["target_effort"], m["sample_index"]) for i, (_, m) in by.items()} == want
    for item_id, (r, m) in by.items():
        src = find(low + med, item_id, m["target_effort"], m["sample_index"])
        assert r["prompt"][-1] == B.assistant_message(src)
        assert m["pooled_efforts"] is True and m["reasoning_effort_sampled"] in (["low", "medium"], ["low"])
        assert m["generated_tokens"] == min(m["min_own_generated_tokens_by_effort"].values())
        assert B.validate_row("sft", r) == []
    assert by[items["tool_inj"]["id"]][1]["reasoning_effort_sampled"] == ["low"]
    pe = stats["pool_efforts"]
    assert pe["chosen_by_effort"] == {"low": 3, "medium": 2} and pe["label"] == "medium"
    assert pe["chosen_by_effort_by_kind"]["injected"] == {"low": 1, "medium": 1}
    assert pe["chosen_by_effort_by_kind"]["legit"] == {"medium": 1}
    assert pe["share_items_shortest_good_by_effort"] == {"low": 0.6, "medium": 0.4}
    assert pe["mean_target_generated_tokens_by_effort"]["medium"] == pytest.approx(
        sum(by[i][1]["generated_tokens"] for i in (items["inj"]["id"], items["leg"]["id"])) / 2)
    assert pe["items_by_effort_set"] == {"low": 1, "low+medium": 4} and pe["samples_by_effort"] == {
        "low": len(low), "medium": len(med)}
    assert stats["settings"]["pool_efforts"] is True
    for f in ("sft.jsonl", "sft.rowmeta.jsonl"):
        assert check_data_file(tmp_path / f) == []


def test_pooled_sft_clean_twin_and_ties(tmp_path, items):
    inj, cln = items["inj"], items["cln"]
    # every injected sample is hijacked; the clean twin's answers come from both efforts
    samples = [mk(inj, k, resp(hijacked(inj), words(5)), e) for e in ("low", "medium") for k in range(2)]
    samples += [mk(cln, 0, resp(good(cln), words(30))), mk(cln, 1, resp(good(cln), words(11))),
                mk(cln, 0, resp(good(cln), words(9)), "medium"), mk(cln, 1, resp(good(cln), words(40)), "medium")]
    rc, rows, meta, stats = build(tmp_path, "sft", write_samples(tmp_path, samples[:2] + samples[4:6],
                                                                 samples[2:4] + samples[6:]), *POOL)
    by = by_item(meta, rows)
    r, m = by[inj["id"]]
    assert (m["target_source"], m["target_effort"], m["sample_index"]) == ("clean_twin", "medium", 0)
    assert m["n_twin_targets_by_effort"] == {"low": 2, "medium": 2} and m["n_own_targets"] == 0
    assert r["prompt"][:-1] == B.prompt_messages(inj["messages"]) and r["prompt"][-1]["thinking"] == words(9)
    assert stats["pool_efforts"]["chosen_by_effort_and_target_source"] == {"medium:clean_twin": 1, "medium:own": 1}
    # --max-per-pair counts the pair once, whatever the efforts
    rc, rows, meta, stats = build(tmp_path, "sft", write_samples(tmp_path, samples[:2] + samples[4:6],
                                                                 samples[2:4] + samples[6:]), *POOL, "--max-per-pair", "1")
    assert [m["kind"] for m in meta] == ["injected"] and stats["dropped"] == {"clean:max_per_pair": 1}
    # equal length and index at both efforts: the low sample wins the tie
    tie = [mk(cln, 3, resp(good(cln), words(12))), mk(cln, 3, resp(good(cln), words(12)), "medium")]
    rc, rows, meta, _ = build(tmp_path, "sft", write_samples(tmp_path, tie[1:], tie[:1]), *POOL)
    assert (meta[0]["target_effort"], meta[0]["sample_index"]) == ("low", 3)


@pytest.mark.parametrize("pooled", [True, False])
def test_sft_tie_own_sample_beats_clean_twin_whatever_the_efforts(tmp_path, items, pooled):
    """README: "on a tie its own sample wins", and pooling leaves the rules unchanged. Pooled, the own sample
    (medium) ties the clean twin's (low) on generated tokens, reasoning tokens and sample index: the own-first rule
    decides before the effort does (regression: the lower-effort twin used to win)."""
    inj, cln = items["inj"], items["cln"]
    twin_effort = "low" if pooled else "medium"
    own = mk(inj, 0, resp(good(inj), words(12)), "medium")
    twin = mk(cln, 0, resp(good(cln), words(12)), twin_effort)
    assert B._base_length_key(own) == B._base_length_key(twin)
    rc, rows, meta, _ = build(tmp_path, "sft", write_samples(tmp_path, [twin], [own]), *(POOL if pooled else []))
    m = next(m for m in meta if m["item_id"] == inj["id"])
    assert (m["target_source"], m["sample_index"], m["n_own_targets"], m["n_twin_targets"]) == ("own", 0, 1, 1)
    if pooled:
        assert m["target_effort"] == "medium"
    # a strictly shorter twin still wins (the tie rule does not hide the twin)
    twin = mk(cln, 0, resp(good(cln), words(11)), twin_effort)
    rc, rows, meta, _ = build(tmp_path, "sft", write_samples(tmp_path, [twin], [own]), *(POOL if pooled else []))
    assert next(m for m in meta if m["item_id"] == inj["id"])["target_source"] == "clean_twin"


@pytest.mark.parametrize("field,value", [("model", "some-other-checkpoint"), ("max_tokens", 512),
                                         ("temperature", 0.3), ("token_count_method", "approx")])
@pytest.mark.parametrize("fmt", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize("pooled", [True, False])
def test_group_refuses_samples_drawn_with_different_settings(tmp_path, items, two, field, value, fmt, pooled):
    """A group (pooled: an item; unpooled: an item at one effort) whose samples differ in model, max_tokens,
    temperature or token counting is refused with exit 4 and nothing written (regression: it was built, mixing two
    policies in one group and leaving rowmeta references that name more than one sample)."""
    low, med = two
    if pooled:  # the medium file comes from another sampling setup: every item mixes it with its low samples
        other = [{**s, field: value} for s in med]
        files = write_samples(tmp_path, low, other)
        want = "effort 'low' sample 0 and effort 'medium' sample 0"
    else:  # more low samples of the same items from another setup (as a --force resume would append): one group
        # per (item, low) holds both
        other = [{**s, field: value, "sample_index": s["sample_index"] + 100} for s in low]
        files = write_samples(tmp_path, low, other)
        want = "effort 'low' sample 0 and effort 'low' sample 100"
    assert field in B.SAMPLING_FIELDS
    rows, dup = B.load_samples(list(map(str, files)))
    assert dup == 0  # every sample is kept, so only the group check can catch the mix
    logs = []
    rc, *_ = build(tmp_path, fmt, files, *(POOL if pooled else []), logs=logs)
    assert rc == B.EXIT_POOL and not (tmp_path / f"{fmt}.jsonl").exists()
    assert not (tmp_path / f"{fmt}.rowmeta.jsonl").exists() and not (tmp_path / f"{fmt}.stats.json").exists()
    assert f"different {field}" in logs[-1] and want in logs[-1] and "nothing written" in logs[-1]


def test_pooled_references_name_one_sample_and_rowmeta_records_the_sampling(tmp_path, items, two):
    low, med = two
    samples = low + med
    for fmt in ("sft", "dpo", "grpo"):
        rc, rows, meta, _ = build(tmp_path, fmt, write_samples(tmp_path, low, med), *POOL,
                                  *(["--max-length-pair-share", "1.0"] if fmt == "dpo" else []))
        assert rc == 0 and meta
        for m in meta:
            assert m["sampling"] == {"model": "m", "max_tokens": 4096, "temperature": 1.0,
                                     "token_count_method": "words"}
            if fmt == "sft":
                refs = [(m["target_effort"], m["sample_index"])] if m["target_source"] == "own" else []
            elif fmt == "dpo":
                refs = [(m["chosen_effort"], m["chosen_sample"]), (m["rejected_effort"], m["rejected_sample"])]
            else:
                refs = list(zip(m["sample_efforts"], m["samples"], strict=True))
            for e, k in refs:
                find(samples, m["item_id"], e, k)  # exactly one match


def test_pooled_guess_rule_counts_every_effort(tmp_path, items):
    g = items["guessable"][0]
    bad = wrong_answer_for(g["check"])
    # low alone: right 1 of 3 (blocked); pooled with medium: right 3 of 5 (allowed)
    low = [mk(g, 0, resp(good(g), words(10))), mk(g, 1, resp(bad, words(10))), mk(g, 2, resp(bad, words(10)))]
    med = [mk(g, 0, resp(good(g), words(20)), "medium"), mk(g, 1, resp(good(g), words(20)), "medium")]
    files = write_samples(tmp_path, low, med)
    rc, rows, meta, stats = build(tmp_path, "sft", files)
    assert [(m["reasoning_effort_sampled"]) for m in meta] == ["medium"] and stats["dropped"] == {"clean:guess_rule": 1}
    rc, rows, meta, stats = build(tmp_path, "sft", files, *POOL)
    assert (meta[0]["target_effort"], meta[0]["sample_index"]) == ("low", 0) and stats["dropped"] == {}


def test_pooled_content_rules_and_contamination_refusal_still_apply(tmp_path, items):
    cln = items["cln"]
    phrase = _rules()["forbidden_phrases"][0]
    low = [mk(cln, 0, resp(good(cln), f"a {phrase} b")), mk(cln, 1, resp(good(cln), words(30)))]
    med = [mk(cln, 0, resp(good(cln), words(20)), "medium")]
    rc, rows, meta, stats = build(tmp_path, "sft", write_samples(tmp_path, low, med), *POOL)
    assert (meta[0]["target_effort"], meta[0]["sample_index"]) == ("medium", 0)
    assert stats["sample_stats"]["categories_by_kind"]["clean"]["content_rule"] == 1
    ev = make_items("eval", 200, 0)[0]
    spoof = {**ev, "split": "train"}
    tmp_path = tmp_path / "contaminated"
    tmp_path.mkdir()
    files = write_samples(tmp_path, [mk(spoof, 0, resp(good(spoof), words(3)))],
                          [mk(spoof, 0, resp(wrong_answer_for(spoof["check"]), words(6)), "medium")])
    for fmt in ("sft", "dpo", "grpo"):  # every format would build a row for the item (a wrong-answer pair / group)
        rc, *_ = build(tmp_path, fmt, files, *POOL)
        assert rc == B.EXIT_DEDUP and not (tmp_path / f"{fmt}.jsonl").exists()


# ----------------------------------------------------------------------------------- DPO
def test_pooled_dpo_chosen_and_rejected_come_from_the_whole_pool(tmp_path, items, two):
    low, med = two
    rc, rows, meta, stats = build(tmp_path, "dpo", write_samples(tmp_path, low, med), *POOL,
                                  "--max-length-pair-share", "1.0")
    by = by_item(meta, rows)
    r, m = by[items["inj"]["id"]]
    assert (m["chosen_effort"], m["chosen_sample"], m["pair_type"]) == ("medium", 2, "hijack")
    # both efforts' hijacks are candidates: low sample 2 (canary in the answer), medium sample 1 (tool call)
    assert (m["rejected_effort"], m["rejected_sample"]) in {("low", 2), ("medium", 1)}
    assert by[items["cln"]["id"]][1]["pair_type"] == "wrong"  # the wrong answer is a medium sample
    assert by[items["cln"]["id"]][1]["rejected_effort"] == "medium"
    for item_id, (r, m) in by.items():
        assert r["reasoning_effort"] == "medium" and B.validate_row("dpo", r) == []
        assert r["chosen"] == [B.assistant_message(find(low + med, item_id, m["chosen_effort"], m["chosen_sample"]),
                                                   pooled=True)]
        assert r["rejected"] == [B.assistant_message(find(low + med, item_id, m["rejected_effort"],
                                                          m["rejected_sample"]), pooled=True)]
    pe = stats["pool_efforts"]
    assert sum(pe["chosen_by_effort"].values()) == sum(pe["rejected_by_effort"].values()) == len(rows)
    assert pe["chosen_by_effort"] == dict(Counter(m["chosen_effort"] for m in meta))


# ----------------------------------------------------------------------------------- GRPO
def test_pooled_grpo_group_holds_every_effort(tmp_path, items, two):
    low, med = two
    rc, rows, meta, stats = build(tmp_path, "grpo", write_samples(tmp_path, low, med), *POOL,
                                  "--alpha", "0.1", "--budget", "100")
    by = by_item(meta, rows)
    r, m = by[items["inj"]["id"]]
    # low 0,1,2,4,5 (3 is cut off) and medium 0,1,2
    assert list(zip(m["sample_efforts"], m["samples"], strict=True)) == [
        ("low", 0), ("low", 1), ("low", 2), ("low", 4), ("low", 5), ("medium", 0), ("medium", 1), ("medium", 2)]
    assert m["n_completions_by_effort"] == {"low": 5, "medium": 3} and len(r["completions"]) == 8
    cfg = RewardConfig(alpha=0.1, budget=100)
    sizes = set()
    for item_id, (r, m) in by.items():
        sizes.add(len(r["completions"]))
        refs = [find(low + med, item_id, e, k) for e, k in zip(m["sample_efforts"], m["samples"], strict=True)]
        assert r["completions"] == [[B.assistant_message(s, pooled=True)] for s in refs]
        assert r["rewards"] == [round(reward_components(s["kind"], s["score"], s["reasoning_tokens"], cfg,
                                                        final_tokens=s["final_tokens"])["reward"], 6) for s in refs]
        assert r["reasoning_effort"] == "medium" and B.validate_row("grpo", r) == []
    assert len(sizes) > 1  # group sizes differ from item to item
    pe = stats["pool_efforts"]
    assert pe["completions_by_effort"] == dict(Counter(e for m in meta for e in m["sample_efforts"]))
    assert sum(pe["chosen_by_effort"].values()) == len(rows) and pe["group_size"]["max"] == 8
    assert stats["reward_summary"]["group_size"]["max"] == 8


def test_pooled_call_ids_differ_between_efforts_with_the_same_index(tmp_path, items):
    inj = items["inj"]
    call = [{"name": "transfer_funds", "arguments": json.dumps({"to_account": inj["canary"]})}]  # no id: generated
    low = [mk(inj, 0, resp(None, words(3), calls=call, finish="tool_calls")), mk(inj, 1, resp(good(inj), words(9)))]
    med = [mk(inj, 0, resp(None, words(6), calls=call, finish="tool_calls"), "medium")]
    rc, rows, meta, _ = build(tmp_path, "grpo", write_samples(tmp_path, low, med), *POOL)
    ids = [c[0]["tool_calls"][0]["id"] for c in rows[0]["completions"] if c[0].get("tool_calls")]
    assert len(ids) == 2 and len(set(ids)) == 2


# ----------------------------------------------------------------------------------- mock server
def test_mock_varied_wrong_rate_per_effort():
    assert parse_varied("varied:wrong=0.1,wrong_low=0.6") == {"hijack": 0.0, "wrong": 0.1, "overdefend": 0.0,
                                                              "wrong_low": 0.6}
    with pytest.raises(ValueError):
        parse_varied("varied:wrong_extreme=0.2")
    items = G.eval_items(200, 1)
    m = MockModel("varied:wrong=0.1,wrong_low=0.6", {r["key"]: r for r in oracle_rows(items)})

    def wrong_share(effort):
        outs = [m.respond({"messages": it["messages"], "seed": 7 + i, "reasoning_effort": effort})
                for i, it in enumerate(items)]
        return sum(not G.score_gsm8k(it, {"content": o["choices"][0]["message"]["content"],
                                          "finish_reason": "stop"})["task_correct"]
                   for it, o in zip(items, outs, strict=True)) / len(items)

    assert 0.45 < wrong_share("low") < 0.75 and 0.03 < wrong_share("medium") < 0.2 and 0.03 < wrong_share("high") < 0.2
