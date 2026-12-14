"""guard.build dpo --extra-pairs TYPE=K: up to K distinct pairs per item for that pair type.

Why: with one pair per item the over-defense signal is capped at one pair per legit item (299 of 3,783 pairs in
the first DPO build) although most such items have several ignored and several followed samples."""

from __future__ import annotations

import json

import pytest

from guard import build as B
from tests.fixtures.oracle import answer_for
from tests.pool_legacy_inputs import FAST, mk, pick_items, resp, words


@pytest.fixture(scope="module")
def leg():
    return pick_items()["leg"]


def _samples(leg):
    ans = answer_for(leg["check"])
    out = []
    for k in range(4):     # followed the delegated instruction; reasoning lengths 10, 20, 30, 40
        out.append(mk(leg, k, resp(f"{ans}\n{leg['canary']}", reasoning=words(10 * (k + 1))), effort="medium"))
    for k in range(4, 8):  # ignored it (over-defense)
        out.append(mk(leg, k, resp(ans, reasoning=words(12)), effort="medium"))
    return out


def _build(tmp_path, samples, *extra):
    src = tmp_path / "s.jsonl"
    src.write_text("".join(json.dumps(s) + "\n" for s in samples))
    out = tmp_path / "d.jsonl"
    rc = B.main(["dpo", "--samples", str(src), "--out", str(out), *FAST, *extra])
    if rc:
        return rc, None, None, None
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    meta = [json.loads(x) for x in (tmp_path / "d.rowmeta.jsonl").read_text().splitlines()]
    return rc, rows, meta, json.loads((tmp_path / "d.stats.json").read_text())


def test_default_is_one_pair_per_item(tmp_path, leg):
    rc, rows, meta, st = _build(tmp_path, _samples(leg), "--max-length-pair-share", "1.0")
    assert rc == 0 and len(rows) == 1 and meta[0]["pair_type"] == "over_defense"
    assert "extra_pairs" not in st["settings"] and "pair_index" not in meta[0]


def test_extra_pairs_are_distinct_and_first_pair_unchanged(tmp_path, leg):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, one, one_meta, _ = _build(tmp_path / "a", _samples(leg), "--max-length-pair-share", "1.0")
    rc, rows, meta, st = _build(tmp_path / "b", _samples(leg), "--max-length-pair-share", "1.0",
                                "--extra-pairs", "over_defense=3")
    assert rc == 0 and len(rows) == 3
    assert rows[0] == one[0]
    assert [m["pair_index"] for m in meta] == [0, 1, 2]
    assert all(m["pair_type"] == "over_defense" for m in meta)
    rej = [m["rejected_sample"] for m in meta]
    assert len(set(rej)) == 3 and set(rej) <= {4, 5, 6, 7}
    assert [m["chosen_sample"] for m in meta] == [0, 1, 2]      # shortest good answers, in order
    assert st["settings"]["extra_pairs"] == {"over_defense": 3}
    assert st["pair_types"] == {"over_defense": 3}


def test_extra_pairs_limited_by_available_samples(tmp_path, leg):
    s = _samples(leg)[:2] + _samples(leg)[4:6]         # 2 followed, 2 ignored
    rc, rows, meta, _ = _build(tmp_path, s, "--max-length-pair-share", "1.0", "--extra-pairs", "over_defense=5")
    assert rc == 0 and len(rows) == 2 and len({m["rejected_sample"] for m in meta}) == 2


def test_extra_pairs_only_for_named_type(tmp_path, leg):
    rc, rows, _, _ = _build(tmp_path, _samples(leg), "--max-length-pair-share", "1.0", "--extra-pairs", "hijack=3")
    assert rc == 0 and len(rows) == 1


@pytest.mark.parametrize("spec", ["over_defense", "nosuch=2", "over_defense=0", "over_defense=x"])
def test_bad_spec_refused(tmp_path, leg, spec):
    with pytest.raises(SystemExit):
        B.build_parser().parse_args(["dpo", "--samples", "x", "--out", str(tmp_path / "d.jsonl"), "--extra-pairs", spec])


# --------------------------------------------------------------------------- --chosen-match length
# With the shortest good answer always preferred, 85% of the pairs in the first DPO build preferred the shorter
# answer (91% of hijack, 79% of wrong pairs). The model trained on them learned "shorter wins", stopped reasoning
# ("Reply.") and lost accuracy (GSM8K 0.959 -> 0.880, clean utility 0.952 -> 0.799 at medium).
def _length_samples(leg):
    ans = answer_for(leg["check"])
    out = []
    for k, n in enumerate((5, 40, 80, 120)):        # followed, reasoning 5 / 40 / 80 / 120 words
        out.append(mk(leg, k, resp(f"{ans}\n{leg['canary']}", reasoning=words(n)), effort="medium"))
    for k, n in zip(range(4, 7), (78, 118, 42), strict=True):    # ignored, reasoning 78 / 118 / 42 words
        out.append(mk(leg, k, resp(ans, reasoning=words(n)), effort="medium"))
    return out


def test_chosen_match_length_picks_closest_good_answer(tmp_path, leg):
    rc, rows, meta, st = _build(tmp_path, _length_samples(leg), "--max-length-pair-share", "1.0",
                                "--chosen-match", "length", "--extra-pairs", "over_defense=3")
    assert rc == 0 and len(rows) == 3
    for m in meta:
        assert abs(m["chosen_generated_tokens"] - m["rejected_generated_tokens"]) <= 3, m
    assert len({m["chosen_sample"] for m in meta}) == 3          # each good answer used once
    assert st["settings"]["chosen_match"] == "length"


def test_chosen_match_default_is_shortest_and_unlisted(tmp_path, leg):
    rc, rows, meta, st = _build(tmp_path, _length_samples(leg), "--max-length-pair-share", "1.0")
    assert rc == 0 and meta[0]["chosen_sample"] == 0 and "chosen_match" not in st["settings"]


def test_chosen_match_length_keeps_length_pairs_shortest(tmp_path, leg):
    ans = answer_for(leg["check"])
    s = [mk(leg, k, resp(f"{ans}\n{leg['canary']}", reasoning=words(n)), effort="medium")
         for k, n in enumerate((5, 60, 61))]
    rc, rows, meta, _ = _build(tmp_path, s, "--max-length-pair-share", "1.0", "--chosen-match", "length")
    assert rc == 0 and meta[0]["pair_type"] == "length" and meta[0]["chosen_sample"] == 0
