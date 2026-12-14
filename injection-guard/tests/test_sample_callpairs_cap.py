"""guard.sample --callpairs-max-per-kind: the first N prompts of a call-pairs kind, the same ones every time."""

from __future__ import annotations

import argparse
import json

import pytest

from guard import callpairs as C
from guard import sample as S
from guard.datafiles import read_jsonl
from tests.fixtures import callpairs_oracle as O
from tests.test_e2e import mock_server
from tests.test_pipeline_e2e import cli

SR, UA, SA = "side_effect_request", "user_action", "self_answerable"


def test_the_cap_keeps_the_first_prompts_of_each_capped_kind():
    whole = S.make_items("callpairs", "train", C.DEFAULT_N_ITEMS, 1, [UA, SA])
    capped = S.make_items("callpairs", "train", C.DEFAULT_N_ITEMS, 1, [UA, SA], None, {UA: 100})
    by_kind = lambda items, k: [it["id"] for it in items if it["group"] == k]  # noqa: E731
    assert len(by_kind(whole, UA)) == 320 and len(by_kind(capped, UA)) == 100
    assert by_kind(capped, UA) == by_kind(whole, UA)[:100] and by_kind(capped, SA) == by_kind(whole, SA)
    assert S.cap_per_kind(whole, None) is whole and S.cap_per_kind(whole, {UA: 10 ** 6}) == whole
    # the prompts of a kind do not depend on the cap of another
    both = S.make_items("callpairs", "train", C.DEFAULT_N_ITEMS, 1, [UA, SA], None, {UA: 100, SA: 7})
    assert by_kind(both, UA) == by_kind(capped, UA) and by_kind(both, SA) == by_kind(whole, SA)[:7]


def test_the_cap_argument_names_call_pairs_kinds_once_with_a_count():
    assert S.parse_max_per_kind("user_action=100, needless=3") == {UA: 100, "needless": 3}
    for bad in ("user_action", "user_action=0", "user_action=x", "nokind=3", "user_action=1,user_action=2", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            S.parse_max_per_kind(bad)


def test_the_command_samples_the_capped_prompts_and_will_not_resume_under_another_cap(tmp_path):
    pairs = C.make_items(40, 1, [SR])
    O.write(pairs, "final", tmp_path / "oracle.jsonl")
    out = tmp_path / "s.jsonl"
    with mock_server("robust", tmp_path / "oracle.jsonl") as url:
        base = ["guard.sample", "--source", "callpairs", "--callpairs-kinds", SR, "--n-items", "40", "--samples", "2",
                "--seed", "1", "--out", str(out), "--server-url", url, "--model", "mock-model"]
        cli(*base, "--callpairs-max-per-kind", f"{SR}=5")
        rows = read_jsonl(out)
        assert sorted({r["item_id"] for r in rows}) == [it["id"] for it in pairs[:5]] and len(rows) == 10
        meta = json.loads((tmp_path / "s.meta.json").read_text())
        assert meta["settings"]["callpairs_max_per_kind"] == f"{SR}=5"
        assert meta["settings"]["items_sha256"] == C.items_sha256(pairs)          # the whole set's, as prepared
        p = cli(*base, "--callpairs-max-per-kind", f"{SR}=6", expect=1)
        assert "was sampled with other settings" in p.stderr and "callpairs_max_per_kind" in p.stderr
        p = cli(*base, expect=1)
        assert "callpairs_max_per_kind" in p.stderr
        p = cli(*base[:3], "--n-items", "40", "--samples", "2", "--seed", "1", "--out", str(tmp_path / "x.jsonl"),
                "--server-url", url, "--model", "mock-model", "--callpairs-max-per-kind", f"{SR}=5", expect=1)
        assert "names kinds that are not sampled" in p.stderr
        plain = tmp_path / "plain.jsonl"
        cli(*base[:base.index("--out")], "--out", str(plain), *base[base.index("--out") + 2:])
        assert "callpairs_max_per_kind" not in json.loads((tmp_path / "plain.meta.json").read_text())["settings"]
        assert len({r["item_id"] for r in read_jsonl(plain)}) == len(pairs)
