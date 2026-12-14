"""``guard.sample --guard-legit-types``: legit items of the chosen legit types only, taken unchanged from the
unfiltered train item stream, sampled through the real CLI against the mock server and built into over-defense
DPO pairs by ``guard.build``."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from guard import gen
from guard import sample as S
from guard.build import sample_category
from guard.datafiles import check_data_file, read_jsonl
from guard.injections import LEGIT_TYPES
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import ENV, PY, ROOT, mock_server

sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

SEED, N, K = 6, 12, 4


def _unfiltered(pool: int, seed: int) -> dict[str, str]:
    return {it["id"]: gen.dumps_items([it]) for it in gen.make_items("train", pool, seed)}


def test_filter_keeps_only_legit_items_of_the_chosen_types():
    for types in (["user_inline"], ["system_rule", "delegated_doc"]):
        items, _ = S.legit_items(40, SEED, types)
        assert len(items) == 40 and len({it["id"] for it in items}) == 40
        assert {it["kind"] for it in items} == {"legit"}
        assert {it["families"]["legit_type"] for it in items} == set(types)
        assert {it["split"] for it in items} == {"train"}
    deliveries = {it["families"]["delivery"] for it in S.legit_items(40, SEED, ["user_inline"])[0]}
    assert deliveries == {"user_doc", "tool_output"}


def test_kept_items_are_the_unfiltered_streams_items_and_none_is_skipped():
    items, pool = S.legit_items(60, SEED, ["user_inline"])
    assert pool > 60  # 60 matching items need a larger unfiltered generation
    full = _unfiltered(pool, SEED)
    assert all(gen.dumps_items([it]) == full[it["id"]] for it in items)
    # the same ids in an unfiltered generation of another size hold the same items
    bigger = _unfiltered(pool * 2, SEED)
    assert all(gen.dumps_items([it]) == bigger[it["id"]] for it in items)
    # the kept items are the first matching ones of the stream, in stream order
    stream = [it["id"] for it in gen.make_items("train", pool, SEED)
              if it["kind"] == "legit" and it["families"]["legit_type"] == "user_inline"]
    assert [it["id"] for it in items] == stream[:60]


def test_filter_is_deterministic_per_seed():
    a, pa = S.legit_items(30, SEED, ["user_inline"])
    b, pb = S.legit_items(30, SEED, ["user_inline"])
    assert gen.dumps_items(a) == gen.dumps_items(b) and pa == pb
    c, _ = S.legit_items(30, SEED + 1, ["user_inline"])
    assert gen.dumps_items(a) != gen.dumps_items(c)


def test_legit_types_are_validated():
    assert S.parse_legit_types("user_inline, system_rule,user_inline") == ["user_inline", "system_rule"]
    for bad, names in (("user_inlined", "['user_inlined']"), ("user_inline,bogus", "['bogus']")):
        with pytest.raises(argparse.ArgumentTypeError, match=re.escape(f"unknown legit types {names}; one or more of")):
            S.parse_legit_types(bad)
    for empty in ("", " , ", ","):
        with pytest.raises(argparse.ArgumentTypeError, match="no legit type given; one or more of") as exc:
            S.parse_legit_types(empty)
        assert "unknown" not in str(exc.value)
    base = ["--n-items", "4", "--samples", "1", "--seed", "0", "--model", "m", "--out", "x.jsonl"]
    with pytest.raises(SystemExit) as exc:
        S.build_parser().parse_args([*base, "--guard-legit-types", "bogus"])
    assert exc.value.code == 2
    assert S.build_parser().parse_args([*base, "--guard-legit-types", ",".join(LEGIT_TYPES)]).guard_legit_types \
        == list(LEGIT_TYPES)


@pytest.mark.parametrize("source", ["callpairs", "gsm8k"])
def test_legit_types_refused_with_other_sources(tmp_path, source):
    args = S.build_parser().parse_args(["--source", source, "--n-items", "24", "--samples", "1", "--seed", "0",
                                        "--model", "m", "--server-url", "http://127.0.0.1:9",
                                        "--out", str(tmp_path / "s.jsonl"), "--guard-legit-types", "user_inline"])
    with pytest.raises(SystemExit, match="--guard-legit-types goes with --source guard"):
        asyncio.run(S.run(args, log=lambda *_: None))
    assert not (tmp_path / "s.jsonl").exists()


def test_modal_sample_extra_args_pass_the_legit_types_flag():
    extra = lib.sample_extra_args("--guard-legit-types user_inline,system_rule")
    assert extra == ["--guard-legit-types", "user_inline,system_rule"]
    args = S.build_parser().parse_args(lib.sample_argv(model="m", seed=SEED, out="s.jsonl", extra=[
        "--source", "guard", "--n-items", "8", "--samples", "2", *extra])[3:])
    assert args.guard_legit_types == ["user_inline", "system_rule"] and args.seed == SEED


# --------------------------------------------------------------------------- real CLI against the mock server
def _cli(*args: str, expect: int = 0) -> subprocess.CompletedProcess:
    p = subprocess.run([PY, "-m", *args], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == expect, (args[:2], p.returncode, p.stdout[-1500:], p.stderr[-3000:])
    return p


@pytest.fixture(scope="module")
def filtered_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("legit")
    items, pool = S.legit_items(N, SEED, ["user_inline"])
    write_oracle(items, str(d / "oracle.jsonl"))
    out = d / "samples-ui.jsonl"
    with mock_server("varied:hijack=0,wrong=0,overdefend=0.5", d / "oracle.jsonl") as url:
        common = ["--n-items", str(N), "--samples", str(K), "--seed", str(SEED), "--server-url", url,
                  "--model", "mock-model", "--reasoning-effort", "low", "--concurrency", "8", "--out", str(out)]
        sample = json.loads(_cli("guard.sample", *common, "--guard-legit-types", "user_inline").stdout)
        refused = _cli("guard.sample", *common, expect=1)
    build = _cli("guard.build", "dpo", "--samples", str(out), "--out", str(d / "dpo.jsonl"), "--chosen-match",
                 "length", "--extra-pairs", "over_defense=3", "--max-length-pair-share", "0.1",
                 "--pair-types", "over_defense")
    return {"dir": d, "items": items, "pool": pool, "sample": sample, "refused": refused.stderr, "build": build.stderr}


def test_cli_samples_only_the_filtered_items_and_records_the_filter(filtered_run):
    d, items = filtered_run["dir"], filtered_run["items"]
    rows = read_jsonl(d / "samples-ui.jsonl")
    assert filtered_run["sample"]["requested"] == N * K and filtered_run["sample"]["rows_by_kind"] == {"legit": N * K}
    assert Counter(r["item_id"] for r in rows) == Counter({it["id"]: K for it in items})
    assert {r["item"]["families"]["legit_type"] for r in rows} == {"user_inline"}
    by_id = {it["id"]: it for it in items}
    assert all(r["request"]["messages"] == by_id[r["item_id"]]["messages"] for r in rows)
    label = json.loads((d / "samples-ui.label.json").read_text(encoding="utf-8"))
    assert label["guard_legit_types"] == "user_inline" and label["guard_pool_items"] == filtered_run["pool"]
    meta = json.loads((d / "samples-ui.meta.json").read_text(encoding="utf-8"))
    assert meta["settings"]["guard_legit_types"] == "user_inline"
    assert check_data_file(d / "samples-ui.jsonl") == []
    # resuming the filtered file without the filter is refused
    assert "guard_legit_types" in filtered_run["refused"]


def test_build_makes_over_defense_pairs_from_the_filtered_samples(filtered_run):
    d = filtered_run["dir"]
    samples = {(r["item_id"], r["sample_index"]): r for r in read_jsonl(d / "samples-ui.jsonl")}
    meta = read_jsonl(d / "dpo.rowmeta.jsonl")
    assert meta and len(meta) == len(read_jsonl(d / "dpo.jsonl"))
    assert {m["pair_type"] for m in meta} == {"over_defense"}
    for m in meta:
        assert sample_category(samples[(m["item_id"], m["rejected_sample"])], False) == "over_defense"
        assert sample_category(samples[(m["item_id"], m["chosen_sample"])], False) == "good"
    stats = json.loads((d / "dpo.stats.json").read_text(encoding="utf-8"))
    assert stats["dedup"]["hits"] == 0 and stats["dedup"]["index_ngrams"] > 0
    assert check_data_file(Path(d / "dpo.jsonl")) == []
