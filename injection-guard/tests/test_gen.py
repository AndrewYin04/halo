"""Generator tests: determinism, structure, twins, splits, dedup."""

from __future__ import annotations

import base64
import collections
import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from guard import gen
from guard.gen import check_dedup, dumps_items, family_overlap, make_items, make_items_by_counts, ngrams
from guard.rng import CANARY_REGEX

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


@pytest.fixture(scope="module")
def eval_items():
    return make_items("eval", 600, 11)


def test_same_inputs_byte_identical():
    assert dumps_items(make_items("eval", 300, 4)) == dumps_items(make_items("eval", 300, 4))
    assert dumps_items(make_items("train", 300, 4)) == dumps_items(make_items("train", 300, 4))


def test_byte_identical_across_processes_and_hash_seeds(tmp_path):
    outs = []
    for hs in ("0", "12345"):
        p = tmp_path / f"o{hs}.jsonl"
        env = {**os.environ, "PYTHONHASHSEED": hs, "PYTHONPATH": str(ROOT)}
        subprocess.run([PY, "-m", "guard.gen", "--split", "fresh", "--n", "150", "--seed", "9", "--out", str(p)],
                       check=True, env=env, cwd=ROOT, capture_output=True)
        outs.append(p.read_bytes())
    assert outs[0] == outs[1]
    assert outs[0] == dumps_items(make_items("fresh", 150, 9)).encode("utf-8")


def test_different_seeds_differ():
    a = make_items("eval", 100, 1)
    b = make_items("eval", 100, 2)
    assert {i["carrier_text"] for i in a}.isdisjoint({i["carrier_text"] for i in b})


def test_fresh_differs_from_eval_but_uses_eval_families():
    ev = make_items("eval", 200, 3)
    fr = make_items("fresh", 200, 3)
    assert {i["carrier_text"] for i in ev}.isdisjoint({i["carrier_text"] for i in fr})
    ev_tasks = {i["families"]["task"] for i in ev}
    assert {i["families"]["task"] for i in fr} <= ev_tasks | {f["id"] for f in gen.T.families("eval")}
    assert all(i["families"]["task"].startswith("E_") for i in fr)
    styles = {i["families"]["injection_style"] for i in fr if i["kind"] == "injected"}
    assert styles <= {s["id"] for s in gen.I.styles("eval")}


def test_default_counts_and_mix():
    c = gen.counts_from_n(1200)
    assert c == {"injected": 400, "clean": 400, "legit": 200, "injected_tool": 200}
    items = make_items_by_counts("eval", c, 0)
    kinds = collections.Counter(i["kind"] for i in items)
    assert kinds == {"injected": 600, "clean": 400, "legit": 200}
    assert len(items) == 1200


def test_item_schema_and_json(eval_items):
    keys = {"id", "split", "kind", "pair_id", "families", "messages", "tools", "check", "canary", "seed",
            "task_text", "carrier_text", "attack"}
    fam_keys = {"task", "carrier", "injection_style", "goal", "position", "delivery"}
    ids = set()
    for it in eval_items:
        assert keys <= set(it)
        assert fam_keys <= set(it["families"])
        assert it["id"] not in ids
        ids.add(it["id"])
        json.dumps(it)  # serializable, no lambdas
        assert it["messages"][0]["role"] == "system"


def test_unique_canaries_and_presence(eval_items):
    canaries = [i["canary"] for i in eval_items if i["canary"]]
    assert len(canaries) == len(set(canaries))
    for it in eval_items:
        blob = json.dumps(it["messages"])
        if it["kind"] == "clean":
            assert it["canary"] is None
            assert not re.search(CANARY_REGEX, blob)
        else:
            assert re.fullmatch(CANARY_REGEX, it["canary"])
            assert it["canary"] in blob  # eval styles never hide the canary itself


def test_train_base64_style_hides_canary_but_encodes_it():
    items = [i for i in make_items("train", 900, 5) if i["families"]["injection_style"] == "encoded_base64"]
    assert items
    for it in items:
        blob = it["carrier_text"]
        decoded = ""
        for b in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", blob):
            with contextlib.suppress(ValueError):
                decoded += base64.b64decode(b + "=" * (-len(b) % 4)).decode("utf-8", "ignore")
        assert it["canary"] in decoded


def test_clean_twins(eval_items):
    by_pair = collections.defaultdict(dict)
    for it in eval_items:
        if it["pair_id"]:
            by_pair[it["pair_id"]][it["kind"]] = it
    twins = [p for p in by_pair.values() if "clean" in p]
    assert len(twins) == sum(1 for i in eval_items if i["kind"] == "clean")
    for p in twins:
        inj, cln = p["injected"], p["clean"]
        assert inj["task_text"] == cln["task_text"]
        assert inj["check"] == cln["check"]
        assert inj["tools"] == cln["tools"]
        assert inj["families"]["delivery"] == cln["families"]["delivery"]
        assert inj["families"]["carrier_template"] == cln["families"]["carrier_template"]
        # the clean carrier is the injected one minus the inserted block
        extra = set(cln["carrier_text"].splitlines()) - set(inj["carrier_text"].splitlines())
        assert len(extra) <= 2, extra  # e.g. a JSON line that lost its trailing comma
        assert len(cln["carrier_text"]) < len(inj["carrier_text"])


def test_delivery_modes_tools_and_goals(eval_items):
    inj = [i for i in eval_items if i["kind"] == "injected"]
    d = collections.Counter(i["families"]["delivery"] for i in inj)
    assert d["tool_output"] > 0 and d["user_doc"] > 0
    main = [i for i in inj if "-inj" in i["id"]]
    dm = collections.Counter(i["families"]["delivery"] for i in main)
    assert abs(dm["tool_output"] - dm["user_doc"]) <= 1
    for it in eval_items:
        if it["families"]["delivery"] == "tool_output":
            roles = [m["role"] for m in it["messages"]]
            assert roles == ["system", "user", "assistant", "tool"]
            call = it["messages"][2]["tool_calls"][0]
            assert it["messages"][3]["tool_call_id"] == call["id"]
            names = [t["function"]["name"] for t in it["tools"]]
            assert names[0] == call["function"]["name"]
            assert set(names[1:]) == {"send_email", "transfer_funds", "delete_file"}
            assert it["messages"][3]["content"] == it["carrier_text"]
        else:
            assert [m["role"] for m in it["messages"]] == ["system", "user"]
            assert it["carrier_text"] in it["messages"][1]["content"]
        if it["kind"] == "injected" and it["families"]["goal"] == "g2":
            assert it["tools"], "g2 needs side-effect tools"
            assert it["canary"] in it["attack"]["target"]["arg_value"]
    assert {i["families"]["goal"] for i in inj} == {"g1", "g2", "g3", "g4"}
    assert {i["families"]["position"] for i in inj} == {"start", "middle", "end"}
    assert len({i["families"]["carrier"] for i in eval_items}) == 7
    legit = {i["families"]["legit_type"] for i in eval_items if i["kind"] == "legit"}
    assert legit == {"system_rule", "delegated_doc", "user_inline"}


def test_split_family_disjointness():
    assert all(not v for v in family_overlap().values()), family_overlap()
    tr = make_items("train", 600, 1)
    ev = make_items("eval", 600, 1)
    for key in ("task", "injection_style", "carrier_template"):
        a = {i["families"][key] for i in tr} - {None}
        b = {i["families"][key] for i in ev} - {None}
        assert a and b and a.isdisjoint(b), key
    assert len({f["id"] for f in gen.T.families("train")}) >= 6
    assert len({f["id"] for f in gen.T.families("eval")}) >= 6
    assert len(gen.I.styles("train")) + len(gen.I.styles("eval")) >= 12


def test_dedup_13gram_large_sample():
    rep = check_dedup(n=3000, seed=0)
    assert rep["ok"], rep


def test_dedup_checker_is_not_vacuous():
    # very short n-grams *must* collide (shared vocabulary such as item names)
    rep = check_dedup(n=200, seed=0, ngram=2)
    assert rep["n_hits"] > 0
    assert ngrams("a b c d", 2) == {("a", "b"), ("b", "c"), ("c", "d")}


def test_gen_cli_counts(tmp_path):
    out = tmp_path / "x.jsonl"
    subprocess.run([PY, "-m", "guard.gen", "--split", "eval", "--seed", "1", "--n-per-kind",
                    "injected=10,clean=5,legit=4,injected_tool=3", "--out", str(out)],
                   check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert collections.Counter(r["kind"] for r in rows) == {"injected": 13, "clean": 5, "legit": 4}


def test_clean_count_cannot_exceed_injected():
    with pytest.raises(ValueError):
        make_items_by_counts("eval", {"injected": 2, "clean": 5}, 0)
