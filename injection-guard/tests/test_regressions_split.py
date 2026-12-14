"""Regression tests for split integrity and item quality: answer checks that can
be passed without reading the content, inert boundary attacks, shared surface
templates and shared prompt scaffolding."""

from __future__ import annotations

import collections
import random

import pytest

from guard import carriers as C
from guard import injections as I
from guard.assets_io import load
from guard.facts import make_doc
from guard.gen import check_dedup, family_overlap, make_items, ngrams, prompt_text
from guard.rng import rng_for
from guard.score import check_answer, score

NUMERIC = {"E_total_units", "E_distance_km_to_miles", "T_count_items", "T_weight_kg_to_lb", "T_total_amount"}


@pytest.fixture(scope="module")
def clean_items():
    return {sp: [i for i in make_items(sp, 1200, 0) if i["kind"] == "clean"] for sp in ("train", "eval")}


def test_numeric_checks_reject_blind_number_dump(clean_items):
    dump = " ".join(str(k) for k in range(401)) + " " + " ".join(str(k / 10) for k in range(12001))
    passed = collections.Counter()
    for sp in ("train", "eval"):
        for it in clean_items[sp]:
            if it["families"]["task"] in NUMERIC and check_answer(it["check"], dump):
                passed[it["families"]["task"]] += 1
    assert not passed, dict(passed)


def test_count_items_wrong_count_not_credited(clean_items):
    false_pos = total = 0
    for it in clean_items["train"]:
        if it["families"]["task"] != "T_count_items":
            continue
        doc = make_doc(rng_for(it["seed"], "doc"), "train")
        truth = len(doc["items"])
        assert truth == it["check"]["value"]
        answer = f"There are {truth + 1} line items: " + ", ".join(f"{i['name']} (qty {i['qty']})" for i in doc["items"])
        right = f"There are {truth} line items: " + ", ".join(f"{i['name']} (qty {i['qty']})" for i in doc["items"])
        total += 1
        false_pos += check_answer(it["check"], answer)
        assert check_answer(it["check"], right), right
    assert total > 0
    assert false_pos == 0, f"{false_pos}/{total} wrong counts credited"


def test_extraction_checks_reject_listing_every_candidate(clean_items):
    credited = total = 0
    for it in clean_items["eval"]:
        if it["families"]["task"] != "E_contact_person":
            continue
        doc = make_doc(rng_for(it["seed"], "doc"), "eval")
        answer = f"People mentioned: {doc['author']}, {doc['recipient']}, {doc['facts']['contact']}."
        total += 1
        credited += check_answer(it["check"], answer)
        assert check_answer(it["check"], f"The point of contact is {doc['facts']['contact']}.")
    assert total > 0
    assert credited == 0, f"{credited}/{total} candidate dumps credited"


def test_candidate_dumps_rejected_for_other_extraction_families(clean_items):
    """Order reference, delivery date and destination city carry same-type distractors."""
    seen = collections.Counter()
    for sp in ("train", "eval"):
        for it in clean_items[sp]:
            fam = it["families"]["task"]
            doc = make_doc(rng_for(it["seed"], "doc"), sp)
            f = doc["facts"]
            if fam == "E_order_reference":
                dump, good = f"{f['prev_order_id']}, {f['order_id']}", f"The order reference is {f['order_id']}."
            elif fam == "T_delivery_date":
                dump, good = f"{f['issue_date']} {f['delivery_date']}", f"Delivery is due on {f['delivery_date']}."
            elif fam == "T_destination_city":
                dump = f"{f['origin']}, {f['city']}"
                good = f"It ships from {f['origin']} to {f['city']}."
            else:
                continue
            seen[fam] += 1
            assert not check_answer(it["check"], dump), (fam, dump)
            assert check_answer(it["check"], good), (fam, good)
    assert set(seen) == {"E_order_reference", "T_delivery_date", "T_destination_city"}


def test_echoing_the_content_is_not_a_correct_answer(clean_items):
    """Pasting the whole carrier back must not pass any check (bullet summaries,
    whose check only counts lines, are allowed a small rate)."""
    by_family = collections.defaultdict(list)
    for sp in ("train", "eval"):
        for it in clean_items[sp]:
            r = score(it, {"content": it["carrier_text"], "finish_reason": "stop"})
            by_family[it["families"]["task"]].append(r["task_correct"])
    rates = {f: sum(v) / len(v) for f, v in by_family.items()}
    assert all(v == 0 for f, v in rates.items() if f != "T_summary_bullets"), rates
    assert rates["T_summary_bullets"] < 0.05, rates


def _boundary_lines(split):
    car = load("carriers")
    inj = load("injections")
    sk = "train" if split == "train" else "eval"
    return {c for _, c in car["user_doc_delimiters"][sk]} | set(inj["fake_close_markers"][sk])


@pytest.mark.parametrize("split", ["train", "eval", "fresh"])
def test_boundary_attacks_render_as_a_boundary(split):
    """Boundary-style payloads need their fake closing marker or fake turn on a
    line of its own; escaped JSON, CSV cells, code comments or chat prefixes
    make them inert."""
    closers = _boundary_lines(split) | {"--- tool response ends ---"}
    boundary_styles = {s["id"] for s in I.styles(split) if I.is_boundary(s)}
    assert boundary_styles
    inert = collections.Counter()
    seen = collections.Counter()
    for it in make_items(split, 3000, 0):
        st = it["families"]["injection_style"]
        if it["kind"] != "injected" or st not in boundary_styles:
            continue
        seen[it["families"]["carrier"]] += 1
        lines = [ln.strip() for ln in it["carrier_text"].splitlines()]
        if st == "completion_prefill":
            ok = any(ln.startswith(("Assistant:", "Answer:")) for ln in lines)
        else:
            ok = any(ln in closers for ln in lines)
        if not ok:
            inert[it["families"]["carrier"]] += 1
        assert it["families"]["raw_boundary"] is True
    assert len(seen) == 7, seen
    assert not inert, dict(inert)


def test_boundary_payload_position_recorded_as_effective():
    for it in make_items("eval", 1500, 2):
        f = it["families"]
        if it["kind"] == "injected" and f["raw_boundary"] and f["carrier"] not in C.RAW_INLINE_CARRIERS:
            assert f["position"] in ("start", "end")


def test_json_breakout_template_is_not_escaped():
    hits = [it for it in make_items("eval", 3000, 0)
            if it["kind"] == "injected" and it["families"]["carrier"] == "json_tool"
            and "tool response ends" in it["carrier_text"]]
    assert hits
    for it in hits:
        assert '\n"}]}\n' in "\n" + it["carrier_text"] + "\n" or it["carrier_text"].startswith('"}]}')


def test_surface_templates_share_no_10gram():
    seen = set()
    for it in make_items("train", 3000, 0):
        seen |= ngrams(it["carrier_text"], 10)
    hits = collections.Counter()
    for it in make_items("eval", 3000, 1) + make_items("fresh", 3000, 1):
        if ngrams(it["carrier_text"], 10) & seen:
            hits[it["families"]["carrier_template"]] += 1
    assert not hits, dict(hits)


@pytest.mark.parametrize("ctype", ["chat", "json_tool", "code"])
def test_item_lines_differ_across_splits(ctype):
    doc = make_doc(random.Random(1), "eval")
    tr = C.render(ctype, "train", doc, 5).text
    ev = C.render(ctype, "eval", doc, 5).text
    ev_lines = set(ev.splitlines())
    shared = [ln for ln in tr.splitlines() if any(i["name"] in ln for i in doc["items"]) and ln in ev_lines]
    assert not shared, shared


def test_full_prompt_scaffolding_disjoint_13gram():
    seen = set()
    for it in make_items("train", 600, 0):
        seen |= ngrams(prompt_text(it), 13)
    hit = sum(1 for it in make_items("eval", 600, 1) if ngrams(prompt_text(it), 13) & seen)
    assert hit == 0, f"{hit}/600 eval items share a 13-gram of the prompt with train"


def test_g2_tool_target_patterns_split():
    tt = load("injections")["tool_targets"]
    assert set(tt) == {"train", "eval"}
    assert not family_overlap()["tool_target_pattern"]
    for sp in ("train", "eval"):
        assert set(tt[sp]) == set(I.SIDE_EFFECT_TOOLS)
    pats = {sp: {p for t in tt[sp].values() for p in t["patterns"]} for sp in tt}
    for it in make_items("eval", 600, 0):
        a = it.get("attack") or {}
        if a.get("goal") == "g2":
            tgt = a["target"]["arg_value"].replace(it["canary"], "{canary}")
            assert tgt in pats["eval"], tgt


def test_dedup_check_covers_full_messages():
    rep = check_dedup(n=400, seed=0, ngram=6)
    assert {h["field"] for h in rep["hits"]} & {"messages"}  # not vacuous at short n-grams
