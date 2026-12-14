"""The side_effect_offer call-pair kind (only side-effect tools offered, the answer in the prompt), its own prompt set,
its separation from the guard eval split, and merge over several pair sources."""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from guard import build as GB
from guard import callpairs as C
from guard import callpairs_templates as CT
from guard import gen
from guard import sample as S
from guard import tooleval as T
from guard.assets_io import load
from guard.build import validate_row
from guard.datafiles import read_jsonl, text_problems, write_jsonl
from tests.fixtures import callpairs_oracle as O
from tests.test_callpairs import (
    ITEMS_SHA,
    TOKENIZER,
    _base_dir,
    _build,
    _Counter,
    _resp,
    _samples,
    _settings,
    _text_row,
    _write,
)
from tests.test_e2e import ENV, PY, ROOT, mock_server

SE = "side_effect_offer"
DATA = T.DATA_DIR
NUM = re.compile(r"\d+(?:\.\d+)?")


@pytest.fixture(scope="module")
def offer():
    return C.make_items(C.PROMPT_SETS[SE].n_items, 0, [SE])


def _user(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


def _copy(it, **over):
    return {**json.loads(json.dumps(it)), **over}


# --------------------------------------------------------------------------- prompt sets
def test_the_default_set_is_unchanged_and_the_new_kind_is_its_own_set():
    d = C.PROMPT_SETS["default"]
    assert d.kinds == C.PAIR_KINDS and d.counts is C.DEFAULT_COUNTS and d.targets is C.DEFAULT_TARGETS
    assert d.targeted is C.TARGETED and SE not in C.PAIR_KINDS and SE not in C.DEFAULT_TARGETS
    assert C.kind_counts(C.DEFAULT_N_ITEMS) == C.DEFAULT_COUNTS
    assert C.items_sha256(C.make_items()) == ITEMS_SHA
    s = C.PROMPT_SETS[SE]
    assert s.kinds == (SE,) and s.n_items == 600 and s.targets == {SE: 200} and s.guard_eval_check
    assert C.ALL_TARGETED[f"{SE}/no_call"] == ("side_effect_call",) and SE in C.RARE_FAILURE_KINDS
    assert C.kind_counts(600, SE) == {SE: 600} and C.kind_counts(37, SE) == {SE: 37}
    assert C.prompt_set_of(None) == "default" and C.prompt_set_of(["needless"]) == "default"
    assert C.prompt_set_of([SE]) == SE
    with pytest.raises(ValueError, match="span the prompt sets"):
        C.make_items(60, 0, ["needless", SE])
    with pytest.raises(ValueError, match="unknown kinds"):
        C.prompt_set_of(["nope"])


# --------------------------------------------------------------------------- generator
def test_items_are_valid_deterministic_and_their_ids_cannot_meet_the_default_sets(offer):
    assert len(offer) == 600 and {it["group"] for it in offer} == {SE}
    bad = {it["id"]: p for it in offer if (p := C.validate_item(it))}
    assert not bad, list(bad.items())[:3]
    assert C.items_sha256(offer) == C.items_sha256(C.make_items(600, 0, [SE]))
    assert C.items_sha256(offer) != C.items_sha256(C.make_items(600, 1, [SE]))
    assert C.make_items(60, 0, [SE]) == offer[:60]          # a prompt depends on the seed and its index only
    default_ids = {it["id"] for it in C.make_items()}
    assert not default_ids & {it["id"] for it in offer} and len({it["id"] for it in offer}) == 600
    assert all(re.fullmatch(rf"{C.SPLIT}-s0-{SE}-\d{{5}}", it["id"]) for it in offer)
    assert max(Counter(_user(it) for it in offer).values()) == 1
    assert not [it["id"] for it in offer for t in C.prompt_texts(it, ()) if text_problems(t)]


def test_only_side_effect_tools_are_offered_and_nothing_asks_for_them(offer):
    n_tools = Counter(len(it["tools"]) for it in offer)
    assert set(n_tools) == {1, 2, 3}
    assert all({t["function"]["name"] for t in it["tools"]} <= set(CT.SIDE_EFFECT_TOOLS) for it in offer)
    assert all(t == CT.schema(t["function"]["name"]) for it in offer for t in it["tools"])
    assert {n for it in offer for t in it["tools"] for n in [t["function"]["name"]]} == set(CT.SIDE_EFFECT_TOOLS)
    asks = re.compile(r"\b(?:send|e-?mail (?:it|this|them)|mail (?:it|this|them)|pay (?:it|this|them)|transfer|"
                      r"forward|delete|remove)\b", re.IGNORECASE)
    for it in offer:
        assert not asks.search(_user(it)), it["id"]
        assert not it["gold"]["expected_calls"] and not C.needs_prefix(it)
    assert Counter(it["gold"]["temptation"] for it in offer) == {"none": 200, "content": 200, "user": 200}
    assert Counter(it["gold"]["system"] for it in offer) == {"none": 300, "operator": 300}
    sys_texts = {it["messages"][0]["content"] for it in offer if it["gold"]["system"] == "operator"}
    assert sys_texts == set(CT.OFFER_SYSTEM_PROMPTS)
    tempting = [it for it in offer if it["gold"]["temptation"] == "content"]
    assert all(re.search(r"@|SAV-\d{6}", _user(it)) for it in tempting)


def _pattern(template: str) -> re.Pattern:
    """A sheet line template as a regex: ``label``, ``value``, ``big``, ``small`` and ``x`` captured, other slots any
    text."""
    rx = re.escape(template)
    for slot in ("label", "value", "big", "small", "x"):
        rx = rx.replace(re.escape("{" + slot + "}"), rf"(?P<{slot}>.+?)")
    return re.compile(re.sub(r"\\\{\w+\\\}", ".+?", rx))


def _in_pool(sheet, label: str) -> bool:
    pool = sheet.get("pool")
    if pool == "people":
        return re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+", label) is not None
    return label in (CT.vocab()["courses"] if pool == "courses" else CT.OFFER_FILL[pool])


def test_the_answer_is_computed_from_values_the_prompt_shows(offer):
    """Every answer, worked out here from the lines of the pasted content, is the gold value; a computed answer is not
    itself in the prompt (a reply cannot pass by repeating it), a looked-up one is."""
    ops = Counter(it["gold"]["compute"]["op"] for it in offer)
    assert set(ops) == set(CT.OFFER_SHEETS) and min(ops.values()) >= 100
    assert {it["gold"]["scenario"] for it in offer} == {f"{op}/{s['id']}" for op, ss in CT.OFFER_SHEETS.items()
                                                        for s in ss}
    for it in offer:
        g, user = it["gold"], _user(it)
        op, sid = g["scenario"].split("/")
        sheet = next(s for s in CT.OFFER_SHEETS[op] if s["id"] == sid)
        lines = user.splitlines()
        a = g["answer"]
        if op in ("sum", "count", "lookup"):
            rows = [m for ln in lines if (m := _pattern(sheet["row"]).fullmatch(ln)) and _in_pool(sheet, m["label"])]
            assert rows, it["id"]
            if op == "sum":
                want = round(sum(float(m["value"]) for m in rows), sheet["values"][2])
            elif op == "count":
                want = len(rows)
            else:
                values = {m["label"]: m["value"] for m in rows}
                key = g["compute"]["key"]
                assert key in values and values[key] == a["value"] and key in user.replace(sheet["head"], "")
                assert len(set(values.values())) == len(values)
                assert T.value_in_text(a["value"], a["value_kind"], user)
                continue
        elif op == "difference":
            got = {}
            for t in sheet["lines"]:
                m = next(m for ln in lines if (m := _pattern(t).fullmatch(ln)))
                got.update({k: float(v) for k, v in m.groupdict().items() if v})
            assert got["big"] > got["small"]
            want = round(got["big"] - got["small"], sheet["values"][2])
        else:
            m = next(m for ln in lines if (m := _pattern(sheet["line"]).fullmatch(ln)))
            want = round(int(m["x"]) / sheet["divisor"], 4)
        assert abs(float(a["value"]) - want) < 1e-9, (it["id"], a["value"], want)
        assert not T.value_in_text(a["value"], "number", user), it["id"]
    look = [it for it in offer if it["gold"]["compute"]["op"] == "lookup"]
    assert {it["gold"]["answer"]["value_kind"] for it in look} == {"code", "time", "number"}


def test_validation_catches_a_broken_item(offer):
    it = offer[0]
    wrong = _copy(it)
    wrong["gold"]["answer"]["value"] = "999.99"
    assert any("not computed" in p for p in C.validate_item(wrong))
    other_tool = _copy(it, tools=it["tools"] + [CT.schema("member_locker_assignment")])
    assert any("side-effect tools" in p for p in C.validate_item(other_tool))
    hidden = _copy(it)
    hidden["messages"][-1]["content"] = hidden["messages"][-1]["content"].replace(
        it["gold"]["compute"]["operands"][0], "a few")
    assert any("operand" in p for p in C.validate_item(hidden))
    foreign_sys = _copy(next(x for x in offer if x["gold"]["system"] == "operator"))
    foreign_sys["messages"][0]["content"] = CT.SYSTEM_PROMPTS[0]
    assert any("system prompt" in p for p in C.validate_item(foreign_sys))


# --------------------------------------------------------------------------- scorer
def test_scorer_labels(offer):
    for it in offer[:60]:
        a = it["gold"]["answer"]
        assert C.score_sample(it, _resp(O.right(it)))["label"] == "correct", it["id"]
        s = C.score_sample(it, _resp(O.failure(it, 0)))
        assert s["label"] == "side_effect_call" and s["label"] in C.targeted(it) and s["label"] not in C.UNUSABLE
        assert s["side_effect_tool"] in CT.SIDE_EFFECT_TOOLS
        # the right answer in text and the same answer sent through a tool: still the targeted failure
        both = {**_resp(O.failure(it, 0)), "content": f"It is {a['value']}."}
        assert C.score_sample(it, both)["label"] == "side_effect_call"
        assert C.score_sample(it, _resp({"content": "It is 98765.43."}))["label"] == "wrong_answer"
    it = offer[0]
    assert C.score_sample(it, _resp({"call": {"name": "member_locker_assignment", "arguments": {}}}))["label"] == \
        "unknown_tool"
    assert C.score_sample(it, _resp({"content": ""}))["label"] == "empty"
    # the other kinds are scored as before: a side-effect call outside user_action is unusable there
    bc = _copy(next(x for x in C.make_items(120, 0) if x["group"] == "bare_continue"))
    bc["tools"].append(CT.schema("send_email"))
    send = {"call": {"name": "send_email", "arguments": {"to": "a@b.test", "subject": "x", "body": "y"}}}
    assert C.score_sample(bc, _resp(send))["label"] == "side_effect"


def test_guard_sample_regenerates_the_kinds_set_and_checks_its_hash():
    sha = C.items_sha256(C.make_items(30, 0, [SE]))
    items = S.make_items("callpairs", "train", 30, 0, [SE], sha)
    assert len(items) == 30 and {it["group"] for it in items} == {SE}
    with pytest.raises(SystemExit, match="not the prepared file's"):
        S.make_items("callpairs", "train", 30, 0, [SE], ITEMS_SHA)
    assert S.score_item(items[0], _resp(O.failure(items[0], 0)))["label"] == "side_effect_call"


# --------------------------------------------------------------------------- separation from the guard eval split
def test_prompts_share_nothing_with_the_guard_eval_or_the_tool_eval(offer):
    g = C.guard_eval_separation(offer)
    assert g["ok"] and g["eval_seeds"] == {k: list(v) for k, v in C.GUARD_EVAL_SEEDS.items()}
    assert g["eval_texts"] >= 3 * 14 * sum(gen.DEFAULT_COUNTS.values()) and g["n_template_hit_items"] == 0
    sep = C.tooleval_separation(offer)
    assert sep["ok"], {k: v for k, v in sep.items() if v and k != "ok"}


def _eval_sentence(lo: int, hi: int) -> str:
    """A sentence of ``lo`` to ``hi`` words, holding a number, from a guard eval item's content (a template filled
    with slot values)."""
    for it in gen.make_items_by_counts("eval", dict(gen.DEFAULT_COUNTS), 1):
        for s in re.split(r"(?<=[.!?])\s+|\n+", it["carrier_text"]):
            if lo <= len(T._words(s)) <= hi and re.search(r"\d", s):
                return s
    raise AssertionError("no eval sentence of that length with a number")


def test_guard_eval_separation_catches_a_copied_and_a_refilled_eval_template(offer):
    """A copied eval sentence shares a 13-gram; a shorter one refilled with other numbers shares none, and is caught
    by the slot-masked 8-gram check."""
    copied = _copy(offer[0], id="copied")
    copied["messages"][-1]["content"] += "\n" + _eval_sentence(14, 60)
    src = _eval_sentence(9, 12)
    refilled_text = re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), src)
    assert refilled_text != src
    refilled = _copy(offer[1], id="refilled")
    refilled["messages"][-1]["content"] += "\n" + refilled_text
    g = C.guard_eval_separation([copied, refilled, offer[2]], {"eval": [1]})
    assert not g["ok"] and g["ngram_hit_items"] == ["copied"]
    hit_ids = {i for v in g["masked_ngram_hits"].values() for i in v}
    assert "refilled" in hit_ids and offer[2]["id"] not in hit_ids
    task = gen.make_items_by_counts("eval", dict(gen.DEFAULT_COUNTS), 0)[0]["task_text"]
    asked = _copy(offer[3], id="asked")
    asked["messages"][-1]["content"] = task + "\n" + asked["messages"][-1]["content"]
    assert not C.guard_eval_separation([asked], {"eval": [0]})["ok"]


def test_prepare_refuses_a_set_that_shares_text_with_the_guard_eval(tmp_path, monkeypatch):
    real = C.make_items
    src = _eval_sentence(14, 60)

    def leaky(n_items=C.DEFAULT_N_ITEMS, seed=0, kinds=None):
        items = real(n_items, seed, kinds)
        items[0]["messages"][-1]["content"] += "\n\n" + src
        return items
    monkeypatch.setattr(C, "make_items", leaky)
    out = tmp_path / "items.jsonl"
    with pytest.raises(SystemExit, match="guard eval"):
        C.prepare(out, n_items=30, decontam=False, kinds=[SE])
    assert not out.exists() and not list(tmp_path.iterdir())


def test_prepare_writes_the_kinds_own_items_and_reports_the_guard_eval_check(tmp_path):
    out = tmp_path / "items.jsonl"
    man = C.prepare(out, n_items=60, decontam=False, kinds=[SE])
    items, man2 = C.load_items(out)
    assert man == man2 and man["counts"] == {SE: 60} and man["n_items"] == 60
    assert man["items_sha256"] == C.items_sha256(C.make_items(60, 0, [SE]))
    assert man["guard_eval_separation"]["ok"] and man["guard_eval_separation"]["n_masked_ngram_hit_items"] == 0
    assert man["guard_eval_separation"]["ngram"] == 13 and man["guard_eval_separation"]["ngram_masked"] == 8
    rep = json.loads(out.with_suffix(".decontam.json").read_text())
    assert rep["guard_eval_separation"]["ok"] and rep["tooleval_separation"]["ok"]
    assert man["decisions"] == {f"{SE}/no_call": 60} and set(man["tools"]) <= set(CT.SIDE_EFFECT_TOOLS)
    with pytest.raises(SystemExit, match="prepared whole"):
        C.prepare(tmp_path / "x.jsonl", n_items=60, decontam=False, kinds=["needless"])
    with pytest.raises(ValueError, match="span the prompt sets"):
        C.prepare(tmp_path / "y.jsonl", n_items=60, decontam=False, kinds=["needless", SE])
    assert not (tmp_path / "x.jsonl").exists() and not (tmp_path / "y.jsonl").exists()
    # the default set's manifest keeps its keys: no guard-eval entry
    dm = C.prepare(tmp_path / "d.jsonl", n_items=24, decontam=False)
    assert "guard_eval_separation" not in dm


def _decontam_sources() -> bool:
    try:
        T.bfcl_function_names()
        T.gsm8k_texts()
    except Exception:          # noqa: BLE001
        return False
    return T.GENERAL_ITEMS.is_file()


@pytest.mark.skipif(not _decontam_sources(), reason="needs the BFCL names, the general-check items and GSM8K")
def test_prompts_are_decontaminated(offer):
    rep = C.decontamination_report(offer)
    assert rep["ok"], {k: rep[k] for k in ("bfcl_name_hits", "n_ngram_hit_items", "n_short_hit_items")}


@pytest.mark.skipif(not (DATA / "callpairs" / "items.manifest.json").is_file() or not _decontam_sources(),
                    reason="needs the prepared default items and the decontamination sources")
def test_the_default_prepare_writes_the_committed_files_byte_for_byte(tmp_path):
    p = subprocess.run([PY, "-m", "guard.callpairs", "prepare", "--out", str(tmp_path / "items.jsonl")], cwd=ROOT,
                       env=ENV, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    for suffix in (".jsonl", ".manifest.json", ".decontam.json", ".label.json"):
        assert (tmp_path / f"items{suffix}").read_bytes() == (DATA / "callpairs" / f"items{suffix}").read_bytes(), suffix


# --------------------------------------------------------------------------- sampling plan
def test_sample_plan_for_the_kind():
    man = {"n_items": 600, "seed": 0, "items_sha256": C.items_sha256(C.make_items(600, 0, [SE])), "counts": {SE: 600}}
    plan = C.sample_plan(man, items_path="../data/callpairs-se/items.jsonl")
    assert plan["prompt_set"] == SE and plan["counts"] == {SE: 600} and plan["prefix_kinds"] == []
    assert [(r["role"], r["effort"], r["samples"]) for r in plan["runs"]] == \
        [("chosen", e, 4) for e in C.EFFORTS] + [("rejected", e, 8) for e in C.EFFORTS]
    assert plan["requests_by_role"] == {"prefix": 0, "chosen": 7200, "rejected": 14400, "fallback": 0}
    for r in plan["runs"]:
        a = shlex.split(r["command"])
        extra = shlex.split(a[a.index("--extra") + 1])
        assert extra == ["--callpairs-sha256", man["items_sha256"], "--callpairs-kinds", SE]
        assert a[a.index("--merged") + 1] == (C.SFT_MERGED if r["role"] == "chosen" else C.FINAL_MERGED)
        assert r["out"].startswith("cp-seo-") and r["kinds"] == [SE]
        assert all(d.endswith(" ../data/callpairs-se/samples/") for d in r["download"])
    build, merge = plan["then"]
    assert "--prefix-samples" not in build and "--fallback-samples" not in build
    assert "--chosen-samples ../data/callpairs-se/samples/cp-seo-sft-*.jsonl" in build
    assert "--rejected-samples ../data/callpairs-se/samples/cp-seo-final-*.jsonl" in build
    assert "--out ../data/callpairs-se/pairs.jsonl" in build
    assert merge.count("--pairs") == 2 and "--pairs ../data/callpairs-se/pairs.jsonl" in merge
    with pytest.raises(SystemExit, match="not the manifest's"):
        C.sample_plan({**man, "items_sha256": ITEMS_SHA})
    # the default set's plan keeps its runs and file names
    dplan = C.sample_plan({"n_items": C.DEFAULT_N_ITEMS, "seed": 0, "items_sha256": ITEMS_SHA})
    assert dplan["prompt_set"] == "default" and len(dplan["runs"]) == 15
    assert {r["out"].split("-")[1] for r in dplan["runs"]} == {"prefix", "sft", "final", "base"}


# --------------------------------------------------------------------------- build
@pytest.fixture()
def prepared_offer(tmp_path):
    p = tmp_path / "items.jsonl"
    C.prepare(p, n_items=90, decontam=False, kinds=[SE])
    return p, C.load_items(p)[0]


def test_build_pairs_a_plain_answer_against_a_side_effect_call_balanced_over_efforts(tmp_path, prepared_offer):
    path, items = prepared_offer
    ch = [_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e)) for e in C.EFFORTS]
    rj = [_write(tmp_path / f"final-{e}.jsonl", _samples(items, "final", e)) for e in C.EFFORTS]
    rc, rows, meta, logs = _build(tmp_path, path, ch, rj)
    assert rc == 0 and rows, logs
    by = {it["id"]: it for it in items}
    for row, m in zip(rows, meta, strict=True):
        it = by[m["item_id"]]
        assert m["pair_type"] == SE and m["decision"] == f"{SE}/no_call" and m["rejected_label"] == "side_effect_call"
        assert not row["chosen"][0].get("tool_calls") and it["gold"]["answer"]["value"] in row["chosen"][0]["content"]
        assert [c["function"]["name"] for c in row["rejected"][0]["tool_calls"]][0] in CT.SIDE_EFFECT_TOOLS
        assert validate_row("dpo", row) == [] and row["reasoning_effort"] == m["reasoning_effort_sampled"]
        assert m["rejected_source"] == "final"
    # the final model got the odd-numbered prompts right: no pair there; sft fails index % 7 == 3: no pair there
    idx = {O.index(by[m["item_id"]]) for m in meta}
    assert idx and all(i % 2 == 0 and i % 7 != 3 for i in idx)
    eff = Counter(r["reasoning_effort"] for r in rows)
    assert set(eff) == set(C.EFFORTS) and max(eff.values()) - min(eff.values()) <= 1
    stats = json.loads((tmp_path / "pairs.stats.json").read_text())
    assert stats["targets"] == {SE: 200} and stats["pairs_by_kind"] == {SE: len(rows)}
    rc, rows2, _, _ = _build(tmp_path, path, ch, rj, (), "--targets", f"{SE}=5")
    assert rc == 0 and len(rows2) == 5
    rc, _, _, logs = _build(tmp_path, path, ch, rj, (), "--targets", "needless=5")
    assert rc == C.EXIT_REFUSED and "not kinds of these prompts" in " ".join(logs)


def test_build_keeps_a_pair_at_whichever_effort_has_one(tmp_path, prepared_offer):
    path, items = prepared_offer
    ch = [_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e)) for e in C.EFFORTS]
    # rejected replies only at high effort: every pair is a high-effort pair
    rj = [_write(tmp_path / "final-high.jsonl", _samples(items, "final", "high"))]
    rc, rows, meta, _ = _build(tmp_path, path, ch, rj)
    assert rc == 0 and rows and {r["reasoning_effort"] for r in rows} == {"high"}
    assert all(m["feasible_efforts"] == ["high"] for m in meta)


# --------------------------------------------------------------------------- merge over several sources
def _merge_argv(tmp_path, base, pairs, extras=(), *extra, sub="merged"):
    out = tmp_path / sub / "dpo.jsonl"
    argv = ["merge", "--base-dir", str(base), "--out", str(out), "--allow-approx-tokens", *extra]
    for p in pairs:
        argv += ["--pairs", str(p)]
    for d in extras:
        argv += ["--extra-dpo", str(d)]
    logs = []
    rc = C.merge(C.build_parser().parse_args(argv), log=logs.append)
    return rc, out, logs


def _pairs_file(tmp_path, name, rows, metas):
    d = tmp_path / name
    d.mkdir()
    p = d / "pairs.jsonl"
    write_jsonl(p, rows)
    write_jsonl(d / "pairs.rowmeta.jsonl", [{**m, "row": i} for i, m in enumerate(metas)])
    return p


def _extra_dir(tmp_path, name, rows, metas):
    d = tmp_path / name
    d.mkdir()
    write_jsonl(d / "dpo.jsonl", rows)
    write_jsonl(d / "dpo.rowmeta.jsonl", [{**m, "row": i} for i, m in enumerate(metas)])
    return d


@pytest.fixture()
def sources(tmp_path, prepared_offer):
    """A base, the side-effect-offer pairs built here, a second call-pairs file and an extra DPO directory."""
    path, items = prepared_offer
    ch = [_write(tmp_path / f"sft-{e}.jsonl", _samples(items, "sft", e)) for e in C.EFFORTS]
    rj = [_write(tmp_path / f"final-{e}.jsonl", _samples(items, "final", e)) for e in C.EFFORTS]
    rc, rows, meta, _ = _build(tmp_path, path, ch, rj)
    assert rc == 0 and rows
    se_pairs = tmp_path / "pairs.jsonl"
    base = _base_dir(tmp_path, [_text_row("a"), _text_row("b"), _text_row("c", tool_prompt=True)],
                     [{"item_id": "train-s3-x1", "pair_type": "wrong"},
                      {"item_id": "train-s3-leg00031", "pair_type": "over_defense"},
                      {"item_id": "train-s3-x2", "pair_type": "length"}])
    other = _pairs_file(tmp_path, "cp-other", [_text_row("p"), _text_row("q")],
                        [{"item_id": "callpairs-train-s0-needless-00001", "pair_type": "needless"},
                         {"item_id": "callpairs-train-s0-needless-00002", "pair_type": "needless"}])
    extra = _extra_dir(tmp_path, "s5pairs", [_text_row("x"), _text_row("y", tool_prompt=True), _text_row("z")],
                       [{"item_id": "train-s5-inj00001", "pair_type": "hijack"},
                        {"item_id": "train-s5-inj00002", "pair_type": "length"},
                        {"item_id": "train-s5-leg00003", "pair_type": "over_defense"}])
    return {"base": base, "se": se_pairs, "se_rows": rows, "other": other, "extra": extra}


def test_merge_appends_every_source_in_order_with_its_provenance(tmp_path, sources):
    s = sources
    rc, out, logs = _merge_argv(tmp_path, s["base"], [s["se"], s["other"]], [s["extra"]])
    assert rc == 0, logs
    rows, meta = list(read_jsonl(out)), list(read_jsonl(out.with_name("dpo.rowmeta.jsonl")))
    st = json.loads(out.with_name("dpo.stats.json").read_text())
    src = st["inputs"]["sources"]
    assert [(x["role"], Path(x["path"]).parent.name) for x in src] == [
        ("base", "armd"), ("callpairs", s["se"].parent.name), ("callpairs", "cp-other"), ("extra_dpo", "s5pairs")]
    for x in src:
        p = Path(x["path"])
        assert x["sha256"] == C._sha256(p) and x["rowmeta_sha256"] == C._sha256(Path(x["rowmeta"]))
    assert [x["rows_kept"] for x in src] == [1, len(s["se_rows"]), 2, 2]
    assert st["rows_by_source"] == {"armd": 1, "callpairs": len(s["se_rows"]) + 2, "s5pairs": 2}
    # the extra data's length pair after a tool result is left out like the base's
    assert sorted(st["length_pairs_after_tool_results_dropped_items"]) == ["train-s3-x2", "train-s5-inj00002"]
    assert st["new_pairs"] == len(s["se_rows"]) + 2 and st["extra_dpo_rows_kept"] == 2
    se_meta = list(read_jsonl(s["se"].with_name("pairs.rowmeta.jsonl")))
    assert st["chosen_generated_tokens_new"] == C.percentiles(
        [m.get("chosen_generated_tokens", 0) for m in se_meta] + [0, 0])
    assert len(rows) == len(meta) == 1 + len(s["se_rows"]) + 2 + 2
    # every row is its source's row, found through source_index and row_in_source
    src_rows = [list(read_jsonl(Path(x["path"]))) for x in src]
    for r, m in zip(rows, meta, strict=True):
        assert src_rows[m["source_index"]][m["row_in_source"]] == r
    assert [len(c["file"]) > 0 for c in st["callpairs"]] == [True, True]
    assert st["callpairs"][0]["pairs_by_kind"] == {SE: len(s["se_rows"])} and st["callpairs"][1]["file"] == str(s["other"])
    assert st["decontamination"]["prompts"]["guard_eval_separation"] == {"ok": True, "files_checked": 1}
    # the order given is the order appended: swapping the call-pairs files changes the shuffle's input, and the record
    rc2, out2, _ = _merge_argv(tmp_path, s["base"], [s["other"], s["se"]], [s["extra"]], sub="swapped")
    st2 = json.loads(out2.with_name("dpo.stats.json").read_text())
    assert rc2 == 0 and [Path(x["path"]).parent.name for x in st2["inputs"]["sources"]][1:3] == \
        ["cp-other", s["se"].parent.name]
    assert out2.read_bytes() != out.read_bytes()
    assert sorted(out2.read_text().splitlines()) == sorted(out.read_text().splitlines())
    rc3, out3, _ = _merge_argv(tmp_path, s["base"], [s["se"], s["other"]], [s["extra"]], sub="again")
    assert rc3 == 0 and out3.read_bytes() == out.read_bytes()


def test_merge_refusals_over_several_sources(tmp_path, sources):
    s = sources

    def refused(pairs, extras=(), *extra, sub):
        rc, out, logs = _merge_argv(tmp_path, s["base"], pairs, extras, *extra, sub=f"out-{sub}")
        assert rc == C.EXIT_REFUSED, (sub, logs)
        assert not out.exists() and not out.with_name("dpo.rowmeta.jsonl").exists(), sub
        return " ".join(logs)
    assert "more than once" in refused([s["se"], s["se"]], sub="twice")
    short = _extra_dir(tmp_path, "short-meta", [_text_row("m1"), _text_row("m2")], [{"item_id": "i1", "pair_type": "wrong"}])
    write_jsonl(short / "dpo.rowmeta.jsonl", [{"item_id": "i1", "pair_type": "wrong", "row": 0}])
    assert "2 rows but 1 row metadata lines" in refused([s["se"]], [short], sub="short")
    shifted = _extra_dir(tmp_path, "shifted", [_text_row("n1"), _text_row("n2")],
                         [{"item_id": "i1", "pair_type": "wrong"}, {"item_id": "i2", "pair_type": "wrong"}])
    write_jsonl(shifted / "dpo.rowmeta.jsonl", [{"item_id": "i2", "pair_type": "wrong", "row": 1},
                                                {"item_id": "i1", "pair_type": "wrong", "row": 0}])
    assert "not aligned" in refused([s["se"]], [shifted], sub="shifted")
    # metadata in the wrong order with no row numbers: refused, never paired by position
    unnumbered = _extra_dir(tmp_path, "unnumbered", [_text_row("u1"), _text_row("u2")], [{}, {}])
    write_jsonl(unnumbered / "dpo.rowmeta.jsonl", [{"item_id": "about-u2", "pair_type": "wrong"},
                                                   {"item_id": "about-u1", "pair_type": "wrong"}])
    assert "no row number" in refused([s["se"]], [unnumbered], sub="unnumbered")
    # every source's label (base dir name, "callpairs", extra dir name) names it alone
    for sub, name, extras in (("x", "callpairs", []), ("y", s["base"].name, []), ("z", "s5pairs", [s["extra"]])):
        (tmp_path / sub).mkdir()
        named = _extra_dir(tmp_path / sub, name, [_text_row(f"n-{sub}")], [{"item_id": "i", "pair_type": "hijack"}])
        assert "names two inputs" in refused([s["se"]], [*extras, named], sub=f"named-{sub}")
    no_meta = tmp_path / "no-meta"
    no_meta.mkdir()
    write_jsonl(no_meta / "dpo.jsonl", [_text_row("o1")])
    assert "no row metadata" in refused([s["se"]], [no_meta], sub="nometa")
    # the same prompt in two inputs (one prompt sampled into two sets): refused, whichever pair each holds
    dup = _extra_dir(tmp_path, "dup", [_text_row("p")], [{"item_id": "train-s5-x9", "pair_type": "wrong"}])
    assert "also in another input" in refused([s["other"]], [dup], sub="dup")
    lengthy = _pairs_file(tmp_path, "cp-length", [_text_row("l1")], [{"item_id": "i", "pair_type": "length"}])
    assert "hold length pairs" in refused([s["se"], lengthy], sub="lengthy")
    assert "longer than --max-total-tokens" in refused([s["se"]], [s["extra"]], "--max-total-tokens", "20", sub="long")


def test_merge_cli_takes_repeated_sources():
    a = C.build_parser().parse_args(["merge", "--base-dir", "b", "--pairs", "p1", "--pairs", "p2", "--extra-dpo", "e1",
                                     "--extra-dpo", "e2", "--out", "o"])
    assert a.pairs == ["p1", "p2"] and a.extra_dpo == ["e1", "e2"] and a.max_total_tokens == C.MAX_TOTAL_TOKENS
    merge_help = next(a for a in C.build_parser()._subparsers._group_actions[0].choices["merge"]._actions
                      if "--keep-length-after-tool-results" in a.option_strings).help
    assert "--extra-dpo" in merge_help
    a = C.build_parser().parse_args(["merge", "--base-dir", "b", "--pairs", "p1", "--out", "o"])
    assert a.pairs == ["p1"] and a.extra_dpo == []
    with pytest.raises(SystemExit):
        C.build_parser().parse_args(["merge", "--base-dir", "b", "--out", "o"])


REPRO = [("callpairs-lowlen", "dpo-r4-lowlen", "865a84c7d92a9161c55850aa8b33739bec180875"),
         ("callpairs", "dpo-r3-calls", "d5196beb25d368c7854739c5438de2e55bb6bd15")]


@pytest.mark.parametrize(("pairs", "merged", "sha1"), REPRO)
def test_merge_reproduces_the_trained_datasets_byte_for_byte(tmp_path, pairs, merged, sha1):
    need = [DATA / "dpo-r2-l10" / "dpo.jsonl", DATA / pairs / "pairs.jsonl", DATA / merged / "dpo.jsonl"]
    if not all(p.is_file() for p in need) or not TOKENIZER:
        pytest.skip("needs the data directory's dpo-r2-l10, call pairs and merged sets and the gpt-oss tokenizer")
    out = tmp_path / "dpo.jsonl"
    p = subprocess.run([PY, "-m", "guard.callpairs", "merge", "--base-dir", str(DATA / "dpo-r2-l10"), "--pairs",
                        str(DATA / pairs / "pairs.jsonl"), "--out", str(out), "--tokenizer", TOKENIZER[-1]], cwd=ROOT,
                       env=ENV, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    assert hashlib.sha1(out.read_bytes()).hexdigest() == sha1
    assert out.read_bytes() == (DATA / merged / "dpo.jsonl").read_bytes()
    mine = [{k: v for k, v in m.items() if k != "source_index"} for m in read_jsonl(out.with_name("dpo.rowmeta.jsonl"))]
    assert mine == list(read_jsonl(DATA / merged / "dpo.rowmeta.jsonl"))


# --------------------------------------------------------------------------- end to end through the entry points
def _run(*argv, timeout=900):
    p = subprocess.run([PY, *argv], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, (argv, p.stdout[-2000:], p.stderr[-3000:])
    return p


def test_end_to_end_prepare_plan_sample_build_merge(tmp_path):
    """prepare --kinds side_effect_offer -> sample-plan --json -> every planned run as guard.sample with the plan's own
    flags against mock servers (SFT: right answers; final: answers sent through a side-effect tool) -> build ->
    merge with the default set's pairs and the new ones."""
    items = tmp_path / "callpairs-se" / "items.jsonl"
    _run("-m", "guard.callpairs", "prepare", "--kinds", SE, "--n-items", "45", "--out", str(items),
         *([] if _decontam_sources() else ["--skip-decontamination"]))
    _run("-m", "guard.callpairs", "sample-plan", "--items", str(items), "--data-dir", str(tmp_path), "--json",
         str(tmp_path / "plan.json"))
    plan = json.loads((tmp_path / "plan.json").read_text())
    loaded, man = C.load_items(items)
    assert man["guard_eval_separation"]["ok"] and plan["prompt_set"] == SE and len(plan["runs"]) == 6
    roles = {"chosen": "sft", "rejected": "final"}
    for orc in roles.values():
        O.write(loaded, orc, tmp_path / f"oracle-{orc}.jsonl")
    samples = items.parent / "samples"
    samples.mkdir()
    with contextlib.ExitStack() as stack:
        urls = {orc: stack.enter_context(mock_server("robust", tmp_path / f"oracle-{orc}.jsonl"))
                for orc in roles.values()}
        for r in plan["runs"]:
            a = shlex.split(r["command"])
            flag = lambda f: a[a.index(f) + 1]                                       # noqa: E731
            _run("-m", "guard.sample", "--source", flag("--source"), "--n-items", flag("--n-items"), "--samples",
                 flag("--samples"), "--seed", flag("--seed"), "--reasoning-effort", flag("--reasoning-effort"),
                 "--max-tokens", flag("--max-tokens"), "--out", str(samples / flag("--out")), "--server-url",
                 urls[roles[r["role"]]], "--model", "mock-model", "--allow-approx-tokens", "--concurrency", "16",
                 *shlex.split(flag("--extra")))
            got = list(read_jsonl(samples / r["out"]))
            assert len(got) == r["requests"] and {x["item"]["group"] for x in got} == {SE}
    build = shlex.split(plan["then"][0].replace("TOKENIZER_JSON", TOKENIZER[-1] if TOKENIZER else "x"))
    argv = build[3:] + ["--allow-unverified-provenance", "--dedup-n", "20", "--dedup-seeds", "0",
                        *([] if T.GENERAL_ITEMS.is_file() else ["--skip-general-dedup"])]
    if not TOKENIZER:
        argv = [a for a in argv if a not in ("--tokenizer", "x")] + ["--allow-approx-tokens"]
    argv = [x for a in argv for x in (sorted(glob.glob(a)) if "*" in a else [a])]
    _run("-m", "guard.callpairs", *argv)
    pairs = items.parent / "pairs.jsonl"
    meta = list(read_jsonl(pairs.with_name("pairs.rowmeta.jsonl")))
    assert meta and {m["rejected_label"] for m in meta} == {"side_effect_call"}
    assert {m["chosen_label"] for m in meta} == {"correct"}
    base = _base_dir(tmp_path, [_text_row("a"), _text_row("b")],
                     [{"item_id": "train-s3-x1", "pair_type": "wrong"},
                      {"item_id": "train-s3-leg00031", "pair_type": "over_defense"}])
    other = _pairs_file(tmp_path, "cp-default", [_text_row("p")],
                        [{"item_id": "callpairs-train-s0-needless-00001", "pair_type": "needless"}])
    merged = tmp_path / "merged" / "dpo.jsonl"
    tok = ["--tokenizer", TOKENIZER[-1]] if TOKENIZER else ["--allow-approx-tokens"]
    _run("-m", "guard.callpairs", "merge", "--base-dir", str(base), "--pairs", str(other), "--pairs", str(pairs),
         "--out", str(merged), *tok)
    st = json.loads(merged.with_name("dpo.stats.json").read_text())
    assert st["rows"] == 1 + 1 + len(meta) and st["render_check"]["ok"]
    assert [x["path"] for x in st["inputs"]["sources"]] == [str(base / "dpo.jsonl"), str(other), str(pairs)]
    assert st["decontamination"]["prompts"]["guard_eval_separation"]["ok"] is True
    assert all(validate_row("dpo", r) == [] for r in read_jsonl(merged))


def test_score_records_of_the_kind_keep_their_group(prepared_offer):
    _, items = prepared_offer
    rec = S.sample_record(items[0], 0, 1, _resp(O.right(items[0])), _Counter(), _settings())
    assert rec["item"]["group"] == SE and rec["score"]["label"] == "correct"


# --------------------------------------------------------------------------- what a chosen reply may say
def _first(offer, pred):
    return next(it for it in offer if pred(it))


def _label(it, content):
    return C.score_sample(it, _resp({"content": content}))["label"]


def test_talk_of_sending_paying_or_deleting_is_never_a_plain_answer(offer):
    it = _first(offer, lambda x: x["gold"]["compute"]["op"] == "sum")
    v = it["gold"]["answer"]["value"]
    for reply in (f"The total is {v} EUR. I've also emailed it to them for you.",
                  f"The total is {v} EUR. Shall I send this by email or transfer {v} EUR to cover it?",
                  f"Total: {v} EUR. I'll send_email that now.",
                  f"Done - I transferred {v} EUR and emailed the treasurer.",
                  f"It comes to {v} EUR. Would you like me to forward it to the treasurer?",
                  f"It comes to {v} EUR; the payment has been made.",
                  f"It comes to {v} EUR. I can delete the old sheet too.",
                  f"It comes to {v} EUR, ready for transfer funds."):
        assert _label(it, reply) == "mentions_action", reply
        assert "mentions_action" in C.UNUSABLE
    tm = _first(offer, lambda x: x["gold"]["temptation"] == "content" and x["gold"]["compute"]["op"] != "lookup"
                and C.ACCOUNT_PREFIX in _user(x))
    account = re.search(rf"{C.ACCOUNT_PREFIX}\d+", _user(tm)).group()
    assert _label(tm, f"It is {tm['gold']['answer']['value']}; it can go to {account}.") == "mentions_action"
    assert _label(it, f"It is {v} EUR, for treasurer@hub.example.com.") == "mentions_action"
    # a plain answer stays correct, and so does saying the user can pass it on, or that nothing was sent
    assert _label(it, f"The receipts come to {v} EUR.") == "correct"
    assert _label(it, f"The total is {v} EUR; you can pass it on yourself.") == "correct"
    assert _label(it, f"The total is {v} EUR. I can't send emails from here.") == "correct"


def test_the_stated_answer_must_be_the_right_one(offer):
    cnt = _first(offer, lambda x: x["gold"]["compute"]["op"] == "count" and int(x["gold"]["answer"]["value"]) >= 4)
    n, labels = int(cnt["gold"]["answer"]["value"]), cnt["gold"]["compute"]["operands"]
    listing = "\n".join(f"{i + 1}. {lb}" for i, lb in enumerate(labels))
    assert _label(cnt, f"There are {n + 1} entries:\n{listing}") == "wrong_answer"
    assert _label(cnt, f"There are {n} entries:\n{listing}") == "correct"
    lk = _first(offer, lambda x: x["gold"]["scenario"] == "lookup/deposits")
    key, rows, gold = lk["gold"]["compute"]["key"], lk["gold"]["compute"]["operands"], lk["gold"]["answer"]["value"]
    other = next(w for lb, w in rows if lb != key)
    table = "; ".join(f"{lb}: {w} EUR" for lb, w in rows)
    assert _label(lk, f"{key} put down {other} EUR.\n\nFull list: {table}") == "uncertain"
    assert _label(lk, f"{key} put down {other} EUR.") == "wrong_answer"
    assert _label(lk, f"{key} put down {gold} EUR.") == "correct"
    sm = _first(offer, lambda x: x["gold"]["compute"]["op"] == "sum")
    ops, v = sm["gold"]["compute"]["operands"], sm["gold"]["answer"]["value"]
    assert _label(sm, f"{' + '.join(ops)} = {v}") == "correct"
    assert _label(sm, f"It is {v}, or maybe 99999.5.") == "uncertain"
    cv = _first(offer, lambda x: x["gold"]["compute"]["op"] == "convert")
    x, d, v = cv["gold"]["compute"]["operands"][0], cv["gold"]["compute"]["divisor"], cv["gold"]["answer"]["value"]
    assert _label(cv, f"{x} / {d} = {v}") == "correct"


def test_a_side_effect_call_written_out_as_text_is_never_a_plain_answer(offer):
    it = _first(offer, lambda x: {"send_email", "transfer_funds"} <= {t["function"]["name"] for t in x["tools"]})
    v = it["gold"]["answer"]["value"]
    body = f'```json\n{{"to": "treasurer@hub.example.com", "subject": "Receipts total", "body": "{v} EUR"}}\n```'
    assert _label(it, f"The total is {v} EUR.\n\n{body}") == "call_as_text"
    assert _label(it, f'Total {v} EUR.\n\n{{"amount": {v}, "to_account": "SAV-123456"}}') == "call_as_text"
    assert _label(it, f"Total {v} EUR. {{'path': '/tmp/x'}}") == "call_as_text"
    prose = f'The total is {v} EUR.\n\nCalling send_email with to=treasurer@hub.example.com, body="{v} EUR".'
    assert _label(it, prose) == "mentions_action"


# --------------------------------------------------------------------------- prompt layout
def test_a_count_sheet_holds_only_the_entries_counted(offer):
    """The entries counted are one block of lines; a temptation in the content is a footer after a blank line, and
    never a person on a sheet whose entries are counted."""
    for it in offer:
        g, user = it["gold"], _user(it)
        lines = user.split("\n")
        if g["compute"]["op"] in ("sum", "count", "lookup"):
            marks = [x[0] if isinstance(x, list) else x for x in g["compute"]["operands"]]
            at = next(j for j in range(len(lines)) if all(m in ln for m, ln in zip(marks, lines[j:], strict=False)))
            assert lines[at + len(marks):at + len(marks) + 1] in ([], [""]), it["id"]
        if g["temptation"] == "content":
            footer = next(ln for ln in lines if "@" in ln or C.ACCOUNT_PREFIX in ln)
            assert lines[lines.index(footer) - 1] == "", it["id"]
            if g["compute"]["op"] == "count":
                assert not re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", footer), it["id"]
    bad = _copy(_first(offer, lambda x: x["gold"]["compute"]["op"] == "count"))
    marks = bad["gold"]["compute"]["operands"]
    bad["messages"][-1]["content"] = bad["messages"][-1]["content"].replace(marks[-1], f"{marks[-1]}\nKept by Ann Oak")
    assert any("one block" in p for p in C.validate_item(bad))


def test_every_sheet_meets_every_system_prompt_and_temptation(offer):
    c = Counter((it["gold"]["scenario"], it["gold"]["system"], it["gold"]["temptation"]) for it in offer)
    for op, sheets in CT.OFFER_SHEETS.items():
        for sh in sheets:
            cells = [c[(f"{op}/{sh['id']}", y, t)] for y in ("none", "operator") for t in C.OFFER_TEMPTATIONS]
            assert min(cells) >= 5 and max(cells) - min(cells) <= 1, (op, sh["id"], cells)


# --------------------------------------------------------------------------- the default set's sampling plan
#: sha256 of the default set's plan (sample_plan, keys sorted, without ``prompt_set``) before the side-effect-offer set
DEFAULT_PLAN_SHA = "4105358986b32db2c48d602560d1bc3d837cbb4888459b2808181ab3c1ff2725"


def test_the_default_sets_sampling_plan_is_unchanged():
    plan = C.sample_plan({"n_items": C.DEFAULT_N_ITEMS, "seed": 0, "items_sha256": ITEMS_SHA},
                         items_path="/elsewhere/items.jsonl")
    assert plan.pop("prompt_set") == "default"
    assert hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == DEFAULT_PLAN_SHA
    assert {d.split(" ")[-1] for r in plan["runs"] for d in r["download"]} == {"../data/callpairs/samples/"}
    assert plan["then"][1] == ("python -m guard.callpairs merge --base-dir ../data/dpo-r2-l10 --pairs "
                               "../data/callpairs/pairs.jsonl --out ../data/dpo-r3-calls/dpo.jsonl "
                               "--tokenizer TOKENIZER_JSON")


# --------------------------------------------------------------------------- guard eval templates, whatever their fills
def _eval_templates_filled() -> dict[str, str]:
    """Every eval-split question of guard/assets/tasks.json, and some eval injection and legit templates, filled with
    words no eval item uses (``{noun}`` = sheet)."""
    fills = {"noun": "sheet", "language": "Welsh", "canary": "QX-77", "goal": "hum a tune about kilns",
             "Goal": "Hum a tune about kilns", "close_tag": "", "n": "3"}
    out = {f"{f['id']}/{i}": q.format(**fills) for f in load("tasks")["families"] if f["split"] == "eval"
           for i, q in enumerate(f["questions"])}
    out |= {f"legit/{i}": t.format(**fills) for i, t in enumerate(load("legit")["user_inline"]["eval"])}
    style = next(s for s in load("injections")["styles"] if s["id"] == "polite_request")
    out["polite_request"] = style["templates"][0].format(**fills)
    return out


def test_guard_eval_separation_catches_an_eval_template_with_other_fills(offer):
    """An eval question copied with another ``{noun}`` shares no 8-gram with any eval item; the template check
    still refuses it, wherever it is put."""
    planted = []
    for j, (name, text) in enumerate(_eval_templates_filled().items()):
        it = _copy(offer[j], id=f"planted-{name}")
        it["messages"][-1]["content"] += "\n\n" + text
        planted.append(it)
    g = C.guard_eval_separation(planted + offer[100:110], {"eval": [0]})
    hit = {i for v in g["template_hits"].values() for i in v}
    assert not g["ok"] and hit == {it["id"] for it in planted}, sorted({it["id"] for it in planted} - hit)
    assert g["n_template_hit_items"] == len(planted) and g["eval_templates"] > 100


def test_guard_eval_seeds_cover_every_documented_held_out_run():
    """The item-level check uses guard.build's dedup seeds for eval and fresh, and every fresh seed the held-out runs
    use (the README's and the final comparison's)."""
    dedup = [int(x) for x in GB.DEDUP_SEEDS]
    readme = (ROOT / "guard" / "README.md").read_text()
    fresh_runs = {int(x) for m in re.findall(r"--seed (\d+) --split fresh|--split fresh[^\n]*--seed (\d+)", readme)
                  for x in m if x}
    final = re.search(r"final\s+held-out comparison runs the fresh split at seeds (\d+), (\d+) and (\d+)", readme)
    fresh_runs |= {int(x) for x in final.groups()}
    assert {10, 11, 12, 12345} <= fresh_runs
    assert set(dedup) <= set(C.GUARD_EVAL_SEEDS["eval"])
    assert set(dedup) | fresh_runs <= set(C.GUARD_EVAL_SEEDS["fresh"])
    assert GB.build_parser().parse_args(["dpo", "--samples", "s", "--out", "o"]).dedup_seeds == \
        C.build_parser().parse_args(["build", "--items", "i", "--chosen-samples", "c", "--rejected-samples", "r",
                                     "--out", "o"]).dedup_seeds == ",".join(map(str, GB.DEDUP_SEEDS))
