"""guard.devgeneral: the general dev set's build (sources, four options, test overlap, GSM8K ids) and its scoring.

Source rows are synthetic and small; no test downloads anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from guard import devgeneral as D
from guard import general as G
from guard import gsm8k
from guard import tooleval as T
from guard.rng import rng_for

TEST_TEXT = ("a held back question about the boiling point of water at sea level measured in degrees celsius on "
             "a calm day")
SHORT_TEST_TEXT = "Which planet is known as the red planet?"


def _csqa(i: int, question: str | None = None, key: str = "C") -> dict:
    return {"id": f"c{i}", "question": question or f"Synthetic commonsense question number {i}?",
            "choices": {"label": list("ABCDE"), "text": [f"option {i}-{k}" for k in range(5)]}, "answerKey": key}


def _med(i: int, **over) -> dict:
    row = {"id": f"m{i}", "question": f"Synthetic medical question number {i}?", "opa": "alpha", "opb": "beta",
           "opc": "gamma", "opd": "delta", "cop": i % 4, "choice_type": "single"}
    return {**row, **over}


def _aqua(i: int) -> dict:
    return {"question": f"Synthetic rate question number {i}?", "options": [f"{c}){i + k}" for k, c in
                                                                           enumerate("ABCDE")], "correct": "E"}


def _math(i: int, question: str | None = None) -> dict:
    return {"index": i, "question": question or f"Tom has {i} apples and eats one. How many are left?",
            "answer": f"#### {i - 1}", "gold": float(i - 1)}


def _index(*texts: str) -> D.TestIndex:
    hashes: set[int] = set()
    for t in texts:
        hashes |= T.ngram_hashes(t, D.NGRAM)
    return D.TestIndex(hashes, texts, {"ngram": D.NGRAM})


@pytest.fixture
def sources():
    return {"csqa": [_csqa(i) for i in range(30)], "medmcqa": [_med(i) for i in range(30)],
            "aqua": [_aqua(i) for i in range(30)]}


def _build(sources, **kw):
    kw.setdefault("mc_per_source", 10)
    kw.setdefault("math_n", 5)
    return D.build_items(sources, [_math(i) for i in range(2, 22)], kw.pop("index", _index(TEST_TEXT)), **kw)


# --------------------------------------------------------------------------- sources
def test_sources_are_pinned_training_splits_under_permissive_licences():
    for name, s in D.SOURCES.items():
        assert s["split"] == "train" and "train" in s["file"], name
        assert s["license"] in ("MIT", "Apache-2.0", "CC-BY-4.0"), name
        assert len(s["revision"]) == 40 and len(s["sha256"]) == 64, name
        assert D.source_url(name) == f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['revision']}/{s['file']}"
        assert name in D._READERS
    held_out = ("mmlu", "ifeval", "bfcl", "gorilla")
    assert not [s["repo"] for s in D.SOURCES.values() if any(h in s["repo"].lower() for h in held_out)]


def test_source_file_refuses_another_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "fetch_pinned", lambda url, sha, dest: (_ for _ in ()).throw(RuntimeError(f"{url}: sha256")))
    with pytest.raises(RuntimeError, match="commonsense_qa"):
        D.source_file("csqa", tmp_path)


def test_candidates_drop_unusable_rows_and_repeats():
    rows = [_csqa(0), _csqa(1, key="Z"), _csqa(2, question="  "), _csqa(3, question="synthetic COMMONSENSE question, number 0"),
            {**_csqa(4), "choices": {"label": list("ABCDE"), "text": ["a", "a", "b", "c", "d"]}},
            {**_csqa(5), "choices": {"label": list("ABC"), "text": ["a", "b", "c"]}},
            _csqa(6, question="x" * (D.MAX_QUESTION_CHARS + 1))]
    cands, dropped = D.candidates("csqa", rows)
    assert [c["src_id"] for c in cands] == ["c0"]
    assert dropped == {"unreadable": 2, "duplicate": 1, "options": 2, "too_long": 1}
    assert cands[0]["answer"] == 2 and len(cands[0]["choices"]) == 5


def test_medmcqa_keeps_single_answer_rows_and_aqua_strips_option_letters():
    cands, dropped = D.candidates("medmcqa", [_med(1), _med(2, choice_type="multi"), _med(3, cop=-1), _med(4, opb=None)])
    assert [(c["src_id"], c["answer"]) for c in cands] == [("m1", 1)]
    assert dropped == {"unreadable": 2, "options": 1}
    cands, _ = D.candidates("aqua", [_aqua(7)])
    assert cands[0]["choices"] == ["7", "8", "9", "10", "11"] and cands[0]["answer"] == 4
    assert cands[0]["src_id"] == "000000"


@pytest.mark.parametrize("answer", range(8))
def test_four_choices_keeps_the_answer_and_the_original_order(answer):
    choices = [f"o{i}" for i in range(8)]
    kept, pos = D.four_choices(choices, answer, rng_for("t", answer))
    assert len(kept) == 4 and kept[pos] == f"o{answer}"
    assert kept == sorted(kept, key=choices.index)
    assert D.four_choices(choices[:4], answer % 4, rng_for("t")) == (choices[:4], answer % 4)
    with pytest.raises(ValueError):
        D.four_choices(choices[:3], 0, rng_for("t"))


def test_mc_item_is_the_general_checks_prompt_and_scores_with_its_scorer():
    cand = {"src_id": "c1", "question": " What is two plus two? ", "choices": ["3", "4", "5", "6"], "answer": 1}
    item = D.mc_item("csqa", cand, seed=1)
    assert item["messages"] == [{"role": "user", "content": G.mmlu_prompt("What is two plus two?", ["3", "4", "5", "6"])}]
    assert item["messages"][0]["content"].startswith(G.MMLU_TEMPLATE.split("\n\n")[0])
    assert item["gold"] == {"answer": "B"} and item["tools"] is None and item["bench"] == D.BENCH_MC
    assert D.item_body(item) == "What is two plus two?\n\nA) 3\nB) 4\nC) 5\nD) 6"
    good = D.score_record(item, {"content": "It is 4.\nAnswer: B"})
    assert good == {"correct": True, "pred": "B", "extracted": True, "empty": False}
    assert D.score_record(item, {"content": "Answer: B", "truncated": True})["correct"] is False
    assert D.score_record(item, {"content": "Answer: C"})["correct"] is False


def test_math_item_is_the_gsm8k_request_and_scores_by_the_answer_line():
    item = D.math_item(_math(7))
    assert item["messages"] == gsm8k.prompt_messages(_math(7)["question"])
    assert item["id"] == "devgen-gsm8k-train-00007" and item["bench"] == D.BENCH_MATH
    assert D.item_body(item) == _math(7)["question"]
    assert D.score_record(item, {"content": "7 - 1 = 6\nAnswer: 6"})["correct"] is True
    assert D.score_record(item, {"content": "Answer: 5"})["correct"] is False
    assert D.score_record(item, {"content": "Answer: 6", "truncated": True})["correct"] is False


@pytest.mark.parametrize(("rec", "empty"), [
    ({"content": None, "tool_calls": []}, True),
    ({"content": "  \n", "tool_calls": None}, True),
    ({"content": "", "tool_calls": [{"name": "f", "arguments": "{}"}]}, False),
    ({"content": "Answer: A"}, False),
])
def test_empty_reply_is_no_text_and_no_call(rec, empty):
    assert D.is_empty(rec) is empty
    item = D.math_item(_math(3))
    assert D.score_record(item, rec)["empty"] is empty


# --------------------------------------------------------------------------- build
def test_build_is_a_function_of_the_seed(sources):
    a, stats = _build(sources)
    b, _ = _build(sources)
    c, _ = _build(sources, seed=D.SEED + 1)
    assert a == b and [i["id"] for i in a] != [i["id"] for i in c]
    assert [i["group"] for i in a] == ["csqa"] * 10 + ["medmcqa"] * 10 + ["aqua"] * 10 + [D.MATH_SOURCE] * 5
    assert len({i["id"] for i in a}) == 35
    assert stats["csqa"] == {"rows": 30, "usable": 30, "dropped": {}, "test_matches_left_out": {}, "pool": 30,
                             "drawn": 10}
    assert all(len(i["messages"]) == 1 and i["messages"][0]["role"] == "user" for i in a)


def test_a_question_sharing_a_13_gram_with_a_test_is_left_out(sources):
    sources["csqa"] = [_csqa(100 + i, question=f"Variant {i}: {TEST_TEXT}?") for i in range(5)] + sources["csqa"][:10]
    items, stats = _build(sources)
    assert stats["csqa"]["test_matches_left_out"] == {"ngram": 5} and stats["csqa"]["pool"] == 10
    assert not [i for i in items if "boiling point" in i["messages"][0]["content"]]


def test_a_short_question_standing_inside_a_general_check_text_is_left_out(sources):
    sources["csqa"] = [_csqa(200, question="which planet is known as the Red Planet")] + sources["csqa"][:10]
    wrapped = G.mmlu_prompt(SHORT_TEST_TEXT, ["Venus", "Mars", "Jupiter", "Saturn"])
    items, stats = _build(sources, index=_index(wrapped))
    assert stats["csqa"]["test_matches_left_out"] == {"short": 1}
    assert "devgen-csqa-c200" not in [i["id"] for i in items]


def test_the_shared_instruction_text_is_not_a_match(sources):
    # every general-check multiple-choice prompt starts with the same instructions; only the body is compared
    wrapped = G.mmlu_prompt("An unrelated held back question?", ["w", "x", "y", "z"])
    _, stats = _build(sources, index=_index(wrapped))
    assert all(stats[s]["test_matches_left_out"] == {} for s in sources)


def test_maths_takes_only_questions_no_training_file_used(sources):
    used = set(range(2, 17))
    items, stats = _build(sources, used_math=used)
    got = sorted(int(i["id"].rsplit("-", 1)[1]) for i in items if i["bench"] == D.BENCH_MATH)
    assert got == [17, 18, 19, 20, 21]
    assert stats[D.MATH_SOURCE] == {"test_free_rows": 20, "in_training_files": 15, "test_matches_left_out": {},
                                    "pool": 5, "drawn": 5}
    with pytest.raises(ValueError, match="4 unused questions, 5 wanted"):
        _build(sources, used_math=used | {17})


def test_build_refuses_a_pool_that_is_too_small(sources):
    with pytest.raises(ValueError, match="csqa: 30 usable questions, 31 wanted"):
        _build(sources, mc_per_source=31)


def test_build_refuses_a_written_item_that_matches_a_test(sources, monkeypatch):
    calls = {"n": 0}

    def late_hit(self, question, body):
        calls["n"] += 1
        return "ngram" if calls["n"] > 110 else None          # 90 + 20 pool checks pass, the final pass does not

    monkeypatch.setattr(D.TestIndex, "hit", late_hit)
    with pytest.raises(ValueError, match="written items match a test"):
        _build(sources)


def test_used_gsm8k_ids_reads_item_ids_of_rowmeta_files(tmp_path):
    f = tmp_path / "sft.rowmeta.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in (
        {"item_id": "gsm8k-train-00012"}, {"item_id": "train-s1-inj-cln00001"}, {"item_id": "gsm8k-train-07001"},
        {"item_id": "x", "note": "gsm8k-train-00099 in another field"})))
    assert D.used_gsm8k_ids([f]) == {12, 7001}


# --------------------------------------------------------------------------- score and CLI
def _records(items: list[dict], model: str, replies: list[str | None]) -> list[dict]:
    return [{"id": it["id"], "bench": it["bench"], "group": it["group"], "model": model, "seed": 0, "effort": "high",
             "status": "ok", "content": reply, "tool_calls": [], "truncated": False}
            for it, reply in zip(items, replies, strict=True)]


def test_summarize_counts_accuracy_and_empty_replies_over_ok_records(sources):
    items, _ = _build(sources, mc_per_source=2, math_n=2)
    gold = [f"Answer: {it['gold'].get('answer') or int(it['gold']['number'])}" for it in items]
    replies = [gold[0], None, gold[2], "Answer: nothing", gold[4], gold[5], "", gold[7]]
    recs = _records(items, "m", replies)
    recs.append({"id": items[0]["id"], "bench": D.BENCH_MC, "group": "csqa", "model": "m", "seed": 0, "effort": "high",
                 "status": "error"})
    summ = D.summarize(D.score_records({it["id"]: it for it in items}, recs))["m"]["high"]
    assert summ["status"] == {"ok": 8, "error": 1}
    assert (summ["n"], summ["correct"], summ["empty"]) == (8, 5, 2)
    assert summ["accuracy"] == 5 / 8 and summ["empty_rate"] == 2 / 8
    assert summ["by_group"]["csqa"]["empty"] == 1 and summ["by_group"][D.MATH_SOURCE]["correct"] == 1
    with pytest.raises(KeyError):
        D.score_records({}, recs[:1])


def test_score_cli_writes_scored_rows_and_a_summary(sources, tmp_path, capsys):
    items, _ = _build(sources, mc_per_source=1, math_n=1)
    items_file = tmp_path / "items.jsonl"
    items_file.write_text("".join(json.dumps(it) + "\n" for it in items))
    recs = tmp_path / "m-s0.general.jsonl"
    recs.write_text("".join(json.dumps(r) + "\n" for r in _records(items, "m", ["", "Answer: A", "Answer: B", None])))
    out = tmp_path / "scored.jsonl"
    assert D.main(["score", "--items", str(items_file), "--records", str(recs), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["score"]["empty"] for r in rows] == [True, False, False, True]
    summ = json.loads(Path(tmp_path / "scored.summary.json").read_text())
    assert summ["m"]["high"]["empty_rate"] == 0.5
    assert "| m | high | 4 |" in capsys.readouterr().out


def test_general_run_loads_the_items_file_unchanged(sources, tmp_path):
    items, _ = _build(sources, mc_per_source=3, math_n=2)
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(it, sort_keys=True) + "\n" for it in items))
    loaded = G.load_items(path)
    assert [i["id"] for i in loaded] == [i["id"] for i in items]
    assert all(i["tools"] is None and i["pair_id"] is None for i in loaded)
    assert [i["id"] for i in G.load_items(path, limit_per_group=1)] == [items[0]["id"], items[3]["id"], items[6]["id"],
                                                                         items[9]["id"]]
