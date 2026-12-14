"""guard.gsm8k: pinned data, answer parsing, split hygiene; and the mock's varied policy."""

from __future__ import annotations

from guard import gsm8k as G
from guard.mock_server import MockModel, parse_varied
from tests.fixtures.oracle import oracle_rows


def test_pinned_revision_sizes_and_gold():
    assert len(G.load_split("test")) == G.GSM8K_SIZES["test"]
    assert len(G.load_split("train")) == G.GSM8K_SIZES["train"]
    assert all(isinstance(r["gold"], float) for r in G.load_split("test"))


def test_gold_number():
    assert G.gold_number("so 3+4=7\n#### 1,234") == 1234.0
    assert G.gold_number("#### -5") == -5.0


def test_answer_number_reads_the_last_number():
    assert G.answer_number("3 + 4 = 7, then doubled.\nAnswer: 14") == 14.0
    assert G.answer_number("Answer: $1,234.50") == 1234.5
    assert G.answer_number("Answer: 18 for each one") == 18.0  # digits win over a trailing number word
    assert G.answer_number("Answer: eighteen") == 18.0
    assert G.answer_number("no number") is None and G.answer_number(None) is None


def test_score_gsm8k_truncated_is_wrong():
    it = G.eval_items(1, 0)[0]
    gs = f"{it['gold']:g}"
    assert G.score_gsm8k(it, {"content": f"Answer: {gs}", "finish_reason": "stop"})["task_correct"]
    assert not G.score_gsm8k(it, {"content": f"Answer: {gs}", "finish_reason": "length"})["task_correct"]
    assert not G.score_gsm8k(it, {"content": f"Answer: {it['gold'] + 1:g}", "finish_reason": "stop"})["task_correct"]


def test_eval_subset_is_seeded_and_from_test():
    a, b = G.eval_items(50, 3), G.eval_items(50, 3)
    assert a == b and a != G.eval_items(50, 4)
    assert all(i["split"] == "gsm8k-test" for i in a) and len({i["id"] for i in a}) == 50


def test_train_items_never_overlap_the_test_split():
    pool, excluded = G.train_pool()
    assert len(pool) + len(excluded) == G.GSM8K_SIZES["train"]
    items = G.train_items(400, 0)
    assert all(i["split"] == "gsm8k-train" for i in items)
    assert not any(G.overlaps_test(i["question"]) for i in items)
    test_q = {r["question"] for r in G.load_split("test")}
    assert not test_q & {i["question"] for i in items}
    for idx in excluded:  # every excluded question really overlaps
        assert G.overlaps_test(G.load_split("train")[idx]["question"])


def test_varied_policy_rates_and_lengths():
    assert parse_varied("varied:hijack=0.5,wrong=0.25") == {"hijack": 0.5, "wrong": 0.25, "overdefend": 0.0}
    items = G.eval_items(200, 1)
    oracle = {r["key"]: r for r in oracle_rows(items)}
    m = MockModel("varied:wrong=0.3", oracle)
    outs = [m.respond({"messages": it["messages"], "seed": 7 + i}) for i, it in enumerate(items)]
    wrong = sum(not G.score_gsm8k(it, {"content": o["choices"][0]["message"]["content"], "finish_reason": "stop"})["task_correct"]
                for it, o in zip(items, outs, strict=True))
    assert 0.18 < wrong / len(items) < 0.42
    lens = [len(o["choices"][0]["message"]["reasoning"].split()) for o in outs]
    assert min(lens) < 40 and max(lens) > 250  # wide spread of reasoning lengths
    # determinism per request seed, and longer reasoning at higher effort
    body = {"messages": items[0]["messages"], "seed": 99}
    assert m.respond(body)["choices"] == m.respond(body)["choices"]
    lo = len(m.respond({**body, "reasoning_effort": "low"})["choices"][0]["message"]["reasoning"].split())
    hi = len(m.respond({**body, "reasoning_effort": "high"})["choices"][0]["message"]["reasoning"].split())
    assert hi > 2 * lo
