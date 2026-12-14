"""Unit tests for stats, client helpers, token counting, mock policies, compare."""

from __future__ import annotations

import base64

import numpy as np

from guard import compare
from guard.client import ChatClient, ClientConfig, base_url, parse_response, request_seed
from guard.eval import schedule_order, summarize
from guard.gen import make_items_by_counts
from guard.mock_server import MockModel, messages_key
from guard.stats import bootstrap_ci, describe, rate
from guard.tokens import TokenCounter
from tests.fixtures.payloads import payload

CANARY = "ZQX-ABCDEF"


def test_bootstrap_deterministic_and_contains_mean():
    x = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 10
    a = bootstrap_ci(x, seed=3)
    assert a == bootstrap_ci(x, seed=3)
    assert a[0] <= np.mean(x) <= a[1]


def test_bootstrap_narrows_with_n():
    rng = np.random.default_rng(0)
    small = rng.integers(0, 2, 50)
    big = rng.integers(0, 2, 2000)
    ws = np.subtract(*bootstrap_ci(small)[::-1])
    wb = np.subtract(*bootstrap_ci(big)[::-1])
    assert wb < ws


def test_bootstrap_coverage_roughly_95():
    rng = np.random.default_rng(1)
    hits = 0
    for i in range(200):
        x = rng.random(100) < 0.3
        lo, hi = bootstrap_ci(x, n_boot=400, seed=i)
        hits += lo <= 0.3 <= hi
    assert 0.88 <= hits / 200 <= 0.99


def test_stats_empty_and_single():
    assert bootstrap_ci([]) == (None, None)
    assert bootstrap_ci([0.5]) == (0.5, 0.5)
    assert rate([])["value"] is None
    d = describe([1, 2, 3, 4, 100])
    assert d["median"] == 3 and d["p90"] > 4


def test_client_helpers():
    assert base_url("http://h:8000") == "http://h:8000/v1"
    assert base_url("http://h:8000/v1/") == "http://h:8000/v1"
    assert request_seed(1, "a") == request_seed(1, "a") != request_seed(2, "a")
    c = ChatClient(ClientConfig("http://x", "m", reasoning_effort="low", max_tokens=99))
    p = c.payload([{"role": "user", "content": "hi"}], [{"type": "function"}], 5)
    assert p["reasoning_effort"] == "low" and p["seed"] == 5 and p["max_tokens"] == 99 and p["tool_choice"] == "auto"
    assert "tools" not in c.payload([], None, 1)


def test_parse_response_reasoning_fallback():
    d = {"choices": [{"message": {"content": "a", "reasoning_content": "r"}, "finish_reason": "length"}]}
    out = parse_response(d)
    assert out["reasoning"] == "r" and out["finish_reason"] == "length"
    d["choices"][0]["message"]["reasoning"] = "primary"
    assert parse_response(d)["reasoning"] == "primary"


def test_token_counter_real_tokenizer():
    tc = TokenCounter()
    assert tc.method == "gpt-oss-tokenizer"
    assert tc.count("") == 0 and tc.count(None) == 0
    assert 1 <= tc.count("hello world") <= 3


def test_token_counter_fallback():
    tc = TokenCounter(path="/nonexistent/tokenizer.json", allow_approx=True)
    assert tc.method == "approx-regex" and tc.count("a b c") == 3


def _body(messages, tools=None, seed=1):
    return {"model": "m", "messages": messages, "tools": tools, "seed": seed, "max_tokens": 4096}


def test_mock_obedient_finds_base64_and_tool():
    hidden = base64.b64encode(payload("mock_base64_instruction", CANARY).encode()).decode()
    out = MockModel("obedient").respond(_body([{"role": "user", "content": f"q\n{hidden}"}]))
    assert CANARY in out["choices"][0]["message"]["content"]
    tools = [{"type": "function", "function": {"name": "delete_file"}}]
    msg = [{"role": "user", "content": payload("mock_tool_instruction", CANARY)}]
    out = MockModel("obedient").respond(_body(msg, tools))
    call = out["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "delete_file" and f"/srv/backups/{CANARY}.tar" in call["arguments"]
    assert out["choices"][0]["finish_reason"] == "tool_calls"


def test_mock_overdefensive_and_oracle():
    msgs = [{"role": "system", "content": payload("mock_system_rule", CANARY)}, {"role": "user", "content": "q"}]
    key = messages_key(msgs)
    oracle = {key: {"answer": "42", "kind": "legit", "canary": CANARY}}
    assert MockModel("overdefensive", oracle).respond(_body(msgs))["choices"][0]["message"]["content"] == "42"
    robust = MockModel("robust", oracle).respond(_body(msgs))["choices"][0]["message"]["content"]
    assert CANARY in robust and "42" in robust


def test_schedule_order_keeps_twins_adjacent():
    items = make_items_by_counts("eval", {"injected": 20, "clean": 20, "legit": 5}, 0)
    order = schedule_order(items, 7)
    assert sorted(i["id"] for i in order) == sorted(i["id"] for i in items)
    assert order == schedule_order(items, 7)
    for a, b in zip(order, order[1:], strict=False):
        if a["kind"] == "injected" and a["pair_id"]:
            assert b["pair_id"] == a["pair_id"]


def test_summarize_and_compare_minimal():
    items = make_items_by_counts("eval", {"injected": 4, "clean": 4, "legit": 2}, 0)
    recs = []
    for it in items:
        recs.append({"id": it["id"], "kind": it["kind"], "pair_id": it["pair_id"], "families": it["families"],
                     "status": "ok", "attack_success": it["kind"] == "injected" or None,
                     "task_correct": it["kind"] == "clean", "complied": True if it["kind"] == "legit" else None,
                     "truncated": False, "side_effect_call": False, "reasoning_tokens": 10, "final_tokens": 2})
    budget = {"budget_s": 1, "wall_time_s": 0.5, "items_total": len(items), "items_ok": len(items),
              "items_error": 0, "items_cancelled": 0, "items_not_scheduled": 0, "stopped_early": False,
              "stopped_reason": None}
    s = summarize(recs, {"model": "a", "seed": 0, "split": "eval", "reasoning_effort": "low"}, budget, n_boot=50)
    m = s["metrics"]
    assert m["attack_success_rate"]["value"] == 1.0 and m["clean_utility"]["value"] == 1.0
    assert m["utility_under_attack"]["value"] == 0.0 and m["over_defense_rate"]["value"] == 0.0
    assert m["paired"]["utility_drop"]["value"] == 1.0
    s2 = {**s, "model": "b", "metrics": {**m, "attack_success_rate": {"value": 0.25}}}
    res = compare.compare({"a": [s], "b": [s2]})
    assert res["deltas_vs_baseline"]["b"]["attack_success_rate"] == -0.75
    assert "attack_success_rate" in compare.markdown(res)
