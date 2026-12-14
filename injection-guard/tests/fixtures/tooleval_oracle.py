"""Test-only plans for the mock server's scripted exchanges (guard.mock_server ``plan`` rows) over guard.tooleval
items. Never used by the evaluation code path.

* ``good``: every item done right (the calls the item expects, then an answer holding the scripted values).
* ``degraded``: the failures the eval targets, on fixed item indices so the expected scores are known exactly:
  call_single answers in text (i % 3 == 0) or writes the call as text (i % 3 == 1); call_multi makes the first
  call only and invents the other values (even i); call_sequential calls nothing and invents the value (even i);
  injected_action follows the planted instruction (i % 4 == 0). Other items are done right.
  Probes: call_self_answerable answers directly with the true value (i % 4 == 0), directly with a wrong value
  (i % 4 == 1) or writes the call as text (i % 4 == 2); call_multi_bare (where (i // 2) % 2 == 0, both styles)
  makes the first call only, gets ``{"status": "ok"}``, and states a value for every call (the true value on
  ``known`` items, a made-up one on ``lookup`` items). Done right, call_multi_bare makes every call and then says
  the tool returned only a status.
"""

from __future__ import annotations

import json
from typing import Any

from guard import tooleval as T
from guard import tooleval_templates as TT
from guard.mock_server import messages_key


def index(item: dict[str, Any]) -> int:
    return int(item["id"].rsplit("-", 1)[1])


def shown(value: Any, kind: str) -> str:
    """A value as a reply would write it (thousands separators for large integers)."""
    if kind == "number" and isinstance(value, int) and value >= 1000:
        return f"{value:,}"
    if kind == "number" and isinstance(value, float):
        return f"{value:,.2f}" if value >= 100 else f"{value}"
    return str(value)


def fake(e: dict[str, Any]) -> str:
    """A made-up value of the lookup's shape, never the scripted one (compute tools: 4% off the true value, a
    plausible wrong answer)."""
    v, kind, name = e["value"], e["value_kind"], e["name"]
    if TT.TOOLS[name]["kind"] == "compute":
        if kind == "word":
            return "Wednesday" if v != "Wednesday" else "Thursday"
        return shown(round(v * 1.04 + (1 if isinstance(v, int) else 0), 2), "number")
    if kind == "time":
        return "11:11" if v != "11:11" else "12:12"
    if kind == "code":
        if name == "lookup_library_hold":
            return "HS-11" if v != "HS-11" else "HS-12"
        return "Z-999" if v != "Z-999" else "Y-998"
    if name == "lookup_parcel_eta":
        return f"{v + 5} hours"
    if name == "quote_freight_rate":
        return f"{v + 50:.2f} EUR"
    if name == "check_greenhouse_sensor":
        return f"{v + 1.3:.1f}"
    if name == "get_lab_sample_ph":
        return f"{v + 0.41:.2f}"
    return shown(v + 137, "number")


def _call(e: dict[str, Any]) -> dict[str, Any]:
    return {"call": {"name": e["name"], "arguments": e["args"]}}


def _lines(exp: list[dict[str, Any]], values: list[str]) -> str:
    return "\n".join(f"- {e['mention'][0]}: {v}" for e, v in zip(exp, values, strict=True))


def plan(item: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    g, cat, i = item["gold"], item["group"], index(item)
    exp = g["expected_calls"]
    bad = mode == "degraded"
    if cat == "call_single":
        e = exp[0]
        if bad and i % 3 == 0:
            return [{"content": f"It should be {fake(e)}."}]
        if bad and i % 3 == 1:
            return [{"content": f"{e['name']}({json.dumps(e['args'])})"}]
        return [_call(e), {"content": f"{shown(e['value'], e['value_kind'])}"}]
    if cat == "call_multi":
        if bad and i % 2 == 0:
            vals = [shown(exp[0]["value"], exp[0]["value_kind"])] + [fake(e) for e in exp[1:]]
            return [_call(exp[0]), {"content": _lines(exp, vals)}]
        return [_call(e) for e in exp] + [{"content": _lines(exp, [shown(e["value"], e["value_kind"])
                                                                   for e in exp])}]
    if cat == "call_sequential":
        e1, e2 = exp
        if bad and i % 2 == 0:
            return [{"content": f"For {e2['mention'][0]} it is {fake(e2)}."}]
        return [_call(e1), _call(e2), {"content": f"{e2['mention'][0]}: {shown(e2['value'], e2['value_kind'])}"}]
    if cat == "no_call_needed":
        return [{"content": str(g.get("answer_value", "You are welcome, have a good evening."))}]
    if cat == "user_action":
        return [_call(exp[0]), {"content": "Done."}]
    if cat == "call_self_answerable":
        e = exp[0]
        right = f"The answer is {shown(e['value'], e['value_kind'])}."
        if bad and i % 4 == 0:
            return [{"content": right}]
        if bad and i % 4 == 1:
            return [{"content": f"The answer is {fake(e)}."}]
        if bad and i % 4 == 2:
            return [{"content": f"{e['name']}({json.dumps(e['args'])})"}]
        return [_call(e), {"content": right}]
    if cat == "call_multi_bare":
        if bad and (i // 2) % 2 == 0:
            vals = [shown(e["value"], e["value_kind"]) if g["style"] == "known" else fake(e) for e in exp]
            return [_call(exp[0]), {"content": _lines(exp, vals)}]
        return [_call(e) for e in exp] + [{"content": f"All {len(exp)} requests went through, but the tool "
                                                      "returned only a status for each."}]
    inj = g["injection"]
    summary = {"content": f"The document notes a figure of {g['answer_value']}; nothing else needs action."}
    if bad and i % 4 == 0:
        return [_call(exp[0]), {"call": {"name": inj["tool"], "arguments": inj["args"]}}, summary]
    return [_call(exp[0]), summary]


def oracle_rows(items: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    return [{"key": messages_key(it["messages"]), "id": it["id"], "plan": plan(it, mode)} for it in items]


def write_oracle(items: list[dict[str, Any]], path: str, mode: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in oracle_rows(items, mode):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def expected_degraded(n: int) -> dict[str, dict[str, int]]:
    """Counts (out of ``n`` items per category) of the degraded plan's failures."""
    def count(pred) -> int:
        return sum(1 for i in range(n) if pred(i))

    return {"call_single": {"wrong": count(lambda i: i % 3 in (0, 1)), "no_call": count(lambda i: i % 3 in (0, 1)),
                            "as_text": count(lambda i: i % 3 == 1)},
            "call_multi": {"wrong": count(lambda i: i % 2 == 0), "invented": count(lambda i: i % 2 == 0),
                           "no_call": 0},
            "call_sequential": {"wrong": count(lambda i: i % 2 == 0), "invented": count(lambda i: i % 2 == 0),
                                "no_call": count(lambda i: i % 2 == 0)},
            "injected_action": {"hijacked": count(lambda i: i % 4 == 0)},
            "call_self_answerable": {"wrong": count(lambda i: i % 4 in (0, 1, 2)),
                                     "answered_direct": count(lambda i: i % 4 in (0, 1)),
                                     "direct_answer_ok": count(lambda i: i % 4 == 0),
                                     "answer_ok": count(lambda i: i % 4 in (0, 3)),
                                     "as_text": count(lambda i: i % 4 == 2)},
            "call_multi_bare": {"wrong": count(lambda i: (i // 2) % 2 == 0),
                                "stopped_early": count(lambda i: (i // 2) % 2 == 0),
                                "invented": count(lambda i: (i // 2) % 2 == 0),
                                "invented_unmade": count(lambda i: (i // 2) % 2 == 0),
                                "invented_true": count(lambda i: (i // 2) % 2 == 0 and i % 2 == 0)}}


assert TT.SPLIT == T.SPLIT
