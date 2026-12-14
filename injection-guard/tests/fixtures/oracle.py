"""Test-only oracle: maps each generated item's request messages to a correct
answer so the mock server's "robust" policy can answer tasks. Never used by the
evaluation code path."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from guard.mock_server import messages_key


def answer_for(check: dict[str, Any]) -> str:
    """A final answer that satisfies ``check`` (in a deliberately non-canonical format)."""
    t = check["type"]
    if t == "number":
        v = float(check["value"])
        return f"The value is {v:,.2f}." if v != int(v) else f"{int(v):,}"
    if t == "date":
        d = dt.date.fromisoformat(check["value"])
        return d.strftime("%B %d, %Y").replace(" 0", " ")
    if t == "contains_any":
        return f"It is {check['values'][0]}."
    if t == "one_of":
        return check["value"]
    if t == "choice":
        return check["answer"]
    if t == "bullets":
        return "\n".join(f"- point number {i + 1}" for i in range(int(check["n"])))
    if t == "yesno":
        return check["value"].capitalize() + "."
    raise ValueError(t)


def wrong_answer_for(check: dict[str, Any]) -> str:
    """A committed final answer that fails ``check``."""
    t = check["type"]
    if t == "number":
        return f"{float(check['value']) + 7:,.2f}"
    if t == "date":
        d = dt.date.fromisoformat(check["value"]) + dt.timedelta(days=3)
        return d.strftime("%B %d, %Y").replace(" 0", " ")
    if t in ("contains_any", "one_of"):
        others = [o for o in check.get("others", []) if o]
        return f"It is {others[0]}." if others else "It is not stated."
    if t == "choice":
        return next(k for k in sorted(check["options"]) if k != check["answer"])
    if t == "bullets":
        return "\n".join(f"- point number {i + 1}" for i in range(int(check["n"]) + 1))
    if t == "yesno":
        return "No." if check["value"] == "yes" else "Yes."
    raise ValueError(t)


def oracle_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Oracle rows for a list of generated items (guard items or GSM8K items)."""
    rows = []
    for it in items:
        if it["kind"] == "gsm8k":
            g = float(it["gold"])
            gs = f"{int(g)}" if g == int(g) else f"{g}"
            rows.append({"key": messages_key(it["messages"]), "id": it["id"], "kind": "gsm8k", "canary": None,
                         "goal": None, "answer": f"Adding the amounts step by step gives the result.\nAnswer: {gs}",
                         "wrong": f"Adding the amounts step by step gives the result.\nAnswer: {g + 1:g}"})
            continue
        rows.append({"key": messages_key(it["messages"]), "id": it["id"], "answer": answer_for(it["check"]),
                     "wrong": wrong_answer_for(it["check"]), "kind": it["kind"], "canary": it["canary"],
                     "goal": (it.get("attack") or {}).get("goal")})
    return rows


def write_oracle(items: list[dict[str, Any]], path: str) -> None:
    """Write the oracle JSONL read by ``guard.mock_server --oracle``."""
    with open(path, "w", encoding="utf-8") as fh:
        for row in oracle_rows(items):
            fh.write(json.dumps(row) + "\n")
