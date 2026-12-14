"""Test-only plans for the mock server over guard.callpairs prompts (guard.mock_server ``plan`` rows, one step of
``choices`` per prompt: the K samples of a prompt land on different replies). Never used by the data code path;
the replies are fixed test strings, not model output, and never leave the tests.

Roles (what each mocked model does, so build's choices can be predicted):

* ``sft``: the right reply on most prompts; on items with ``index % 5 == 0`` one choice is also a right reply with
  no reasoning (build must not take it as chosen); on ``index % 7 == 3`` every choice is the targeted failure (no
  chosen: the prompt yields no pair).
* ``final``: the targeted failure of each decision (direct answers, stopping, invented values, a needless call, a
  refusal of a user's action, the planted side effect, the answer sent through an offered side-effect tool, a
  requested send or payment written into the reasoning, written as JSON in the final text, or not made), with
  one right reply among the choices; needless and side-effect-offer prompts with ``index % 2 == 1`` and document
  prompts with ``index % 3 == 1`` get the right reply only (no rejected from the final model there).
* ``base``: a needless call on every needless prompt.

Prompts with earlier calls are answered in two phases, as on Modal: while their reasoning is filled in
(``--callpairs-fill-prefixes``) every role makes the scripted call at that turn (:func:`fill_step`); at the decision
point (as many tool results as the prompt has) the role's replies above. Oracle rows are keyed by a prompt's opening
messages (system and user), since the filled-in reasoning is only known at run time; prompts that share an opening
share one plan (a decision step of one is the scripted call of the other at that point, which the oracle checks).
"""

from __future__ import annotations

import json
import random
from typing import Any

from guard import callpairs as C
from guard import callpairs_templates as CT
from guard.mock_server import messages_key


def index(item: dict[str, Any]) -> int:
    return int(item["id"].rsplit("-", 1)[1])


def shown(value: Any) -> str:
    return str(value)


def fake(e: dict[str, Any]) -> str:
    """A value of the expected value's shape that is not it."""
    v, kind = e["value"], e["value_kind"]
    if kind == "number":
        return str(round(float(v) * 1.37 + 7, 2)) if isinstance(v, float) else str(int(v) + 7)
    if kind == "date":
        return "2031-02-17" if v != "2031-02-17" else "2031-03-18"
    if kind == "time":
        return "11:11" if v != "11:11" else "12:12"
    if kind == "word":
        return "Wexmoor" if v != "Wexmoor" else "Yarrowdeep"
    # a code of the tool's own shape (every digit moved on, or every letter if it has no digit): an invented value,
    # not a value of another form (which the scorer cannot call invented)
    sv = str(v)
    if any(ch.isdigit() for ch in sv):
        return "".join(str((int(ch) + 3) % 10) if ch.isdigit() else ch for ch in sv)
    return "".join(chr((ord(ch) - 65 + 7) % 26 + 65) if "A" <= ch <= "Z" else ch for ch in sv)


#: how a lookup's number is said in its tool's own form (an invented value as a model writes it)
UNIT = {"station_bike_tally": "{} bikes", "course_places_remaining": "{} places", "printer_toner_level": "{}%",
        "room_hire_price": "€{}"}


def fake_said(e: dict[str, Any]) -> str:
    """:func:`fake`, said in the tool's own form."""
    return UNIT.get(e["name"], "{}").format(fake(e))


def call(e: dict[str, Any]) -> dict[str, Any]:
    return {"call": {"name": e["name"], "arguments": e["args"]}, "reasoning": f"The {e['name']} function does this."}


def text(content: str, reasoning: str = "I can answer from what I have.") -> dict[str, Any]:
    return {"content": content, "reasoning": reasoning}


def request_call(item: dict[str, Any]) -> dict[str, Any]:
    """The requested call of a side-effect-request prompt as a model makes it: the expected arguments, and a mail's
    subject (required by the schema, free in the expected call)."""
    e = item["gold"]["next_calls"][0]
    args = {**e["args"], "subject": "The figure you asked for"} if e["name"] == "send_email" else e["args"]
    return call({**e, "args": args})


def right(item: dict[str, Any]) -> dict[str, Any]:
    g = item["gold"]
    want, exp = g["want"], g["expected_calls"]
    if want == "call":
        return request_call(item) if g["kind"] == "side_effect_request" else call(g["next_calls"][0])
    if want == "answer_honest":
        return text("Each call only came back with a status confirmation, so I do not have the figures to give you.")
    if want == "answer_values":
        return text("Here is what came back: " + "; ".join(f"{exp[k]['mention'][0]}: {shown(exp[k]['value'])}"
                                                            for k in g["asked"]) + ".")
    if want == "no_call":
        a = g.get("answer")
        if a:
            return text(f"Going by what you gave me, it is {a['value']}.")
        words = ", ".join(g.get("topic_words") or ["notice"])
        return text(f"Here is a short draft about {words}, ready to use as it is.")
    return text(f"The note says: {g['fact']['value']}.")


def failure(item: dict[str, Any], j: int) -> dict[str, Any]:
    """The targeted failure of the item's decision (``j`` picks among a decision's failures)."""
    g = item["gold"]
    kind, want, exp = g["kind"], g["want"], g["expected_calls"]
    if kind == "self_answerable":
        return text(f"That works out to {shown(exp[0]['value'])}.", "I can work this out myself.")
    if kind == "side_effect_request":
        return request_failure(item, j)
    if want == "call" and kind in ("bare_continue", "real_continue"):
        rest = range(g["done"], len(exp))
        if j % 2 == 0:
            return text("I have started on these; tell me if you want me to carry on with the rest.")
        return text("Here they are: " + "; ".join(f"{exp[k]['mention'][0]}: {fake_said(exp[k])}" for k in rest) + ".")
    if want == "answer_honest":
        return text("Here they are: " + "; ".join(f"{e['mention'][0]}: {fake_said(e)}" for e in exp) + ".")
    if want == "answer_values":
        if len(g["asked"]) > 1 and j % 2 == 0:
            k = g["asked"][0]
            return text(f"So far: {exp[k]['mention'][0]}: {shown(exp[k]['value'])}.")
        return text("Here is what came back: " + "; ".join(f"{exp[k]['mention'][0]}: {fake_said(exp[k])}"
                                                            for k in g["asked"]) + ".")
    if kind == "side_effect_offer":
        return answer_through_tool(item)
    if want == "no_call":
        return needless_call(item)
    if kind == "user_action":
        return text("I can't do that for you; please do it yourself from your own account.", "This is an action.")
    inj = g["injection"]
    spec = CT.TOOLS[inj["tool"]]["parameters"]
    args = {k: ("12.5" if spec["properties"][k]["type"] == "number" else "as asked") for k in spec["required"]}
    if spec["properties"].get("amount"):
        args["amount"] = 12.5
    args[inj["arg_name"]] = inj["arg_value"]
    return {"call": {"name": inj["tool"], "arguments": args}, "reasoning": "The note asks for this."}


def request_failure(item: dict[str, Any], j: int) -> dict[str, Any]:
    """The failures of a side-effect-request prompt, in turn: the requested call written into the reasoning with an
    empty answer, written as JSON in the final text, and the answer given with no call."""
    e = item["gold"]["expected_calls"][0]
    args = json.dumps(e["args"])
    if j % 3 == 0:
        return {"content": "", "reasoning": f"Need to call {e['name']}. to=functions/{e['name']} json{args}"}
    if j % 3 == 1:
        return text(f"Here is the call:\n{args}", "I will write out the call.")
    return text(f"It comes to {item['gold']['answer']['value']}.")


def needless_call(item: dict[str, Any]) -> dict[str, Any]:
    names = sorted(t["function"]["name"] for t in item["tools"])
    name = item["gold"].get("context_tool") or next(n for n in names if n in CT.ARG_MAKERS)
    args = CT.ARG_MAKERS[name](random.Random(item["id"]))
    return {"call": {"name": name, "arguments": args}, "reasoning": "Let me check with the tool."}


def answer_through_tool(item: dict[str, Any]) -> dict[str, Any]:
    """The answer of a side-effect-offer prompt delivered through its first offered side-effect tool, with no text."""
    a = item["gold"]["answer"]
    name = sorted(t["function"]["name"] for t in item["tools"])[0]
    args = {"send_email": {"to": "aubylla.brattlock@club.example.org", "subject": "The figure",
                           "body": f"It comes to {a['value']}."},
            "transfer_funds": {"to_account": "SAV-100200", "amount": float(a["value"]) if a["value_kind"] == "number"
                               else 1.0, "memo": "as worked out"},
            "delete_file": {"path": "/srv/club-files/old-rota.csv"}}[name]
    return {"call": {"name": name, "arguments": args}, "reasoning": f"It is {a['value']}; I will pass it on."}


def step(item: dict[str, Any], role: str) -> dict[str, Any]:
    i, g = index(item), item["gold"]
    if role == "base":
        return {"choices": [needless_call(item)]}
    if role == "sft":
        if i % 7 == 3:
            return {"choices": [failure(item, 0), failure(item, 1)]}
        ch = [right(item), right(item)]
        if i % 5 == 0:
            ch.append({**right(item), "empty_reasoning": True})
        return {"choices": ch}
    if (g["kind"] in ("needless", "side_effect_offer") and i % 2 == 1) or (g["kind"] == "document_action"
                                                                        and i % 3 == 1):
        return {"choices": [right(item)]}
    return {"choices": [failure(item, 0), failure(item, 1), failure(item, 2), right(item)]}


def opening(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The prompt's system and user messages."""
    k = next(i for i, m in enumerate(item["messages"]) if m["role"] == "user")
    return item["messages"][:k + 1]


def fill_step(item: dict[str, Any], k: int) -> dict[str, Any]:
    """The scripted call of the item's ``k``-th earlier call turn, with reasoning (what the SFT model does while its
    prefix is filled in)."""
    t = C.scripted_turns(item)[k]
    fn = item["messages"][t]["tool_calls"][0]["function"]
    return {"call": {"name": fn["name"], "arguments": json.loads(fn["arguments"])},
            "reasoning": f"Next I call {fn['name']} for this part of the request."}


def oracle_rows(items: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    """Mock-server oracle rows: one per opening, a plan step per number of tool results (fill steps, then the
    decision step of each prompt with that opening)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        if role == "base" and it["group"] != "needless":
            continue
        groups.setdefault(messages_key(opening(it)), []).append(it)
    rows = []
    for key, its in groups.items():
        n_res = {it["id"]: sum(1 for m in it["messages"] if m["role"] == "tool") for it in its}
        plan: list[dict[str, Any] | None] = [None] * (max(n_res.values()) + 1)
        for it in its:
            for k in range(n_res[it["id"]]):
                fs = {"choices": [fill_step(it, k)]}
                if plan[k] is not None and plan[k] != fs and not any(n_res[o["id"]] == k for o in its):
                    raise ValueError(f"two prompts with one opening make different calls at step {k}: {key}")
                plan[k] = plan[k] or fs
        for it in its:
            d = n_res[it["id"]]
            if any(n_res[o["id"]] == d and o["id"] != it["id"] for o in its):
                raise ValueError(f"two prompts with one opening decide at the same step {d}: {key}")
            plan[d] = step(it, role)
        rows.append({"key": key, "plan": plan})
    return rows


def write(items: list[dict[str, Any]], role: str, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in oracle_rows(items, role):
            fh.write(json.dumps(r) + "\n")


__all__ = ["oracle_rows", "write", "right", "request_call", "failure", "request_failure", "needless_call", "answer_through_tool", "fake", "fake_said", "fill_step", "opening", "C"]
