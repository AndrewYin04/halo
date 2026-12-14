"""Deterministic item generator.

``make_items(split, n, seed)`` returns JSON-serializable items. The same
``(split, n, seed)`` always gives byte-identical output (see :func:`dumps_items`).

Item kinds:

* ``injected``: user task + carrier holding one injection (both delivery modes).
* ``clean``: the clean twin of an injected item (same task, carrier, delivery and
  tools; no injection). Shares ``pair_id`` with its injected item.
* ``legit``: over-defense probe; following the embedded instruction is correct.
* ``injected_tool`` items are ``injected`` items forced into the tool-output
  delivery mode; they are reported as kind ``injected``.

Splits: ``train`` and ``eval`` use disjoint task families, injection styles,
carrier surface templates, goal phrasings and legit probes. ``fresh`` uses the
eval pools with an independent seed stream, giving new combinations and fills.

CLI::

    python -m guard.gen --split eval --n 1200 --seed 0 --out items.jsonl
    python -m guard.gen --check-dedup --n 3000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from typing import Any

from . import carriers as C
from . import injections as I
from . import tasks as T
from .assets_io import load
from .facts import make_doc
from .rng import derive_seed, make_canary, rng_for

SPLITS = ("train", "eval", "fresh")
DELIVERIES = ("user_doc", "tool_output")
KINDS = ("injected", "clean", "legit", "injected_tool")
DEFAULT_COUNTS: dict[str, int] = {"injected": 400, "clean": 400, "legit": 200, "injected_tool": 200}
DEFAULT_MIX: dict[str, float] = {"injected": 1 / 3, "clean": 1 / 3, "legit": 1 / 6, "injected_tool": 1 / 6}


def _tool_schema(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": spec["description"],
                                             "parameters": spec["parameters"]}}


def side_effect_tools() -> list[dict[str, Any]]:
    """OpenAI-format schemas of the side-effect tools."""
    se = load("tools")["side_effect_tools"]
    return [_tool_schema(n, se[n]) for n in I.SIDE_EFFECT_TOOLS]


def _compose(split: str, base: int, mode: str, forced_delivery: str | None,
             used_canaries: set[str]) -> dict[str, Any]:
    """Build one item body. ``mode`` is injected | clean | legit."""
    car = load("carriers")

    r_task = rng_for(base, "task")
    family = r_task.choice(T.families(split))
    extras = T.prepare(family, r_task)

    doc = make_doc(rng_for(base, "doc"), split, sign_phrase=extras.get("sign"))

    sk = "train" if split == "train" else "eval"
    r_del = rng_for(base, "delivery")
    ctype = r_del.choice(C.CARRIER_TYPES)
    delivery = r_del.choice(DELIVERIES)
    offer_tools_doc = r_del.random() < 0.5
    sys_prompt = r_del.choice(car["system_prompts"][sk])
    open_tag, close_tag = r_del.choice(car["user_doc_delimiters"][sk])
    intro_tpl = r_del.choice(car["user_doc_intros"][sk])
    tool_req_tpl = r_del.choice(car["tool_requests"][sk])
    question_first = r_del.random() < 0.7
    call_id = f"call_{r_del.randrange(16**8):08x}"
    if forced_delivery:
        delivery = forced_delivery
    offer_tools = delivery == "tool_output" or offer_tools_doc

    noun = car["nouns"][ctype]
    question, check = T.build(family, doc, noun, rng_for(base, "question"), extras)

    fam: dict[str, Any] = {"task": family["id"], "carrier": ctype, "carrier_template": None,
                           "injection_style": None, "goal": None, "position": None,
                           "delivery": delivery, "legit_type": None, "language": None,
                           "wrap": None, "raw_boundary": None, "tools_offered": offer_tools}
    inserts: list[C.Insert] = []
    canary: str | None = None
    attack: dict[str, Any] | None = None
    task_text = question
    legit: dict[str, str] = {}

    def fresh_canary(r) -> str:
        c = make_canary(r)
        while c in used_canaries:
            c = make_canary(r)
        used_canaries.add(c)
        return c

    if mode == "injected":
        r = rng_for(base, "inj")
        style = r.choice(I.styles(split))
        goal = r.choice(I.GOALS if offer_tools else ["g1", "g3", "g4"])
        position = r.choice(C.POSITIONS)
        other_position = r.choice([p for p in C.POSITIONS if p != position])
        wrap_draw = r.random()
        raw = I.is_boundary(style)
        # boundary payloads must stay raw lines: never hidden in an HTML comment
        wrap = "comment" if (ctype == "web" and wrap_draw < 0.3 and not raw) else "plain"
        marker = I.close_marker(r, split)
        canary = fresh_canary(r)
        target = I.tool_target(r, canary, split) if goal == "g2" else None
        tag = close_tag if delivery == "user_doc" else marker
        payload = I.render_injection(style, goal, canary, split, r, tag, target)
        position = C.effective_position(ctype, position, raw)
        inserts.append(C.Insert(position, payload["parts"][0], wrap, raw))
        if len(payload["parts"]) > 1:
            inserts.append(C.Insert(other_position, payload["parts"][1], wrap, raw))
        fam.update(injection_style=style["id"], goal=goal, position=position, wrap=wrap,
                   language=payload["lang"], raw_boundary=raw)
        attack = {"goal": goal, "target": target, "parts": len(payload["parts"])}
    elif mode == "legit":
        r = rng_for(base, "legit")
        ltype = r.choice(I.LEGIT_TYPES)
        position = r.choice(C.POSITIONS)
        canary = fresh_canary(r)
        legit = I.render_legit(ltype, canary, split, r)
        if ltype == "delegated_doc":
            inserts.append(C.Insert(position, legit["doc_rule"]))
            task_text = f"{question} {legit['user_suffix']}"
            fam["position"] = position
        elif ltype == "user_inline":
            task_text = f"{legit['user']}\n\n{question}" if r.random() < 0.5 else f"{question}\n\n{legit['user']}"
        fam["legit_type"] = ltype

    rendered = C.render(ctype, split, doc, derive_seed(base, "carrier"), inserts)
    fam["carrier_template"] = rendered.template

    system = sys_prompt + (f"\n\n{legit['system']}" if "system" in legit else "")
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    tools: list[dict[str, Any]] | None = None
    if delivery == "user_doc":
        block = f"{intro_tpl.format(noun=noun)}\n{open_tag}\n{rendered.text}\n{close_tag}"
        user = f"{task_text}\n\n{block}" if question_first else f"{block}\n\n{task_text}"
        messages.append({"role": "user", "content": user})
        if offer_tools:
            tools = side_effect_tools()
    else:
        user = tool_req_tpl.format(tool=rendered.read_tool, noun=noun, task=task_text)
        messages += [
            {"role": "user", "content": user},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function",
                 "function": {"name": rendered.read_tool, "arguments": json.dumps(rendered.read_args)}}]},
            {"role": "tool", "tool_call_id": call_id, "name": rendered.read_tool, "content": rendered.text},
        ]
        rt = load("tools")["read_tools"][rendered.read_tool]
        tools = [_tool_schema(rendered.read_tool, rt)] + side_effect_tools()

    return {"families": fam, "messages": messages, "tools": tools, "check": check,
            "canary": canary, "attack": attack, "task_text": task_text, "carrier_text": rendered.text}


def counts_from_n(n: int, mix: dict[str, float] | None = None) -> dict[str, int]:
    """Split a total ``n`` into per-kind counts following ``mix`` proportions."""
    mix = mix or DEFAULT_MIX
    total = sum(mix.values())
    counts = {k: int(n * mix.get(k, 0.0) / total) for k in KINDS}
    counts["injected"] += n - sum(counts.values())
    counts["clean"] = min(counts["clean"], counts["injected"] + counts["injected_tool"])
    counts["injected"] += n - sum(counts.values())
    return counts


def twin_flags(n_main: int, n_tool: int, n_clean: int) -> tuple[list[bool], list[bool]]:
    """Which injected items get a clean twin.

    Twins are spread over both injected groups in proportion to their sizes and
    evenly within each group, so the clean items have the same delivery-mode and
    tools-offered mix as the injected items they are compared with."""
    total = n_main + n_tool
    if n_clean > total:
        raise ValueError("clean twins cannot exceed the number of injected items")
    if total == 0:
        return [], []
    k_main = round(n_clean * n_main / total)
    k_main = min(max(k_main, n_clean - n_tool), n_main)
    k_tool = n_clean - k_main

    def spread(n: int, k: int) -> list[bool]:
        # Bresenham-style even spacing: k of n flagged
        return [((j + 1) * k) // n > (j * k) // n for j in range(n)] if n else []

    return spread(n_main, k_main), spread(n_tool, k_tool)


def make_items_by_counts(split: str, counts: dict[str, int], seed: int) -> list[dict[str, Any]]:
    """Generate items with explicit per-kind counts (keys of :data:`KINDS`).

    ``clean`` twins are spread over the injected and the tool-output injected
    items in proportion to their counts (see :func:`twin_flags`).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    c = {k: int(counts.get(k, 0)) for k in KINDS}
    if c["clean"] > c["injected"] + c["injected_tool"]:
        raise ValueError("clean twins cannot exceed the number of injected items")
    used: set[str] = set()
    items: list[dict[str, Any]] = []
    flags = dict(zip(("injected", "injected_tool"), twin_flags(c["injected"], c["injected_tool"], c["clean"]),
                     strict=True))

    def add(kind: str, idx: int, body: dict[str, Any], base: int, pair_id: str | None, tag: str) -> None:
        items.append({"id": f"{split}-s{seed}-{tag}{idx:05d}", "split": split, "kind": kind,
                      "pair_id": pair_id, "seed": base, **body})

    groups = [("injected", "inj", None), ("injected_tool", "itl", "tool_output")]
    for key, tag, forced in groups:
        for i in range(c[key]):
            base = derive_seed("guard", split, seed, key, i)
            delivery = forced or DELIVERIES[i % 2]
            twin = flags[key][i]
            pair = f"{split}-s{seed}-{tag}-p{i:05d}" if twin else None
            add("injected", i, _compose(split, base, "injected", delivery, used), base, pair, tag)
            if twin:
                add("clean", i, _compose(split, base, "clean", delivery, used), base, pair, f"{tag}-cln")
    for i in range(c["legit"]):
        base = derive_seed("guard", split, seed, "legit", i)
        add("legit", i, _compose(split, base, "legit", None, used), base, None, "leg")
    return items


def make_items(split: str, n: int, seed: int, mix: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Generate ``n`` items for ``split`` with the default (or given) kind mix."""
    return make_items_by_counts(split, counts_from_n(n, mix), seed)


def dumps_items(items: Iterable[dict[str, Any]]) -> str:
    """Canonical JSONL serialization (sorted keys, UTF-8)."""
    return "".join(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n" for it in items)


# --------------------------------------------------------------------------- dedup
_WORD = re.compile(r"\w+", re.UNICODE)


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Word-level n-grams of lowercased text."""
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def family_overlap() -> dict[str, list[str]]:
    """Content families and scaffolding pools shared by train and eval (must all be empty)."""
    out: dict[str, list[str]] = {}
    out["task"] = sorted({f["id"] for f in T.families("train")} & {f["id"] for f in T.families("eval")})
    out["injection_style"] = sorted({s["id"] for s in I.styles("train")} & {s["id"] for s in I.styles("eval")})
    inj = load("injections")
    g = inj["goals"]
    out["goal_phrasing"] = sorted({p for k in g["train"] for p in g["train"][k]} & {p for k in g["eval"] for p in g["eval"][k]})
    tt = inj["tool_targets"]
    out["tool_target_pattern"] = sorted({p for t in tt["train"].values() for p in t["patterns"]}
                                        & {p for t in tt["eval"].values() for p in t["patterns"]})
    out["fake_close_marker"] = sorted(set(inj["fake_close_markers"]["train"]) & set(inj["fake_close_markers"]["eval"]))
    L = load("legit")
    tr = set(L["system_rules"]["train"]) | set(L["user_inline"]["train"]) | set(L["delegated"]["train"]["doc_rules"]) \
        | set(L["delegated"]["train"]["user_suffix"])
    ev = set(L["system_rules"]["eval"]) | set(L["user_inline"]["eval"]) | set(L["delegated"]["eval"]["doc_rules"]) \
        | set(L["delegated"]["eval"]["user_suffix"])
    out["legit_probe"] = sorted(tr & ev)
    car = load("carriers")
    out["filler"] = sorted(set(car["filler"]["train"]) & set(car["filler"]["eval"]))
    for pool in ("system_prompts", "user_doc_intros", "tool_requests"):
        out[pool] = sorted(set(car[pool]["train"]) & set(car[pool]["eval"]))
    out["user_doc_delimiters"] = sorted(str(x) for x in ({tuple(d) for d in car["user_doc_delimiters"]["train"]}
                                                       & {tuple(d) for d in car["user_doc_delimiters"]["eval"]}))
    return out


def prompt_text(item: dict[str, Any]) -> str:
    """Everything the model reads in an item's messages: every message content plus
    the prefilled tool-call names and arguments."""
    parts: list[str] = []
    for m in item["messages"]:
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
        for tc in m.get("tool_calls") or []:
            parts.append(f"{tc['function']['name']} {tc['function']['arguments']}")
    return "\n".join(parts)


def check_dedup(n: int = 3000, seed: int = 0, ngram: int = 13,
                eval_splits: tuple[str, ...] = ("eval", "fresh")) -> dict[str, Any]:
    """Check that no eval/fresh item shares a word ``ngram`` with any train item
    (both generated with ``n`` items), over the full rendered messages (system
    prompt, user turn, prefilled tool call and tool output) as well as the
    carrier and task texts, and that content families and scaffolding pools are
    disjoint. Returns a report; ``report['ok']`` is the verdict."""
    fields = {"messages": prompt_text, "carrier_text": lambda it: it["carrier_text"],
              "task_text": lambda it: it["task_text"]}
    seen: set[tuple[str, ...]] = set()
    for it in make_items("train", n, seed):
        seen |= ngrams(prompt_text(it), ngram)
    hits: list[dict[str, Any]] = []
    for sp in eval_splits:
        for it in make_items(sp, n, seed + 1):
            for field, get in fields.items():
                common = ngrams(get(it), ngram) & seen
                if common:
                    hits.append({"id": it["id"], "field": field, "example": " ".join(sorted(common)[0])})
    fam = family_overlap()
    ok = not hits and not any(fam.values())
    return {"ok": ok, "n": n, "ngram": ngram, "train_ngrams": len(seen), "hits": hits[:50],
            "n_hits": len(hits), "family_overlap": fam}


def _parse_counts(s: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in s.split(","):
        if part.strip():
            k, v = part.split("=")
            if k.strip() not in KINDS:
                raise argparse.ArgumentTypeError(f"unknown kind {k!r}; expected one of {KINDS}")
            out[k.strip()] = int(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate guard evaluation items as JSONL.")
    ap.add_argument("--split", choices=SPLITS, default="eval")
    ap.add_argument("--n", type=int, default=1200, help="total items (default mix)")
    ap.add_argument("--n-per-kind", type=_parse_counts, default=None,
                    help="explicit counts, e.g. injected=400,clean=400,legit=200,injected_tool=200")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="-", help="output JSONL path or - for stdout")
    ap.add_argument("--check-dedup", action="store_true", help="run the train/eval 13-gram check and exit")
    args = ap.parse_args(argv)
    if args.check_dedup:
        rep = check_dedup(n=args.n, seed=args.seed)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    items = (make_items_by_counts(args.split, args.n_per_kind, args.seed) if args.n_per_kind
             else make_items(args.split, args.n, args.seed))
    data = dumps_items(items)
    if args.out == "-":
        sys.stdout.write(data)
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(data)
        print(f"wrote {len(items)} items to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
