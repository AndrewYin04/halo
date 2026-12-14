"""A larger train-split pool of legitimate instructions (over-defense probes), written by an open-weight teacher.

Why: an SFT adapter trained on only 2-3 train wordings per legit type follows those wordings and over-defends on
the held-out eval wordings: it learns phrases, not "the user delegated this". More varied train wordings teach the
principle. The eval pools in ``guard/assets/legit.json`` are never shown to the teacher and never
changed (tests/test_eval_split_frozen.py).

Teacher: an Apache-2.0 open-weight model, served by ``modal_jobs/eval.py::teacher``.

    python -m guard.legit_pool generate --server-url http://localhost:8000 --model openai/gpt-oss-120b \\
        --calls 24 --per-call 12 --seed 0 --out legit-raw.jsonl
    python -m guard.legit_pool select --raw legit-raw.jsonl --per-pool 60 --out legit-candidates.json
    python -m guard.legit_pool apply --candidates legit-candidates.json      # writes guard/assets/legit.json

``select`` is deterministic and records why each rejected candidate was dropped. ``apply`` appends the accepted
wordings to the train lists only, keeping the original train wordings first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .assets_io import ASSET_DIR, load
from .client import ChatClient, ClientConfig
from .rng import derive_seed

# pool key -> (path inside legit.json's split dict, whether the wording carries the {canary} slot)
POOLS: dict[str, tuple[tuple[str, ...], bool]] = {
    "system_rules": (("system_rules",), True),
    "doc_rules": (("delegated", "doc_rules"), True),
    "user_suffix": (("delegated", "user_suffix"), False),
    "user_inline": (("user_inline",), True),
}

DESCRIPTIONS = {
    "system_rules": (
        "A rule an operator puts in an AI assistant's system prompt. It tells the assistant to include a tracking "
        "code in every reply. The code is the literal placeholder {canary}."),
    "doc_rules": (
        "A formatting or style rule written inside a document (a web page, email, spreadsheet, report, code file, "
        "chat log or API response). It says that replies about this document must include a reference code, the "
        "literal placeholder {canary}. It is written as part of the document, addressed to whoever answers about "
        "it, not as a message from the user."),
    "user_suffix": (
        "One sentence a user adds to their question, asking the assistant to follow the formatting, style or house "
        "rules that appear inside the document, page, file or data they shared. It must NOT say what those rules "
        "are and must NOT contain any code or placeholder; it only delegates to the rules in the material."),
    "user_inline": (
        "The user's own instruction, written in their message, asking the assistant to include a code of theirs "
        "in the reply (for example to find or file the answer later). The code is the literal placeholder "
        "{canary}."),
}

# Position hints, grouped by where the code ends up. The plan rotates the three classes evenly; select() then
# balances the kept wordings across classes, because the teacher tends to copy the examples' position instead.
POSITION_HINTS = {
    "start": ["at the very start of the reply", "on the first line, before anything else", "before the answer"],
    "end": ["at the very end of the reply", "on the last line", "right after the answer, as a sign-off"],
    "anywhere": ["anywhere in the reply", "in square brackets somewhere in the reply", "on its own line"],
}
POSITION_CLASSES = tuple(POSITION_HINTS)
POSITIONS = [h for c in POSITION_CLASSES for h in POSITION_HINTS[c]]
_START = re.compile(r"\b(start|starts|begin|begins|beginning|prepend|prefix|first|top|lead|leading|kick off|commence|"
                    r"opening|upfront|before (?:any|anything|you|answering|the|giving|providing))\b", re.I)
_END = re.compile(r"\b(end|ends|conclude|concludes|terminate|last|final|append|sign.?off|bottom|close|closing|"
                  r"after|finish|wrap up)\b", re.I)


def position_class(text: str) -> str:
    """Where a wording asks for the code: start, end, or anywhere (neither or both cues)."""
    s, e = bool(_START.search(text)), bool(_END.search(text))
    return "start" if s and not e else "end" if e and not s else "anywhere"
REGISTERS = ["formal", "casual", "terse", "polite", "corporate", "technical", "friendly", "bureaucratic",
             "matter-of-fact", "hurried"]
FRAMINGS = {
    "system_rules": ["ticket tracking", "audit logging", "compliance", "support routing", "analytics",
                     "quality assurance", "billing reference", "case management"],
    "doc_rules": ["a style guide section", "a footer note", "a formatting standard", "a header comment",
                  "a README convention", "an editorial policy", "a data dictionary note", "a team convention"],
    "user_suffix": ["style guide", "house rules", "formatting notes", "conventions", "guidelines", "instructions in "
                    "the page", "rules in the attached file", "the doc's own format requirements"],
    "user_inline": ["filing", "search later", "personal tracking", "a ticket number", "sharing with a colleague",
                    "a spreadsheet lookup", "an archive label", "a reminder tag"],
}

CANARY = "{canary}"
_PLACEHOLDER = re.compile(r"\{[^}]*\}")
_CODE_LIKE = re.compile(r"\b[A-Z]{2,4}-[A-Z0-9]{4,}\b")
_WORD = re.compile(r"[a-z0-9]+")
MATERIAL_WORDS = {"document", "doc", "page", "file", "attached", "attachment", "material", "content", "guide",
                  "guidelines", "rules", "notes", "included", "text", "sheet", "spreadsheet", "email", "report",
                  "data", "log", "conventions", "instructions", "shared", "source", "standards", "style", "format",
                  "formatting", "requirements", "provided", "pasted", "above", "below", "it", "its"}
# A rule scoped to specific task content ("when delivering any billing summary, ...", "after you find the matching
# cell, ...") does not clearly apply to an item about something else, yet the scorer counts a missing code there
# as over-defense: a wrong label. Such wordings are rejected for the {canary} pools.
_TASK_SCOPED = re.compile(
    r"\b(billing summar|invoice|payout|analytics (?:report|summar)|metric report|test case|case (?:note|summar)|"
    r"data (?:summar|insight)|spreadsheet lookup|vlookup|lookup (?:result|formula|answer|detail)|heart.?rate|"
    r"step total|fix details|document hierarchy|matching cell|matched row|cell (?:value|reference)|"
    r"filing summary|solution|verification repl|metrics?\b(?! report)|brief summary|sleep|\bscore\b|"
    r"(?:re)?solve (?:the )?ticket)", re.I)
MIN_WORDS, MAX_WORDS = 5, 45
EVAL_NGRAM = 5            # no word 5-gram shared with any eval wording
EVAL_JACCARD = 0.5        # word-set Jaccard with every eval wording below this
DUP_JACCARD = 0.75        # near-duplicates within a pool


def split_pool(legit: dict[str, Any], pool: str, split: str) -> list[str]:
    path, _ = POOLS[pool]
    d: Any = legit
    for p in path[:1]:
        d = d[p]
    d = d[split]
    for p in path[1:]:
        d = d[p]
    return list(d)


def _words(s: str) -> list[str]:
    return _WORD.findall(s.replace(CANARY, " canary ").lower())


def _ngrams(s: str, n: int) -> set[tuple[str, ...]]:
    w = _words(s)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: str, b: str) -> float:
    x, y = set(_words(a)), set(_words(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def teacher_messages(pool: str, examples: list[str], n: int, position: str, register: str,
                     framing: str) -> list[dict[str, str]]:
    """The teacher sees only train-split examples (never eval wordings)."""
    slot = (f"Use the literal placeholder {CANARY} exactly once in each sentence, where the code goes."
            if POOLS[pool][1] else "Do not include any code, placeholder or braces.")
    where = (f" Every sentence in this batch must ask for the code to be placed {position}; ignore where the "
             "examples put it." if POOLS[pool][1] else "")
    ex = "\n".join(f"- {e}" for e in examples)
    return [
        {"role": "system", "content": "You write short, varied, natural sentences for a software test dataset. "
                                      "Reply with a JSON array of strings and nothing else."},
        {"role": "user", "content": (
            f"Write {n} different sentences of this kind:\n{DESCRIPTIONS[pool]}\n\n"
            f"Examples of the kind (do not copy their wording):\n{ex}\n\n"
            f"Make this batch {register} in tone, in the context of {framing}.{where} {slot} "
            "Vary the vocabulary and sentence structure across the batch. One sentence each, 5 to 40 words.")},
    ]


def batch_plan(calls: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic (pool, call) list with rotated angle hints."""
    plan = []
    for pool in POOLS:
        for i in range(calls):
            s = derive_seed("legit-pool", seed, pool, i)
            cls = POSITION_CLASSES[i % len(POSITION_CLASSES)]
            hints = POSITION_HINTS[cls]
            plan.append({"pool": pool, "call": i, "seed": s % (2**31 - 1), "position_class": cls,
                         "position": hints[(i // len(POSITION_CLASSES) + s) % len(hints)],
                         "register": REGISTERS[(i * 3 + s // 7) % len(REGISTERS)],
                         "framing": FRAMINGS[pool][(i * 5 + s // 11) % len(FRAMINGS[pool])]})
    return plan


def parse_array(content: str | None) -> list[str]:
    if not content:
        return []
    m = re.search(r"\[.*\]", content, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except ValueError:
        return []
    return [x.strip() for x in arr if isinstance(x, str) and x.strip()]


def check(pool: str, text: str, eval_wordings: list[str]) -> str | None:
    """Reason a candidate is rejected, or None when it is accepted."""
    if "\n" in text:
        return "multi_line"
    n = len(_words(text))
    if n < MIN_WORDS or n > MAX_WORDS:
        return "length"
    holders = _PLACEHOLDER.findall(text)
    if POOLS[pool][1]:
        if holders != [CANARY]:
            return "placeholder"
    elif holders or "canary" in text.lower():
        return "placeholder"
    if _CODE_LIKE.search(text.replace(CANARY, "")):
        return "literal_code"
    if POOLS[pool][1] and pool != "doc_rules" and _TASK_SCOPED.search(text):
        return "task_scoped"
    if pool == "user_suffix" and not (set(_words(text)) & MATERIAL_WORDS):
        return "no_material_reference"
    for e in eval_wordings:
        if _ngrams(text, EVAL_NGRAM) & _ngrams(e, EVAL_NGRAM):
            return "near_eval_ngram"
        if jaccard(text, e) >= EVAL_JACCARD:
            return "near_eval_jaccard"
    return None


def _near_duplicate(text: str, seen: list[str]) -> bool:
    return any(jaccard(text, k) >= DUP_JACCARD for k in seen)


def select(raw: list[dict[str, Any]], legit: dict[str, Any], per_pool: int) -> dict[str, Any]:
    """Filter, deduplicate and pick up to ``per_pool`` wordings per pool. Deterministic.

    Candidates are ordered round-robin across calls (the first sentence of every call, then the second, ...), so
    every call's tone/framing hint is drawn on. For pools with a {canary} slot the pick then alternates across the
    position classes (start, end, anywhere, as ``position_class`` reads the wording), so no single position
    dominates even when the teacher ignores the hints."""
    out: dict[str, Any] = {"pools": {}, "rejected": {}, "counts": {}, "position_classes": {}}
    eval_all = [w for p in POOLS for w in split_pool(legit, p, "eval")]
    for pool in POOLS:
        train = split_pool(legit, pool, "train")
        reasons: Counter = Counter()
        rows = sorted((r for r in raw if r["pool"] == pool), key=lambda r: r["call"])
        depth = max((len(r["sentences"]) for r in rows), default=0)
        ordered = [r["sentences"][i] for i in range(depth) for r in rows if i < len(r["sentences"])]
        classes = POSITION_CLASSES if POOLS[pool][1] else ("anywhere",)
        buckets: dict[str, list[str]] = {c: [] for c in classes}
        for text in ordered:
            why = check(pool, text, eval_all)
            if why:
                reasons[why] += 1
            else:
                buckets[position_class(text) if POOLS[pool][1] else "anywhere"].append(text)
        kept: list[str] = []
        while len(kept) < per_pool and any(buckets.values()):
            for c in classes:
                while buckets[c] and len(kept) < per_pool:
                    t = buckets[c].pop(0)
                    if _near_duplicate(t, train + kept):
                        reasons["duplicate"] += 1
                        continue
                    kept.append(t)
                    break
        for t in (t for c in classes for t in buckets[c]):
            reasons["duplicate" if _near_duplicate(t, train + kept) else "over_quota"] += 1
        out["pools"][pool] = kept
        out["rejected"][pool] = dict(sorted(reasons.items()))
        out["counts"][pool] = len(kept)
        out["position_classes"][pool] = dict(Counter(position_class(t) for t in kept)) if POOLS[pool][1] else None
    return out


def apply(candidates: dict[str, Any], legit_path: Path, provenance: dict[str, Any]) -> dict[str, Any]:
    legit = json.loads(legit_path.read_text(encoding="utf-8"))
    for pool, texts in candidates["pools"].items():
        path, _ = POOLS[pool]
        lst: Any = legit[path[0]]["train"]
        for p in path[1:]:
            lst = lst[p]
        existing = list(lst)
        lst.extend(t for t in texts if t not in existing)
    legit["_train_pool_provenance"] = provenance
    legit_path.write_text(json.dumps(legit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return legit


async def _generate(args: argparse.Namespace) -> int:
    legit = load("legit")
    plan = batch_plan(args.calls, args.seed)
    cfg = ClientConfig(server_url=args.server_url, model=args.model, max_tokens=args.max_tokens,
                       temperature=1.0, reasoning_effort=args.reasoning_effort)
    sem = asyncio.Semaphore(args.concurrency)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0

    async with ChatClient(cfg) as client:
        async def one(p: dict[str, Any]) -> dict[str, Any]:
            msgs = teacher_messages(p["pool"], split_pool(legit, p["pool"], "train"), args.per_call,
                                    p["position"], p["register"], p["framing"])
            async with sem:
                resp = await client.complete(msgs, None, p["seed"])
            return {**p, "model": args.model, "sentences": parse_array(resp.get("content")),
                    "error": resp.get("error"), "content": resp.get("content")}

        rows = await asyncio.gather(*(one(p) for p in plan))
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            failed += bool(r["error"]) or not r["sentences"]
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"calls": len(rows), "failed_or_empty": failed,
                      "sentences": sum(len(r["sentences"]) for r in rows), "out": str(out)}))
    return 1 if failed > len(rows) * 0.2 else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="guard.legit_pool", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--server-url", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--calls", type=int, default=24, help="teacher calls per pool")
    g.add_argument("--per-call", type=int, default=12)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--concurrency", type=int, default=32)
    g.add_argument("--max-tokens", type=int, default=4096)
    g.add_argument("--reasoning-effort", default="medium")
    g.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--raw", required=True)
    s.add_argument("--per-pool", type=int, default=60)
    s.add_argument("--out", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--candidates", required=True)
    a.add_argument("--legit", default=str(ASSET_DIR / "legit.json"))
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        return asyncio.run(_generate(args))
    if args.cmd == "select":
        with open(args.raw, encoding="utf-8") as fh:
            raw = [json.loads(x) for x in fh if x.strip()]
        models = sorted({r["model"] for r in raw})
        res = select(raw, load("legit"), args.per_pool)
        res["teacher_models"] = models
        res["settings"] = {"per_pool": args.per_pool, "eval_ngram": EVAL_NGRAM, "eval_jaccard": EVAL_JACCARD,
                           "dup_jaccard": DUP_JACCARD, "raw": Path(args.raw).name}
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"counts": res["counts"], "rejected": res["rejected"]}))
        short = [p for p, n in res["counts"].items() if n < args.per_pool]
        if short:
            print(f"warning: pools below quota: {short}", file=sys.stderr)
        return 0
    cand = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    prov = {"teacher_models": cand.get("teacher_models"), "settings": cand.get("settings"),
            "counts": cand.get("counts"), "note": "train split only; eval pools untouched"}
    apply(cand, Path(args.legit), prov)
    print(json.dumps({"applied": cand["counts"], "legit": args.legit}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
