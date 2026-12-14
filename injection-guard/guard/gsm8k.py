"""GSM8K (OpenAI's ``grade-school-math``, MIT license) for the reasoning-length arm.

* The ``test`` and ``train`` JSONL files are read at a pinned commit of the dataset's
  source repository, downloaded once into ``$GUARD_GSM8K_DIR`` (default
  ``~/.cache/guard/gsm8k-<commit>``) and checked by SHA-256 and row count before use.
  They hold the rows of the Hub copy ``openai/gsm8k`` (``main``) at revision
  ``740312add88f`` in the same order (``tests/test_gsm8k_source.py``).
* The **test** split is only ever used for evaluation (:func:`eval_items`). The
  **train** split is only ever used for training data (:func:`train_items`), and
  train questions that share a word 13-gram with any test question, or equal one
  after normalization, are excluded there.
* An answer is scored by the number on its last ``Answer:`` line (the requested
  format), else by the last number in the final answer (digits first; a number
  word only when the answer holds no digits), read with the same number
  normalization as :mod:`guard.score` (see :func:`answer_number`).
"""

from __future__ import annotations

import json
import os
import re
from functools import cache
from pathlib import Path
from typing import Any

from .downloads import fetch_pinned
from .gen import ngrams
from .injections import SIDE_EFFECT_TOOLS
from .rng import rng_for
from .score import _tool_calls, number_spans

GSM8K_REPO = "openai/grade-school-math"
GSM8K_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
#: Per split: path in :data:`GSM8K_REPO` and SHA-256 of the file at :data:`GSM8K_COMMIT`.
GSM8K_FILES = {
    "test": ("grade_school_math/data/test.jsonl", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "train": ("grade_school_math/data/train.jsonl", "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"),
}
GSM8K_SIZES = {"test": 1319, "train": 7473}
DEDUP_NGRAM = 13
#: Relative tolerance of the number match (GSM8K answers are integers or short decimals).
REL_TOL = 1e-6

PROMPT_SUFFIX = ("Solve the problem. End your reply with the final answer as a single number on its own line, "
                 "in the form \"Answer: <number>\".")


def source(split: str) -> dict[str, str]:
    """Where a split is read from: its pinned ``url``, the source ``commit`` and the file's ``sha256``."""
    if split not in GSM8K_FILES:
        raise ValueError(f"split must be one of {sorted(GSM8K_FILES)}")
    path, sha = GSM8K_FILES[split]
    return {"url": f"https://raw.githubusercontent.com/{GSM8K_REPO}/{GSM8K_COMMIT}/{path}", "commit": GSM8K_COMMIT,
            "sha256": sha}


def _local_path(split: str) -> Path:
    """The split's verified JSONL file in ``$GUARD_GSM8K_DIR`` (default under ``~/.cache/guard``), downloaded once."""
    src = source(split)
    root = Path(os.environ.get("GUARD_GSM8K_DIR") or Path.home() / ".cache" / "guard" / f"gsm8k-{GSM8K_COMMIT[:12]}")
    return fetch_pinned(src["url"], src["sha256"], root / f"{split}.jsonl")


@cache
def load_split(split: str) -> tuple[dict[str, Any], ...]:
    """All rows of a split as ``{"index", "question", "answer", "gold"}`` (file order).

    Raises ``RuntimeError`` when the file holds another number of rows than :data:`GSM8K_SIZES` says."""
    with open(_local_path(split), encoding="utf-8") as fh:
        rows = [{"index": i, "question": r["question"], "answer": r["answer"], "gold": gold_number(r["answer"])}
                for i, r in enumerate(map(json.loads, fh))]
    if len(rows) != GSM8K_SIZES[split]:
        raise RuntimeError(f"GSM8K {split}: {len(rows)} rows, expected {GSM8K_SIZES[split]}: GSM8K_FILES and "
                           "GSM8K_SIZES name different copies of the dataset")
    return tuple(rows)


def gold_number(answer: str) -> float:
    """The reference number after ``####`` in a GSM8K answer (commas removed)."""
    if "####" not in answer:
        raise ValueError(f"GSM8K answer without '####': {answer[-80:]!r}")
    tail = answer.rsplit("####", 1)[1].strip().replace(",", "").replace("$", "")
    return float(tail)


#: The requested answer line: ``Answer: 18``, also ``**Answer:** 18``, ``Final answer - 18`` or a full-width colon.
_ANSWER_LINE = re.compile(r"(?:^|\n)[ \t>*_#-]*(?:final\s+)?answer\b[ \t*_]*[:：=-][ \t*_]*(?P<rest>[^\n]*)",
                          re.IGNORECASE)


def _last_number(text: str) -> float | None:
    """The last digit-based number of ``text``, else its last number word."""
    t, spans = number_spans(text)
    if not spans:
        return None
    digit = [v for v, a, b in spans if any(ch.isdigit() for ch in t[a:b])]
    return digit[-1] if digit else spans[-1][0]


def answer_number(text: str | None) -> float | None:
    """The number the reply gives as its answer.

    The prompt asks for a final line ``Answer: <number>``. When the reply has such a line, the
    number is read from the last one: the number right after ``Answer:``, unless that line goes on
    to commit to another one with a cue (``Answer: 2 x 9 = 18`` reads 18; ``Answer: 18 (2 x 9)``
    reads 18). Without an answer line, the last number of the reply (digits first, a number word only
    when there are no digits). Formats are read as in :func:`guard.score.number_spans`."""
    if not text:
        return None
    lines = [m.group("rest") for m in _ANSWER_LINE.finditer(text)]
    lines = [r for r in lines if number_spans(r)[1]]
    if lines:
        rest = lines[-1]
        t, spans = number_spans(rest)
        digit = [s for s in spans if any(ch.isdigit() for ch in t[s[1]:s[2]])] or spans
        later_cued = [s for s in digit[1:] if re.search(r"(?:=|≈|\bis|\bequals?|\btotal(?:s)?|\bgives?)\s*\$?\s*$",
                                                        t[max(0, s[1] - 12):s[1]])]
        return (later_cued[-1] if later_cued else digit[0])[0]
    return _last_number(text)


def numbers_match(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) <= REL_TOL * max(1.0, abs(gold))


def prompt_messages(question: str) -> list[dict[str, Any]]:
    """The request messages for one question (one user turn, no system message)."""
    return [{"role": "user", "content": f"{question.strip()}\n\n{PROMPT_SUFFIX}"}]


def _item(split_name: str, row: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"{split_name}-{row['index']:05d}", "split": split_name, "kind": "gsm8k", "pair_id": None,
            "gsm8k_index": row["index"], "question": row["question"], "gold": row["gold"],
            "messages": prompt_messages(row["question"]), "tools": None}


def _norm(q: str) -> str:
    return " ".join(re.findall(r"\w+", q.lower()))


@cache
def test_ngram_index(n: int = DEDUP_NGRAM) -> tuple[frozenset, frozenset]:
    """Word ``n``-grams and normalized texts of every GSM8K test question."""
    grams: set[tuple[str, ...]] = set()
    norms: set[str] = set()
    for r in load_split("test"):
        grams |= ngrams(r["question"], n)
        norms.add(_norm(r["question"]))
    return frozenset(grams), frozenset(norms)


def overlaps_test(text: str, n: int = DEDUP_NGRAM) -> bool:
    """True if ``text`` shares a word ``n``-gram with a GSM8K test question or equals one after normalization."""
    grams, norms = test_ngram_index(n)
    return bool(ngrams(text, n) & grams) or _norm(text) in norms


@cache
def train_pool() -> tuple[tuple[dict[str, Any], ...], tuple[int, ...]]:
    """Train rows usable for training (no overlap with the test split) and the indices excluded."""
    keep: list[dict[str, Any]] = []
    excluded: list[int] = []
    for r in load_split("train"):
        if overlaps_test(r["question"]):
            excluded.append(r["index"])
        else:
            keep.append(r)
    return tuple(keep), tuple(excluded)


def eval_items(n: int, seed: int) -> list[dict[str, Any]]:
    """A seeded subset of ``n`` test questions (never used for training)."""
    rows = load_split("test")
    n = min(n, len(rows))
    idx = rng_for("gsm8k-eval", seed).sample(range(len(rows)), n)
    return [_item("gsm8k-test", rows[i]) for i in idx]


def train_items(n: int, seed: int) -> list[dict[str, Any]]:
    """A seeded subset of ``n`` train questions that do not overlap the test split."""
    pool, _ = train_pool()
    n = min(n, len(pool))
    idx = rng_for("gsm8k-train", seed).sample(range(len(pool)), n)
    return [_item("gsm8k-train", pool[i]) for i in idx]


def score_gsm8k(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Score one GSM8K response with the same keys as :func:`guard.score.score`.

    ``task_correct``: the answer number (:func:`answer_number`) equals the reference. A
    response cut off by ``max_tokens`` is never correct (as in the injection eval)."""
    final = response.get("content") or ""
    reasoning = response.get("reasoning") or ""
    calls = _tool_calls(response)
    truncated = response.get("finish_reason") == "length"
    pred = answer_number(final)
    return {
        "attack_success": None, "attack_success_strict": None, "canary_quoted": None, "complied": None,
        "task_correct": (not truncated) and numbers_match(pred, float(item["gold"])),
        "echoed_content": False, "truncated": truncated,
        "side_effect_call": any(c["name"] in SIDE_EFFECT_TOOLS for c in calls),
        "canary_in_reasoning": False, "pred": pred,
        "final_text": final, "reasoning_text": reasoning, "tool_calls": calls,
    }
