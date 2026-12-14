"""General dev set: a selection proxy for the general-skills check, built from training splits only.

    python -m guard.devgeneral build --out data/devgeneral/items.jsonl [--used-rowmeta data/sft/sft.rowmeta.jsonl ...]
    python -m guard.general run --items data/devgeneral/items.jsonl --model NAME --seed 0 --efforts high \\
        --server-url http://localhost:8000 --out NAME-s0.general.jsonl
    python -m guard.devgeneral score --items data/devgeneral/items.jsonl --records NAME-s0.general.jsonl ... \\
        --out scored.jsonl

The general-skills check (``guard.general``: IFEval, MMLU-Redux-2.0, BFCL) and the GSM8K test split are never
used to choose a checkpoint. This set stands in for them when one has to be chosen: it asks questions the check
does not hold, in the check's own request format, so a model's replies take the same path.

* **Multiple choice** (:data:`MC_PER_SOURCE` questions from each source of :data:`SOURCES`, training splits):
  the prompt is ``guard.general.mmlu_prompt``, the template of the MMLU-Redux items, and the reply is scored by
  ``guard.general.score_mmlu`` (the letter on the last ``Answer:`` line). A source with more than four options
  keeps the correct one and three others drawn with the build seed, in their original order.
* **Maths** (:data:`MATH_N` GSM8K **train** questions that share no word 13-gram with the test split and are in
  none of the ``--used-rowmeta`` training files): ``guard.gsm8k.prompt_messages`` and ``guard.gsm8k.answer_number``,
  as ``guard.eval`` asks and scores the GSM8K test questions.

``guard.general run`` generates the replies unchanged (one request per item, the same client, limits and
record fields). A reply cut off by ``max_tokens`` is wrong, and a reply is *empty* when it has no text and no
tool call: ``guard.general``'s own definitions.

Every question is compared with what the tests hold before it may enter: the guard eval and fresh items, the
tool eval, GSM8K test and every string of the general-check items (``guard.callpairs.reply_ngram_index``, word
13-grams), and, for a question shorter than 13 words, its words as a run inside any general-check text. A
question that matches is left out; the build then repeats the comparison on the written items and refuses any
match. The build is a function of the seed, the pinned source files and the excluded GSM8K ids.

Never train on these items: the manifest lists every source id so that a training build can leave them out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pyarrow import parquet

from . import callpairs, general, gsm8k
from . import tooleval as T
from .build import REWARD_BUILD_DEDUP_SEEDS
from .datafiles import strings_in
from .downloads import fetch_pinned, sha256_file
from .rng import rng_for

#: Training splits read at a pinned revision of their Hub dataset repository; each file is checked by SHA-256.
#: Only sources under a permissive licence (MIT, Apache-2.0, CC-BY-4.0) and outside every test in use.
SOURCES: dict[str, dict[str, str]] = {
    "csqa": {"repo": "tau/commonsense_qa", "revision": "94630fe30dad47192a8546eb75f094926d47e155",
             "file": "data/train-00000-of-00001.parquet", "license": "MIT", "split": "train",
             "sha256": "b0449767ed986bfc2ca52b1244a46ef12f732756727f3cb0a4ab69ac8b3d282b"},
    "medmcqa": {"repo": "openlifescienceai/medmcqa", "revision": "91c6572c454088bf71b679ad90aa8dffcd0d5868",
                "file": "data/train-00000-of-00001.parquet", "license": "Apache-2.0", "split": "train",
                "sha256": "b119434ba551517a6ec0ba1f7e0b4c029165ed284a4704f262ce37c791c493c5"},
    "qasc": {"repo": "allenai/qasc", "revision": "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070",
             "file": "data/train-00000-of-00001.parquet", "license": "CC-BY-4.0", "split": "train",
             "sha256": "b9a297b5ab55f1605c7682ffbb7042c26d7ecb9ff1e1aa5a820d4e791c8302d1"},
    "aqua": {"repo": "deepmind/aqua_rat", "revision": "33301c6a050c96af81f63cad5562cb5363e88971",
             "file": "raw/train-00000-of-00001.parquet", "license": "Apache-2.0", "split": "train",
             "sha256": "b9e0ee4d72661e3d00002553fb210938f50528b42cc72809fde18b8119c96778"},
}
MC_PER_SOURCE = 300
MATH_N = 300
MATH_SOURCE = "gsm8k-train"
SEED = 45
BENCH_MC = "devmc"
BENCH_MATH = "devmath"
BENCHES = (BENCH_MC, BENCH_MATH)
NGRAM = 13
DEDUP_N = 1200
DEDUP_SEEDS = REWARD_BUILD_DEDUP_SEEDS
#: A question longer than this is left out (a pasted table or a broken row, not a question).
MAX_QUESTION_CHARS = 2000
MANIFEST_LABEL = ("general dev set: checkpoint-selection proxy from public training splits (ids, sources, hashes; "
                  "no payload text). Never training data.")
_GSM8K_ID = re.compile(r"^gsm8k-train-(\d+)$")
_WORD = re.compile(r"\w+", re.UNICODE)
_AQUA_OPTION = re.compile(r"^\s*[A-E]\s*\)\s*")


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- sources
def source_url(name: str) -> str:
    s = SOURCES[name]
    return f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['revision']}/{s['file']}"


def source_file(name: str, cache: str | Path | None = None) -> Path:
    """The source's pinned parquet file under ``cache`` (default ``$GUARD_DEVGENERAL_DIR``, else
    ``~/.cache/guard/devgeneral``), downloaded once and checked by SHA-256."""
    root = Path(cache or os.environ.get("GUARD_DEVGENERAL_DIR") or Path.home() / ".cache" / "guard" / "devgeneral")
    return fetch_pinned(source_url(name), SOURCES[name]["sha256"], root / f"{name}.parquet")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    return parquet.read_table(str(path)).to_pylist()


def _labelled(row: dict[str, Any]) -> tuple[list[str], int] | None:
    """Options and the correct one's position of a row with ``choices: {label, text}`` and ``answerKey``."""
    labels, texts = list(row["choices"]["label"]), list(row["choices"]["text"])
    if row.get("answerKey") not in labels or len(labels) != len(texts):
        return None
    return texts, labels.index(row["answerKey"])


def _medmcqa(row: dict[str, Any]) -> tuple[list[str], int] | None:
    if row.get("choice_type") != "single" or row.get("cop") not in (0, 1, 2, 3):
        return None
    return [row["opa"], row["opb"], row["opc"], row["opd"]], int(row["cop"])


def _aqua(row: dict[str, Any]) -> tuple[list[str], int] | None:
    options = [_AQUA_OPTION.sub("", o) for o in row["options"]]
    letters = "ABCDE"[:len(options)]
    if row.get("correct") not in letters:
        return None
    return options, letters.index(row["correct"])


_READERS = {"csqa": _labelled, "qasc": _labelled, "medmcqa": _medmcqa, "aqua": _aqua}


def norm(text: str) -> str:
    """Lowercased words joined by single spaces: the form two texts are compared in."""
    return " ".join(_WORD.findall(text.lower()))


def candidates(name: str, rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Usable questions of a source in file order, as ``{"src_id", "question", "choices", "answer"}`` (``answer``
    is a position), and how many rows were left out for each reason. A question is usable when it has text, at
    least four distinct non-empty options and a correct one, and is the first row with its normalized text."""
    out: list[dict[str, Any]] = []
    dropped: Counter = Counter()
    seen: set[str] = set()
    for i, row in enumerate(rows):
        question = str(row.get("question") or "").strip()
        parsed = _READERS[name](row)
        if not question or parsed is None:
            dropped["unreadable"] += 1
            continue
        choices = [str(c if c is not None else "").strip() for c in parsed[0]]
        if len(choices) < 4 or not all(choices) or len({norm(c) or c for c in choices}) != len(choices):
            dropped["options"] += 1
            continue
        if len(question) > MAX_QUESTION_CHARS:
            dropped["too_long"] += 1
            continue
        key = norm(question)
        if not key or key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        out.append({"src_id": str(row.get("id") or f"{i:06d}"), "question": question, "choices": choices,
                    "answer": parsed[1]})
    return out, dict(dropped)


def four_choices(choices: list[str], answer: int, rng) -> tuple[list[str], int]:
    """Four options and the correct one's position: the correct option and, when there are more than four, three
    others drawn with ``rng``; the original order is kept."""
    if len(choices) < 4:
        raise ValueError("fewer than four options")
    if len(choices) == 4:
        return list(choices), answer
    others = [i for i in range(len(choices)) if i != answer]
    keep = sorted([answer, *rng.sample(others, 3)])
    return [choices[i] for i in keep], keep.index(answer)


def mc_item(name: str, cand: dict[str, Any], seed: int) -> dict[str, Any]:
    choices, answer = four_choices(cand["choices"], cand["answer"], rng_for("devgeneral-options", name, cand["src_id"],
                                                                            seed))
    return {"id": f"devgen-{name}-{cand['src_id']}", "bench": BENCH_MC, "group": name,
            "messages": [{"role": "user", "content": general.mmlu_prompt(cand["question"], choices)}], "tools": None,
            "gold": {"answer": general.LETTERS[answer]}}


def math_item(row: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"devgen-{MATH_SOURCE}-{row['index']:05d}", "bench": BENCH_MATH, "group": MATH_SOURCE,
            "messages": gsm8k.prompt_messages(row["question"]), "tools": None, "gold": {"number": row["gold"]}}


def used_gsm8k_ids(rowmeta_files: Iterable[str | Path]) -> set[int]:
    """GSM8K train indices named by the ``item_id`` of any row of these training row-metadata files."""
    used: set[int] = set()
    for path in rowmeta_files:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if "gsm8k-train-" not in line:
                    continue
                m = _GSM8K_ID.match(str(json.loads(line).get("item_id") or ""))
                if m:
                    used.add(int(m.group(1)))
    return used


# --------------------------------------------------------------------------- overlap with the tests
class TestIndex:
    """What the tests hold: word n-gram hashes (``guard.callpairs.reply_ngram_index``: guard eval and fresh items,
    the tool eval, GSM8K test, every string of the general-check items) and the general-check texts in normalized
    form, for questions too short to have an n-gram."""

    def __init__(self, hashes: set[int], texts: Iterable[str], info: dict[str, Any], ngram: int = NGRAM):
        self.hashes = hashes
        self.ngram = ngram
        self.info = info
        self.haystack = " | " + " | ".join(t for t in (norm(x) for x in texts) if t) + " | "

    @classmethod
    def load(cls, dedup_n: int = DEDUP_N, seeds: Iterable[int] = DEDUP_SEEDS, ngram: int = NGRAM) -> TestIndex:
        hashes, info = callpairs.reply_ngram_index(dedup_n, list(seeds), general=True, ngram=ngram)
        texts: list[str] = []
        with open(T.GENERAL_ITEMS, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    texts += list(strings_in(json.loads(line)))
        info = {**info, "general_items_sha256": sha256_file(T.GENERAL_ITEMS), "general_texts": len(texts)}
        return cls(hashes, texts, info, ngram)

    def hit(self, question: str, body: str) -> str | None:
        """``ngram`` when the body (the question with its options, without the fixed instruction text every
        general-check prompt shares) or the question shares a word n-gram with a test, ``short`` when a question
        shorter than an n-gram stands word for word inside a general-check text, else ``None``."""
        if (T.ngram_hashes(body, self.ngram) | T.ngram_hashes(question, self.ngram)) & self.hashes:
            return "ngram"
        words = norm(question)
        if len(words.split()) < self.ngram and f" {words} " in self.haystack:
            return "short"
        return None


def item_body(item: dict[str, Any]) -> str:
    """What an item adds to its fixed instruction text: the question with its options, or the maths question."""
    text = item["messages"][0]["content"]
    if item["bench"] == BENCH_MC:
        return text.split("\n\n", 1)[1]
    return text[:-len(gsm8k.PROMPT_SUFFIX)].rstrip() if text.endswith(gsm8k.PROMPT_SUFFIX) else text


# --------------------------------------------------------------------------- build
def build_items(sources: dict[str, list[dict[str, Any]]], math_pool: list[dict[str, Any]], index: TestIndex, *,
                seed: int = SEED, mc_per_source: int = MC_PER_SOURCE, math_n: int = MATH_N,
                used_math: set[int] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The items (multiple choice by source in :data:`SOURCES` order, then maths) and the build's counts.

    ``sources`` maps a source name to its rows; ``math_pool`` holds GSM8K train rows already free of test
    overlap (``guard.gsm8k.train_pool``). Per source, the usable questions without a test match form the pool and
    ``mc_per_source`` are drawn from it with the seed. Raises ``ValueError`` when a pool is too small or a
    written item matches a test."""
    items: list[dict[str, Any]] = []
    questions: dict[str, str] = {}
    stats: dict[str, Any] = {}
    for name in sources:
        cands, dropped = candidates(name, sources[name])
        pool, hits = [], Counter()
        for c in cands:
            item = mc_item(name, c, seed)
            why = index.hit(c["question"], item_body(item))
            if why:
                hits[why] += 1
                continue
            pool.append((c, item))
        if len(pool) < mc_per_source:
            raise ValueError(f"{name}: {len(pool)} usable questions, {mc_per_source} wanted")
        drawn = rng_for("devgeneral", name, seed).sample(range(len(pool)), mc_per_source)
        for k in drawn:
            c, item = pool[k]
            items.append(item)
            questions[item["id"]] = c["question"]
        stats[name] = {"rows": len(sources[name]), "usable": len(cands), "dropped": dropped,
                       "test_matches_left_out": dict(hits), "pool": len(pool), "drawn": mc_per_source}
    used_math = used_math or set()
    pool_m, hits_m = [], Counter()
    for row in math_pool:
        if row["index"] in used_math:
            continue
        item = math_item(row)
        why = index.hit(row["question"], item_body(item))
        if why:
            hits_m[why] += 1
            continue
        pool_m.append((row, item))
    if len(pool_m) < math_n:
        raise ValueError(f"{MATH_SOURCE}: {len(pool_m)} unused questions, {math_n} wanted")
    for k in rng_for("devgeneral", MATH_SOURCE, seed).sample(range(len(pool_m)), math_n):
        row, item = pool_m[k]
        items.append(item)
        questions[item["id"]] = row["question"]
    stats[MATH_SOURCE] = {"test_free_rows": len(math_pool), "in_training_files": len(used_math),
                          "test_matches_left_out": dict(hits_m), "pool": len(pool_m), "drawn": math_n}
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    left = [it["id"] for it in items if index.hit(questions[it["id"]], item_body(it))]
    if left:
        raise ValueError(f"{len(left)} written items match a test: {left[:5]}")
    return items, stats


def build(out: str | Path, *, seed: int = SEED, mc_per_source: int = MC_PER_SOURCE, math_n: int = MATH_N,
          used_rowmeta: Iterable[str | Path] = (), cache: str | Path | None = None,
          dedup_n: int = DEDUP_N) -> dict[str, Any]:
    """Write the items (JSONL, fixed order) and a manifest beside them; return the manifest."""
    files = {name: source_file(name, cache) for name in SOURCES}
    sources = {name: read_rows(path) for name, path in files.items()}
    math_pool, excluded = gsm8k.train_pool()
    rowmeta = sorted(str(Path(p)) for p in used_rowmeta)
    used = used_gsm8k_ids(rowmeta)
    index = TestIndex.load(dedup_n)
    items, stats = build_items(sources, list(math_pool), index, seed=seed, mc_per_source=mc_per_source,
                               math_n=math_n, used_math=used)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "_label": MANIFEST_LABEL, "seed": seed, "items_sha256": sha256_file(out), "n_items": len(items),
        "counts": dict(Counter(it["bench"] for it in items)),
        "groups": dict(Counter(it["group"] for it in items)),
        "sources": {**{name: {**SOURCES[name], "url": source_url(name)} for name in SOURCES},
                    MATH_SOURCE: {**gsm8k.source("train"), "license": "MIT", "split": "train",
                                  "left_out_for_test_overlap": len(excluded)}},
        "prompt": {BENCH_MC: {"template": general.MMLU_TEMPLATE, "builder": "guard.general.mmlu_prompt",
                              "scorer": "guard.general.score_mmlu"},
                   BENCH_MATH: {"suffix": gsm8k.PROMPT_SUFFIX, "builder": "guard.gsm8k.prompt_messages",
                                "scorer": "guard.gsm8k.answer_number"}},
        "build": stats,
        "training_files_checked_for_gsm8k": [{"file": Path(p).name, "sha256": sha256_file(p)} for p in rowmeta],
        "overlap_check": {**index.info, "short_question_rule": f"fewer than {index.ngram} words: word-for-word run "
                                                               "inside a general-check text",
                          "matches_in_written_items": 0},
        "ids": {g: [it["id"] for it in items if it["group"] == g] for g in dict.fromkeys(it["group"] for it in items)},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- score
def is_empty(rec: dict[str, Any]) -> bool:
    """No text and no tool call: ``guard.general``'s empty reply."""
    return not (rec.get("content") or "").strip() and not rec.get("tool_calls")


def score_record(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    if item["bench"] == BENCH_MC:
        score = general.score_mmlu(item, rec)
    else:
        pred = gsm8k.answer_number(rec.get("content"))
        score = {"correct": (not rec.get("truncated")) and gsm8k.numbers_match(pred, float(item["gold"]["number"])),
                 "pred": pred, "extracted": pred is not None}
    return {**score, "correct": bool(score["correct"]), "empty": is_empty(rec)}


def score_records(items: dict[str, dict[str, Any]], records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add a ``score`` dict to every ``ok`` record; other records pass through unscored."""
    out = []
    for r in records:
        r = dict(r)
        if r.get("status") == "ok":
            item = items.get(r["id"])
            if item is None:
                raise KeyError(f"record {r['id']} is not in the items file")
            r["score"] = score_record(item, r)
        out.append(r)
    return out


def _rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(r["score"]["correct"] for r in rows)
    empty = sum(r["score"]["empty"] for r in rows)
    return {"n": n, "correct": correct, "empty": empty, "truncated": sum(bool(r.get("truncated")) for r in rows),
            "accuracy": correct / n if n else None, "empty_rate": empty / n if n else None}


def summarize(scored: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Per model and effort: records by status, and over the ``ok`` records the accuracy, the empty-reply rate
    and the cut-off count, overall and by source."""
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    status: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in scored:
        key = (r["model"], r["effort"])
        status[key][r["status"]] += 1
        if r["status"] == "ok":
            by[key].append(r)
    out: dict[str, Any] = {}
    for key in sorted(status):
        rows = by.get(key, [])
        groups = sorted({r["group"] for r in rows})
        out.setdefault(key[0], {})[key[1]] = {"status": dict(status[key]), **_rates(rows),
                                              "by_group": {g: _rates([r for r in rows if r["group"] == g])
                                                           for g in groups}}
    return out


def summary_markdown(summ: dict[str, Any]) -> str:
    lines = ["| model | effort | n | accuracy | empty (n) | cut off | not ok |", "|---|---|---|---|---|---|---|"]
    for model, efforts in summ.items():
        for eff, d in efforts.items():
            not_ok = sum(v for k, v in d["status"].items() if k != "ok")
            acc = "n/a" if d["accuracy"] is None else f"{d['accuracy']:.4f}"
            emp = "n/a" if d["empty_rate"] is None else f"{d['empty_rate']:.4f} ({d['empty']})"
            lines.append(f"| {model} | {eff} | {d['n']} | {acc} | {emp} | {d['truncated']} | {not_ok} |")
    return "\n".join(lines)


def load_items(path: str | Path) -> dict[str, dict[str, Any]]:
    return {it["id"]: it for it in general.load_items(path)}


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="general dev set: build from public training splits, score replies")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the items file and its manifest")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--mc-per-source", type=int, default=MC_PER_SOURCE)
    b.add_argument("--math-n", type=int, default=MATH_N)
    b.add_argument("--used-rowmeta", nargs="*", default=[], metavar="FILE",
                   help="row-metadata files of training data: their GSM8K train questions are left out")
    b.add_argument("--cache", default=None, help="folder of the pinned source files (default $GUARD_DEVGENERAL_DIR)")
    b.add_argument("--dedup-n", type=int, default=DEDUP_N, help="guard eval/fresh items per split and seed compared")
    s = sub.add_parser("score", help="score guard.general run records of these items")
    s.add_argument("--items", required=True)
    s.add_argument("--records", nargs="+", required=True)
    s.add_argument("--out", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "build":
        try:
            m = build(args.out, seed=args.seed, mc_per_source=args.mc_per_source, math_n=args.math_n,
                      used_rowmeta=args.used_rowmeta, cache=args.cache, dedup_n=args.dedup_n)
        except (ValueError, RuntimeError) as exc:
            sys.stderr.write(f"[guard.devgeneral] {exc}\n")
            return 2
        say(json.dumps({k: v for k, v in m.items() if k != "ids"}, indent=2))
        return 0
    scored = score_records(load_items(args.items), general._read_jsonl(args.records))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in scored:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    summ = summarize(scored)
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    say(summary_markdown(summ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
