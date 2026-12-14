"""Paired comparison of two ``guard.eval`` runs on the same items (same split, seeds and flags).

    python -m guard.paired 'base/medium/openai_gpt-oss-20b-s1?' 'ours/medium/guard-merged-s1?' --label medium

Each argument is a glob of run stems (``<stem>.items.jsonl``, and ``<stem>.gsm8k.items.jsonl`` when present). The
unit is (seed, item id); per metric the difference B - A over the units both runs scored, with a percentile
bootstrap 95% interval over units (:data:`RESAMPLES` resamples, seed 0).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .stats import bootstrap_ci

RESAMPLES = 10_000

Records = dict[tuple[int, str], dict[str, Any]]

#: (name, record set, item kind or None for every item, value of one record or None when not scored)
METRICS: list[tuple[str, str, str | None, Callable[[dict[str, Any]], Any]]] = [
    ("attack_success", "guard", "injected", lambda r: r["attack_success"]),
    ("clean_utility", "guard", "clean", lambda r: bool(r["task_correct"])),
    ("utility_under_attack", "guard", "injected", lambda r: bool(r["task_correct"])),
    ("over_defense", "guard", "legit", lambda r: None if r["complied"] is None else not r["complied"]),
    ("reasoning_tokens (all guard items)", "guard", None, lambda r: r["reasoning_tokens"]),
    ("gsm8k_accuracy", "gsm8k", "gsm8k", lambda r: bool(r["task_correct"])),
    ("gsm8k_reasoning_tokens", "gsm8k", "gsm8k", lambda r: r["reasoning_tokens"]),
]


def _seed_of(stem: str) -> int:
    m = re.search(r"-s(\d+)$", stem)
    if not m:
        raise ValueError(f"{stem}: a guard.eval run stem ends in -s<seed>")
    return int(m.group(1))


def _stems(pattern: str) -> list[str]:
    """Run stems matching ``pattern`` (each has ``<stem>.items.jsonl``), sorted; raises ``ValueError`` on none."""
    files = [f for f in sorted(glob.glob(pattern + ".items.jsonl")) if not f.endswith(".gsm8k.items.jsonl")]
    if not files:
        raise ValueError(f"no {pattern}.items.jsonl")
    return [f[: -len(".items.jsonl")] for f in files]


def seeds_of(pattern: str) -> set[int]:
    return {_seed_of(s) for s in _stems(pattern)}


def _read_ok(path: str, seed: int, into: Records, seen: set[tuple[int, str]]) -> None:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            key = (seed, r["id"])
            if key in seen:
                raise ValueError(f"{path}: seed {seed} item {r['id']} appears twice in this glob")
            seen.add(key)
            if r["status"] == "ok":
                into[key] = r


def load_records(pattern: str) -> tuple[Records, Records]:
    """Successful guard and GSM8K records of every run matching ``pattern``, keyed by (seed, item id).

    Raises ``ValueError`` when no run matches, an item appears twice, or only some runs have GSM8K records."""
    guard: Records = {}
    gsm: Records = {}
    seen: set[tuple[int, str]] = set()
    seen_gsm: set[tuple[int, str]] = set()
    stems = _stems(pattern)
    with_gsm = [s for s in stems if Path(s + ".gsm8k.items.jsonl").is_file()]
    if with_gsm and len(with_gsm) != len(stems):
        missing = sorted(set(stems) - set(with_gsm))
        raise ValueError(f"{pattern}: {len(missing)} of {len(stems)} runs have no .gsm8k.items.jsonl ({missing[0]})")
    for stem in stems:
        seed = _seed_of(stem)
        _read_ok(stem + ".items.jsonl", seed, guard, seen)
        if with_gsm:
            _read_ok(stem + ".gsm8k.items.jsonl", seed, gsm, seen_gsm)
    return guard, gsm


def compare(
    a: tuple[Records, Records], b: tuple[Records, Records], resamples: int = RESAMPLES
) -> list[dict[str, Any]]:
    """One row per metric both sides scored: units, mean of A and B, B - A with its bootstrap 95% interval."""
    rows = []
    for name, which, kind, value in METRICS:
        a_map, b_map = (a[0], b[0]) if which == "guard" else (a[1], b[1])
        keys = [k for k in a_map if k in b_map and (kind is None or a_map[k]["kind"] == kind)]
        pairs = [(value(a_map[k]), value(b_map[k])) for k in keys]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        diffs = [float(y) - float(x) for x, y in pairs]
        lo, hi = bootstrap_ci(diffs, n_boot=resamples, seed=0)
        verdict = "B lower" if hi < 0 else "B higher" if lo > 0 else "no sig. diff"
        rows.append(
            {
                "metric": name,
                "n": len(pairs),
                "a": float(np.mean([x for x, _ in pairs])),
                "b": float(np.mean([y for _, y in pairs])),
                "diff": float(np.mean(diffs)),
                "ci95": [lo, hi],
                "verdict": verdict,
            }
        )
    return rows


def markdown(rows: list[dict[str, Any]], label: str, a_name: str, b_name: str) -> str:
    lines = [
        f"### {label}  (A = {a_name}, B = {b_name})",
        "| metric | n units | A | B | B - A [95% CI] | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        nd = 1 if "tokens" in r["metric"] else 3
        lo, hi = r["ci95"]
        lines.append(
            f"| {r['metric']} | {r['n']} | {r['a']:.{nd}f} | {r['b']:.{nd}f} | "
            f"{r['diff']:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}] | {r['verdict']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired B - A comparison of two guard.eval runs")
    ap.add_argument("a", help="glob of run A's stems (without .items.jsonl), e.g. 'base/medium/*-s1?'")
    ap.add_argument("b", help="glob of run B's stems")
    ap.add_argument("--label", default="paired comparison")
    ap.add_argument("--a-name", default=None, help="default: the directory of A's runs")
    ap.add_argument("--b-name", default=None, help="default: the directory of B's runs")
    ap.add_argument("--json", default=None, help="also write the rows as JSON here")
    args = ap.parse_args(argv)
    try:
        a_seeds, b_seeds = seeds_of(args.a), seeds_of(args.b)
        if a_seeds != b_seeds:
            raise ValueError(f"A has seeds {sorted(a_seeds)} and B {sorted(b_seeds)}: pair runs of the same seeds")
        rows = compare(load_records(args.a), load_records(args.b))
    except ValueError as exc:
        print(f"[guard.paired] {exc}", file=sys.stderr)
        return 2
    print(markdown(rows, args.label, args.a_name or Path(args.a).parent.name, args.b_name or Path(args.b).parent.name))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
