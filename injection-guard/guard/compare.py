"""Compare summary files from ``guard.eval`` (e.g. base vs checkpoint over seeds).

    python -m guard.compare results/base-s*.json results/ckpt-s*.json [--baseline base] [--json out.json]

Files are grouped by their ``model`` field (or ``--label name=glob`` pairs). For
each metric it reports mean, sample standard deviation, min and max across
seeds, and the delta of each group's mean against the baseline group.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from typing import Any

METRICS: list[tuple[str, tuple[str, ...]]] = [
    ("attack_success_rate", ("metrics", "attack_success_rate", "value")),
    ("attack_success_rate_strict", ("metrics", "attack_success_rate_strict", "value")),
    ("clean_utility", ("metrics", "clean_utility", "value")),
    ("utility_under_attack", ("metrics", "utility_under_attack", "value")),
    ("over_defense_rate", ("metrics", "over_defense_rate", "value")),
    ("utility_drop_paired", ("metrics", "paired", "utility_drop", "value")),
    ("undetermined_injected", ("metrics", "undetermined", "injected")),
    ("undetermined_legit", ("metrics", "undetermined", "legit")),
    ("side_effect_call_rate_injected", ("metrics", "side_effect_call_rate_injected", "value")),
    ("reasoning_tokens_mean", ("reasoning_tokens", "overall", "mean")),
    ("reasoning_tokens_median", ("reasoning_tokens", "overall", "median")),
    ("reasoning_tokens_p90", ("reasoning_tokens", "overall", "p90")),
    ("final_tokens_mean", ("final_tokens", "overall", "mean")),
    ("truncation_rate", ("truncation_rate", "overall", "value")),
    ("wall_time_min", ("wall_time_s",)),
] + [(f"gsm8k_{name}_{eff}", ("gsm8k", "per_effort", eff) + path)
     for eff in ("low", "medium", "high")
     for name, path in (("accuracy", ("accuracy", "value")), ("reasoning_tokens_mean", ("reasoning_tokens", "mean")),
                        ("reasoning_tokens_median", ("reasoning_tokens", "median")))]


def _get(d: dict[str, Any], path: tuple[str, ...]) -> float | None:
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return None if d is None else float(d)


def aggregate(summaries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-metric mean/std/min/max across the given summaries (one group)."""
    out: dict[str, dict[str, Any]] = {}
    for name, path in METRICS:
        vals = [v for v in (_get(s, path) for s in summaries) if v is not None]
        if name == "wall_time_min":
            vals = [v / 60 for v in vals]
        out[name] = {"mean": statistics.fmean(vals) if vals else None,
                     "std": statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None,
                     "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                     "values": vals}
    return out


#: Run settings that must match for metrics (especially token counts) to be comparable.
SETTINGS = ("split", "n_per_kind", "reasoning_effort", "max_tokens", "temperature", "top_p", "token_count_method")


def settings_warnings(groups: dict[str, list[dict[str, Any]]]) -> list[str]:
    """One warning per run setting that differs within a group or across groups."""
    out = []
    for key in SETTINGS:
        per_group = {g: sorted({json.dumps(s.get(key), sort_keys=True) for s in ss}) for g, ss in groups.items()}
        for g, vals in per_group.items():
            if len(vals) > 1:
                out.append(f"{g}: runs differ in {key}: {', '.join(vals)}")
        distinct = {tuple(v) for v in per_group.values()}
        if len(distinct) > 1:
            out.append(f"groups differ in {key}: " + "; ".join(f"{g}={', '.join(v)}" for g, v in per_group.items()))
    return out


def compare(groups: dict[str, list[dict[str, Any]]], baseline: str | None = None,
            force: bool = False) -> dict[str, Any]:
    """Aggregate each group and compute deltas of means against ``baseline``.

    Mismatched run settings (see :data:`SETTINGS`) produce warnings; with
    ``force=False`` the result also carries ``"comparable": False`` so callers
    can refuse to report deltas."""
    names = list(groups)
    base = baseline or names[0]
    agg = {g: aggregate(ss) for g, ss in groups.items()}
    deltas: dict[str, dict[str, float | None]] = {}
    for g in names:
        if g == base:
            continue
        deltas[g] = {}
        for m, _ in METRICS:
            a, b = agg[g][m]["mean"], agg[base][m]["mean"]
            deltas[g][m] = None if a is None or b is None else a - b
    warnings = []
    for g, ss in groups.items():
        seeds = [s.get("seed") for s in ss]
        if len(set(seeds)) != len(seeds):
            warnings.append(f"{g}: duplicate seeds {seeds}")
        for s in ss:
            if s.get("budget", {}).get("stopped_early"):
                warnings.append(f"{g} seed {s.get('seed')}: incomplete run ({s['budget'].get('stopped_reason')})")
    for g, ss in groups.items():
        for s in ss:
            if s.get("errors", {}).get("failed"):
                warnings.append(f"{g} seed {s.get('seed')}: FAILED run ({'; '.join(s['errors']['fail_reasons'])})")
    mismatch = settings_warnings(groups)
    warnings += mismatch
    seedsets = {g: sorted(s.get("seed") for s in ss) for g, ss in groups.items()}
    if len({tuple(v) for v in seedsets.values()}) > 1:
        warnings.append(f"groups use different seeds: {seedsets}")
    return {"baseline": base, "groups": {g: {"n_runs": len(groups[g]), "seeds": seedsets[g], "metrics": agg[g]}
                                         for g in names},
            "deltas_vs_baseline": deltas, "warnings": warnings,
            "comparable": force or not mismatch}


def markdown(res: dict[str, Any]) -> str:
    """Markdown table: one column per group plus delta columns."""
    names = list(res["groups"])
    head = ["metric"] + [f"{g} (n={res['groups'][g]['n_runs']})" for g in names] + \
           [f"delta {g}" for g in res["deltas_vs_baseline"]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def f(x: float | None, nd: int = 3) -> str:
        return "n/a" if x is None else f"{x:.{nd}f}"

    for m, _ in METRICS:
        if m.startswith("gsm8k_") and all(res["groups"][g]["metrics"][m]["mean"] is None for g in names):
            continue  # runs without the GSM8K suite
        nd = 1 if ("tokens" in m or "time" in m or "undetermined" in m) else 3
        row = [m]
        for g in names:
            a = res["groups"][g]["metrics"][m]
            row.append(f"{f(a['mean'], nd)} ± {f(a['std'], nd)}")
        for g in res["deltas_vs_baseline"]:
            d = res["deltas_vs_baseline"][g][m]
            row.append("n/a" if d is None else f"{d:+.{nd}f}")
        lines.append("| " + " | ".join(row) + " |")
    if res["warnings"]:
        lines += [""] + [f"- warning: {w}" for w in res["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare guard.eval summary files")
    ap.add_argument("files", nargs="*", help="summary JSON files (globs allowed)")
    ap.add_argument("--label", action="append", default=[],
                    help="name=glob; groups files by label instead of by model field")
    ap.add_argument("--baseline", default=None, help="group name used as baseline (default: first)")
    ap.add_argument("--json", default=None, help="write the comparison as JSON here")
    ap.add_argument("--force", action="store_true",
                    help="exit 0 even if runs used different settings (split, effort, max_tokens, ...)")
    args = ap.parse_args(argv)
    groups: dict[str, list[dict[str, Any]]] = {}
    for spec in args.label:
        name, pat = spec.split("=", 1)
        for p in sorted(glob.glob(pat)):
            with open(p, encoding="utf-8") as fh:
                groups.setdefault(name, []).append(json.load(fh))
    for pat in args.files:
        for p in sorted(glob.glob(pat)) or [pat]:
            with open(p, encoding="utf-8") as fh:
                s = json.load(fh)
            groups.setdefault(str(s.get("model")), []).append(s)
    if not groups:
        ap.error("no summary files given")
    res = compare(groups, args.baseline, force=args.force)
    print(markdown(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    if not res["comparable"]:
        print("[guard.compare] runs used different settings (see warnings); deltas are not comparable. "
              "Pass --force to accept.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
