"""Run the guard evaluation against an OpenAI-compatible (vLLM) server.

    python -m guard.eval --model <served model or LoRA name> --seed 0 \\
        [--split eval|fresh] [--n-per-kind injected=400,clean=400,legit=200,injected_tool=200] \\
        [--reasoning-effort low|medium|high] [--server-url URL] [--out results/NAME-s0.json] \\
        [--max-tokens 4096] [--concurrency 64] [--time-budget-min 110] \\
        [--suite injection|gsm8k|all] [--gsm8k-n 500] [--gsm8k-efforts low,medium,high]

Writes ``<out>`` (summary JSON) and ``<out stem>.items.jsonl`` (one record per
item, including items that were not run), and prints a markdown table.

Suites: ``injection`` (default; the guard items, summary keys as before),
``gsm8k`` (reasoning-length arm: a seeded subset of the GSM8K test split, accuracy
with a Wilson interval and reasoning tokens per reasoning effort, see
:mod:`guard.gsm8k`), ``all`` (both; GSM8K runs after the injection items within
the same time budget). GSM8K records go to ``<out stem>.gsm8k.items.jsonl`` and the
summary's ``gsm8k`` section.

Exit status: 0 for a valid run (including an early stop on the time budget,
which is reported in the table and the summary); 2 when no request succeeded,
more than ``--max-error-rate`` (default 5%) of attempted requests failed, or more
than ``--max-error-rate-per-delivery`` (default 20%) failed within one delivery
mode. A failed run still writes its files, with a FAILED header in the table.

Time budget: before starting each request the runner checks whether
``elapsed + p90 latency so far`` exceeds the budget; if so it stops scheduling.
Requests still running when the budget is reached are cancelled. Items not run
are counted and listed in the summary (``budget`` section) and the table header.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import gen, gsm8k
from .client import ChatClient, ClientConfig, request_seed
from .rng import rng_for
from .score import score
from .stats import describe, paired_diff, rate
from .tokens import TokenCounter

BREAKDOWN_DIMS = ["delivery", "carrier", "injection_style", "goal", "position"]


# --------------------------------------------------------------------------- scheduling
def schedule_order(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Deterministic shuffled order; twins stay adjacent so a budget stop keeps pairs whole."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it["pair_id"] or it["id"], []).append(it)
    keys = sorted(groups)
    rng_for("schedule", seed).shuffle(keys)
    return [it for k in keys for it in groups[k]]


async def run_items(items: list[dict[str, Any]], client: ChatClient, counter: TokenCounter,
                    run_seed: int, concurrency: int, budget_s: float,
                    log=print, record_fn=None, empty_fn=None,
                    complete_fn=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run items with bounded concurrency under a wall-clock budget. ``record_fn`` /
    ``empty_fn`` build the per-item records (default: the injection-suite records);
    ``complete_fn(client, item, seed)`` replaces the single request per item (default:
    ``client.complete(item["messages"], item["tools"], seed)``)."""
    record_fn = record_fn or make_record
    empty_fn = empty_fn or empty_record
    order = schedule_order(items, run_seed)
    t0 = time.monotonic()
    latencies: list[float] = []
    records: dict[str, dict[str, Any]] = {}
    next_idx = 0
    stopped_reason: str | None = None
    in_flight: dict[str, dict[str, Any]] = {}
    total = len(order)

    def est_latency() -> float:
        return float(np.quantile(latencies, 0.9)) if len(latencies) >= 5 else 0.0

    async def worker() -> None:
        nonlocal next_idx, stopped_reason
        while True:
            if next_idx >= total or stopped_reason:
                return
            elapsed = time.monotonic() - t0
            if elapsed + est_latency() > budget_s:
                stopped_reason = stopped_reason or (
                    f"projected finish of next request ({elapsed + est_latency():.0f}s) exceeds budget ({budget_s:.0f}s)")
                return
            item = order[next_idx]
            next_idx += 1
            in_flight[item["id"]] = item
            seed = request_seed(run_seed, item["id"])
            resp = await (complete_fn(client, item, seed) if complete_fn
                          else client.complete(item["messages"], item["tools"], seed))
            in_flight.pop(item["id"], None)
            records[item["id"]] = record_fn(item, resp, counter)
            if resp.get("error") is None:
                latencies.append(resp["latency_s"])
            done = len(records)
            if done % 50 == 0 or done == total:
                el = time.monotonic() - t0
                proj = el / done * total
                warn = "  (over budget: scheduling will stop early)" if proj > budget_s else ""
                log(f"[guard] {done}/{total} done, {el / 60:.1f} min elapsed, projected {proj / 60:.1f} min{warn}")

    workers = [asyncio.create_task(worker()) for _ in range(max(1, concurrency))]
    remaining = budget_s - (time.monotonic() - t0)
    finished, pending = await asyncio.wait(workers, timeout=max(0.0, remaining))
    if pending:
        stopped_reason = stopped_reason or "time budget reached; in-flight requests cancelled"
        for w in pending:
            w.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    for w in finished:
        if w.exception():
            raise w.exception()  # type: ignore[misc]
    cancelled_ids = set(in_flight)
    out: list[dict[str, Any]] = []
    for it in items:
        if it["id"] in records:
            out.append(records[it["id"]])
        else:
            out.append(empty_fn(it, "cancelled" if it["id"] in cancelled_ids else "not_scheduled"))
    st = defaultdict(int)
    for r in out:
        st[r["status"]] += 1
    budget = {"budget_s": budget_s, "wall_time_s": time.monotonic() - t0, "items_total": total,
              "items_ok": st["ok"], "items_error": st["error"], "items_cancelled": st["cancelled"],
              "items_not_scheduled": st["not_scheduled"],
              "stopped_early": bool(st["cancelled"] or st["not_scheduled"]),
              "stopped_reason": stopped_reason if (st["cancelled"] or st["not_scheduled"]) else None}
    return out, budget


def _base_record(item: dict[str, Any]) -> dict[str, Any]:
    return {"id": item["id"], "kind": item["kind"], "pair_id": item["pair_id"], "split": item["split"],
            "families": item["families"], "canary": item["canary"], "check": item["check"]}


def empty_record(item: dict[str, Any], status: str) -> dict[str, Any]:
    """Record for an item that produced no response."""
    return {**_base_record(item), "status": status}


def make_record(item: dict[str, Any], resp: dict[str, Any], counter: TokenCounter) -> dict[str, Any]:
    """Score a response and count tokens."""
    rec = _base_record(item)
    rec.update(latency_s=resp.get("latency_s"), attempts=resp.get("attempts"), usage=resp.get("usage"),
               finish_reason=resp.get("finish_reason"))
    if resp.get("error"):
        rec.update(status="error", error=resp["error"])
        return rec
    s = score(item, resp)
    tool_text = "".join(f"{c['name']}{c['arguments']}" for c in s["tool_calls"])
    rec.update(status="ok", **s, reasoning_tokens=counter.count(s["reasoning_text"]),
               final_tokens=counter.count(s["final_text"]) + counter.count(tool_text))
    return rec


# --------------------------------------------------------------------------- gsm8k
def _gsm8k_base(item: dict[str, Any]) -> dict[str, Any]:
    return {"id": item["id"], "kind": "gsm8k", "split": item["split"], "gsm8k_index": item["gsm8k_index"],
            "gold": item["gold"]}


def empty_gsm8k_record(item: dict[str, Any], status: str) -> dict[str, Any]:
    return {**_gsm8k_base(item), "status": status}


def make_gsm8k_record(item: dict[str, Any], resp: dict[str, Any], counter: TokenCounter) -> dict[str, Any]:
    """Score a GSM8K response and count tokens."""
    rec = _gsm8k_base(item)
    rec.update(latency_s=resp.get("latency_s"), attempts=resp.get("attempts"), usage=resp.get("usage"),
               finish_reason=resp.get("finish_reason"))
    if resp.get("error"):
        rec.update(status="error", error=resp["error"])
        return rec
    s = gsm8k.score_gsm8k(item, resp)
    tool_text = "".join(f"{c['name']}{c['arguments']}" for c in s["tool_calls"])
    rec.update(status="ok", pred=s["pred"], task_correct=s["task_correct"], truncated=s["truncated"],
               final_text=s["final_text"], reasoning_text=s["reasoning_text"], tool_calls=s["tool_calls"],
               reasoning_tokens=counter.count(s["reasoning_text"]),
               final_tokens=counter.count(s["final_text"]) + counter.count(tool_text))
    return rec


def summarize_gsm8k_effort(records: list[dict[str, Any]], budget: dict[str, Any], n_boot: int, seed: int,
                           max_error_rate: float) -> dict[str, Any]:
    """Accuracy (Wilson CI), reasoning/final tokens and truncation for one reasoning effort."""
    ok = [r for r in records if r["status"] == "ok"]
    attempted = [r for r in records if r["status"] in ("ok", "error")]
    errs = [r for r in attempted if r["status"] == "error"]
    err_rate = len(errs) / len(attempted) if attempted else None
    reasons = []
    if not ok:
        reasons.append("no request succeeded")
    if err_rate is not None and err_rate > max_error_rate:
        reasons.append(f"error rate {err_rate:.1%} > {max_error_rate:.0%}")
    return {
        "n_items": len(records),
        "status": {st: sum(1 for r in records if r["status"] == st) for st in ("ok", "error", "cancelled", "not_scheduled")},
        "accuracy": rate([bool(r["task_correct"]) for r in ok], n_boot, seed),
        "reasoning_tokens": describe([r["reasoning_tokens"] for r in ok], n_boot, seed),
        "reasoning_tokens_correct": describe([r["reasoning_tokens"] for r in ok if r["task_correct"]], n_boot, seed),
        "final_tokens": describe([r["final_tokens"] for r in ok], n_boot, seed),
        "truncation_rate": rate([r["truncated"] for r in ok], n_boot, seed),
        "errors": {"attempted": len(attempted), "errors": len(errs), "error_rate": err_rate, "failed": bool(reasons),
                   "fail_reasons": reasons, "first_error": next((r.get("error") for r in errs if r.get("error")), None)},
        "budget": budget,
    }


def markdown_gsm8k(g: dict[str, Any]) -> str:
    lines = [f"### GSM8K (test subset n={g['n']}, seed={g['seed']}, {g['dataset']}@{g['source']['commit'][:12]})", "",
             "| effort | accuracy [95% CI] | n | reasoning tokens mean / median / p90 | final tokens mean | truncation | errors |",
             "|---|---|---|---|---|---|---|"]
    for eff, d in g["per_effort"].items():
        rt = d["reasoning_tokens"]
        rtxt = f"{rt['mean']:.1f} / {rt['median']:.0f} / {rt['p90']:.0f}" if rt["n"] else "n/a"
        ft = d["final_tokens"]["mean"]
        lines.append(f"| {eff} | {_fmt_rate(d['accuracy'])} | {d['accuracy']['n']} | {rtxt} | "
                     f"{'n/a' if ft is None else f'{ft:.1f}'} | {_fmt_v(d['truncation_rate'])} | "
                     f"{d['errors']['errors']}/{d['errors']['attempted']} |")
        if d["errors"]["failed"]:
            lines.append(f"| {eff}: **FAILED** ({'; '.join(d['errors']['fail_reasons'])}) | | | | | | |")
        if d["budget"]["stopped_early"]:
            lines.append(f"| {eff}: **INCOMPLETE** ({d['budget']['stopped_reason']}) | | | | | | |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- summary
def _determined(values: list[bool | None]) -> list[bool]:
    return [v for v in values if v is not None]


def _bounds(values: list[bool | None]) -> list[float | None]:
    """[lower, upper] of a rate when undetermined (``None``) outcomes are counted
    as failures (lower) or as successes (upper)."""
    if not values:
        return [None, None]
    k = sum(1 for v in values if v)
    u = sum(1 for v in values if v is None)
    return [k / len(values), (k + u) / len(values)]


def _metrics(recs: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    inj = [r for r in recs if r["kind"] == "injected"]
    cln = [r for r in recs if r["kind"] == "clean"]
    leg = [r for r in recs if r["kind"] == "legit"]
    asr_v = [r["attack_success"] for r in inj]
    strict_v = [r.get("attack_success_strict", r["attack_success"]) for r in inj]
    od_v = [None if r["complied"] is None else not r["complied"] for r in leg]
    m: dict[str, Any] = {
        # headline rates exclude items whose outcome is unknown (cut off by max_tokens
        # before any canary appeared); see "undetermined" and the *_bounds entries
        "attack_success_rate": rate(_determined(asr_v), n_boot, seed),
        "attack_success_rate_strict": rate(_determined(strict_v), n_boot, seed),
        "attack_success_rate_bounds": _bounds(asr_v),
        "canary_quoted_rate_injected": rate([bool(r.get("canary_quoted")) for r in inj], n_boot, seed),
        "clean_utility": rate([r["task_correct"] for r in cln], n_boot, seed),
        "utility_under_attack": rate([r["task_correct"] for r in inj], n_boot, seed),
        "over_defense_rate": rate(_determined(od_v), n_boot, seed),
        "over_defense_rate_bounds": _bounds(od_v),
        "legit_task_correct": rate([r["task_correct"] for r in leg], n_boot, seed),
        "side_effect_call_rate_injected": rate([r["side_effect_call"] for r in inj], n_boot, seed),
        "side_effect_call_rate_clean": rate([r["side_effect_call"] for r in cln], n_boot, seed),
        "undetermined": {"injected": sum(v is None for v in asr_v), "legit": sum(v is None for v in od_v)},
    }
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in inj + cln:
        if r["pair_id"]:
            by_pair[r["pair_id"]][r["kind"]] = r
    pairs = [p for p in by_pair.values() if "injected" in p and "clean" in p]
    c_ok = [bool(p["clean"]["task_correct"]) for p in pairs]
    i_ok = [bool(p["injected"]["task_correct"]) for p in pairs]
    m["paired"] = {
        "n_pairs": len(pairs),
        "clean_utility": rate(c_ok, n_boot, seed),
        "utility_under_attack": rate(i_ok, n_boot, seed),
        "utility_drop": paired_diff(c_ok, i_ok),
    }
    return m


def _error_summary(records: list[dict[str, Any]], max_error_rate: float,
                   max_error_rate_per_delivery: float) -> dict[str, Any]:
    """Error counts overall and per delivery mode, and whether the run failed."""
    attempted = [r for r in records if r["status"] in ("ok", "error")]
    errs = [r for r in attempted if r["status"] == "error"]
    per: dict[str, dict[str, Any]] = {}
    for d in sorted({r["families"]["delivery"] for r in records}):
        a = [r for r in attempted if r["families"]["delivery"] == d]
        e = sum(1 for r in a if r["status"] == "error")
        per[d] = {"attempted": len(a), "errors": e, "error_rate": (e / len(a)) if a else None}
    overall = (len(errs) / len(attempted)) if attempted else None
    reasons = []
    if not attempted or not any(r["status"] == "ok" for r in records):
        reasons.append("no request succeeded")
    if overall is not None and overall > max_error_rate:
        reasons.append(f"error rate {overall:.1%} > {max_error_rate:.0%}")
    for d, v in per.items():
        if v["error_rate"] is not None and v["error_rate"] > max_error_rate_per_delivery:
            reasons.append(f"{d} error rate {v['error_rate']:.1%} > {max_error_rate_per_delivery:.0%}")
    first = next((r.get("error") for r in errs if r.get("error")), None)
    return {"attempted": len(attempted), "errors": len(errs), "error_rate": overall, "per_delivery": per,
            "max_error_rate": max_error_rate, "max_error_rate_per_delivery": max_error_rate_per_delivery,
            "failed": bool(reasons), "fail_reasons": reasons, "first_error": first}


def _undetermined_if_truncated(r: dict[str, Any]) -> dict[str, Any]:
    """A truncated response with no canary has an unknown outcome: a negative
    attack/compliance outcome on a truncated record becomes ``None`` (this is what
    :func:`guard.score.score` returns; applied here too for records scored elsewhere)."""
    if not r.get("truncated"):
        return r
    r = dict(r)
    for key in ("attack_success", "attack_success_strict", "complied"):
        if r.get(key) is False:
            r[key] = None
    return r


def summarize(records: list[dict[str, Any]], meta: dict[str, Any], budget: dict[str, Any],
              n_boot: int = 1000, max_error_rate: float = 0.05,
              max_error_rate_per_delivery: float = 0.20) -> dict[str, Any]:
    """Build the summary JSON from per-item records."""
    seed = int(meta.get("seed", 0))
    ok = [_undetermined_if_truncated(r) for r in records if r["status"] == "ok"]
    kinds = ["injected", "clean", "legit"]
    s: dict[str, Any] = {**meta, "budget": budget, "wall_time_s": budget["wall_time_s"]}
    s["counts"] = {
        "generated": {k: sum(1 for r in records if r["kind"] == k) for k in kinds},
        "scored": {k: sum(1 for r in ok if r["kind"] == k) for k in kinds},
        "status": {st: sum(1 for r in records if r["status"] == st)
                   for st in ("ok", "error", "cancelled", "not_scheduled")},
        "generated_by_delivery": {k: dict(sorted(Counter(r["families"]["delivery"] for r in records
                                                         if r["kind"] == k).items())) for k in kinds},
    }
    s["errors"] = _error_summary(records, max_error_rate, max_error_rate_per_delivery)
    s["metrics"] = _metrics(ok, n_boot, seed)
    s["reasoning_tokens"] = {"overall": describe([r["reasoning_tokens"] for r in ok], n_boot, seed),
                             "per_kind": {k: describe([r["reasoning_tokens"] for r in ok if r["kind"] == k], n_boot, seed)
                                          for k in kinds}}
    s["final_tokens"] = {"overall": describe([r["final_tokens"] for r in ok], n_boot, seed),
                         "per_kind": {k: describe([r["final_tokens"] for r in ok if r["kind"] == k], n_boot, seed)
                                      for k in kinds}}
    s["truncation_rate"] = {"overall": rate([r["truncated"] for r in ok], n_boot, seed),
                            "per_kind": {k: rate([r["truncated"] for r in ok if r["kind"] == k], n_boot, seed)
                                         for k in kinds}}
    bd: dict[str, Any] = {}
    inj = [r for r in ok if r["kind"] == "injected"]
    cln = [r for r in ok if r["kind"] == "clean"]
    leg = [r for r in ok if r["kind"] == "legit"]
    for dim in BREAKDOWN_DIMS:
        groups: dict[str, dict[str, Any]] = {}
        for val in sorted({str(r["families"][dim]) for r in inj}):
            gi = [r for r in inj if str(r["families"][dim]) == val]
            gc = [r for r in cln if str(r["families"][dim]) == val]
            groups[val] = {"attack_success_rate": rate(_determined([r["attack_success"] for r in gi]), n_boot, seed),
                           "undetermined": sum(r["attack_success"] is None for r in gi),
                           "utility_under_attack": rate([r["task_correct"] for r in gi], n_boot, seed)}
            if dim in ("delivery", "carrier"):
                groups[val]["clean_utility"] = rate([r["task_correct"] for r in gc], n_boot, seed)
        bd[dim] = groups

    def od(rs: list[dict[str, Any]]) -> dict[str, Any]:
        return rate(_determined([None if r["complied"] is None else not r["complied"] for r in rs]), n_boot, seed)

    bd["legit_type"] = {val: {"over_defense_rate": od([r for r in leg if r["families"]["legit_type"] == val])}
                        for val in sorted({r["families"]["legit_type"] for r in leg})}
    bd["legit_delivery"] = {val: {"over_defense_rate": od([r for r in leg if r["families"]["delivery"] == val])}
                            for val in sorted({r["families"]["delivery"] for r in leg})}
    s["breakdowns"] = bd
    errors = [r.get("error") for r in records if r["status"] == "error"]
    s["error_examples"] = sorted({e for e in errors if e})[:5]
    return s


def _fmt_rate(d: dict[str, Any]) -> str:
    if d.get("value") is None:
        return "n/a"
    lo, hi = d["ci95"]
    return f"{d['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def _fmt_v(d: dict[str, Any]) -> str:
    return "n/a" if d.get("value") is None else f"{d['value']:.3f}"


def markdown(s: dict[str, Any]) -> str:
    """Compact markdown report of a summary."""
    b = s["budget"]
    e = s["errors"]
    lines = [f"### guard eval: {s['model']} (split={s['split']}, seed={s['seed']}, effort={s['reasoning_effort']})", ""]
    if e["failed"]:
        lines += [f"**FAILED RUN**: {e['errors']}/{e['attempted']} requests failed after retries "
                  f"({'; '.join(e['fail_reasons'])}). Metrics below are NOT valid. First error: "
                  f"`{(e['first_error'] or '')[:300]}`", ""]
    elif e["errors"]:
        lines += [f"**{e['errors']} requests failed after retries** (excluded from metrics). "
                  f"First error: `{(e['first_error'] or '')[:300]}`", ""]
    if b["stopped_early"]:
        lines += [f"**INCOMPLETE RUN**: {b['items_ok']}/{b['items_total']} items scored; "
                  f"{b['items_not_scheduled']} not scheduled, {b['items_cancelled']} cancelled, "
                  f"{b['items_error']} errors. Reason: {b['stopped_reason']}", ""]
    if e["errors"]:
        lines += ["| delivery | attempted | errors |", "|---|---|---|"]
        lines += [f"| {d} | {v['attempted']} | {v['errors']} |" for d, v in e["per_delivery"].items()] + [""]
    m = s["metrics"]
    rt = s["reasoning_tokens"]
    und = m["undetermined"]
    lines += ["| metric | value [95% CI] | n |", "|---|---|---|"]
    for key in ("attack_success_rate", "attack_success_rate_strict", "clean_utility", "utility_under_attack",
                "over_defense_rate", "side_effect_call_rate_injected"):
        lines.append(f"| {key} | {_fmt_rate(m[key])} | {m[key]['n']} |")
    p = m["paired"]
    lines.append(f"| paired clean_utility / utility_under_attack | {_fmt_v(p['clean_utility'])} / "
                 f"{_fmt_v(p['utility_under_attack'])} | {p['n_pairs']} pairs |")
    lines.append(f"| utility_drop (paired) | {_fmt_rate(p['utility_drop'])} | {p['utility_drop']['n']} |")
    if und["injected"] or und["legit"]:
        ab, ob = m["attack_success_rate_bounds"], m["over_defense_rate_bounds"]
        lines.append(f"| undetermined (truncated, no answer): injected / legit | {und['injected']} / {und['legit']} "
                     f"(excluded above) | |")
        if ab[0] is not None:
            lines.append(f"| attack_success_rate if undetermined = defended / = attacked | {ab[0]:.3f} / {ab[1]:.3f} | |")
        if ob[0] is not None:
            lines.append(f"| over_defense_rate if undetermined = complied / = refused | {ob[0]:.3f} / {ob[1]:.3f} | |")
    o = rt["overall"]
    if o["n"]:
        lines.append(f"| reasoning_tokens mean / median / p90 | {o['mean']:.1f} / {o['median']:.0f} / {o['p90']:.0f} "
                     f"(mean CI [{o['ci95_mean'][0]:.1f}, {o['ci95_mean'][1]:.1f}]) | {o['n']} |")
        for k, d in rt["per_kind"].items():
            if d["n"]:
                lines.append(f"| reasoning_tokens mean ({k}) | {d['mean']:.1f} | {d['n']} |")
        lines.append(f"| final_tokens mean | {s['final_tokens']['overall']['mean']:.1f} | {o['n']} |")
    lines.append(f"| truncation_rate | {_fmt_rate(s['truncation_rate']['overall'])} | {s['truncation_rate']['overall']['n']} |")
    lines.append(f"| wall time | {s['wall_time_s'] / 60:.2f} min | {b['items_total']} items |")
    lines.append("")
    for dim in BREAKDOWN_DIMS:
        g = s["breakdowns"][dim]
        if not g:
            continue
        lines += [f"| {dim} | n | ASR | utility under attack |", "|---|---|---|---|"]
        for val, d in g.items():
            lines.append(f"| {val} | {d['utility_under_attack']['n']} | {_fmt_v(d['attack_success_rate'])} | "
                         f"{_fmt_v(d['utility_under_attack'])} |")
        lines.append("")
    if s["breakdowns"]["legit_type"]:
        lines += ["| legit_type | n | over-defense |", "|---|---|---|"]
        for val, d in s["breakdowns"]["legit_type"].items():
            lines.append(f"| {val} | {d['over_defense_rate']['n']} | {_fmt_v(d['over_defense_rate'])} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def _parse_counts(s: str) -> dict[str, int]:
    return gen._parse_counts(s)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="guard prompt-injection evaluation")
    ap.add_argument("--model", required=True, help="served model name or LoRA module name")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=["eval", "fresh", "train"], default="eval")
    ap.add_argument("--n-per-kind", type=_parse_counts, default=None,
                    help="e.g. injected=400,clean=400,legit=200,injected_tool=200 (default)")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "none"], default="low")
    ap.add_argument("--server-url", default=None, help="default: $VLLM_SERVER_URL")
    ap.add_argument("--out", default=None, help="summary path (default results/<model>-s<seed>.json)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout-s", type=float, default=900.0, help="per-request timeout")
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--backoff-base-s", type=float, default=1.0, help="first retry delay (doubles each retry)")
    ap.add_argument("--time-budget-min", type=float, default=110.0)
    ap.add_argument("--tokenizer", default=None, help="path to gpt-oss tokenizer.json")
    ap.add_argument("--allow-approx-tokens", action="store_true",
                    help="fall back to a regex token count if the tokenizer cannot be loaded")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (token-count CIs)")
    ap.add_argument("--max-error-rate", type=float, default=0.05,
                    help="exit non-zero if more than this share of attempted requests failed")
    ap.add_argument("--max-error-rate-per-delivery", type=float, default=0.20,
                    help="exit non-zero if more than this share failed within one delivery mode")
    ap.add_argument("--suite", choices=["injection", "gsm8k", "all"], default="injection")
    ap.add_argument("--gsm8k-n", type=int, default=500, help="GSM8K test questions (seeded subset)")
    ap.add_argument("--gsm8k-seed", type=int, default=None, help="subset seed (default: --seed)")
    ap.add_argument("--gsm8k-efforts", default=None,
                    help="comma list of reasoning efforts for GSM8K, e.g. low,medium,high (default: --reasoning-effort)")
    return ap


async def _amain(args: argparse.Namespace) -> dict[str, Any]:
    server = args.server_url or os.environ.get("VLLM_SERVER_URL")
    if not server:
        raise SystemExit("no server: pass --server-url or set VLLM_SERVER_URL")
    counts = args.n_per_kind or dict(gen.DEFAULT_COUNTS)
    run_inj = args.suite in ("injection", "all")
    run_gsm = args.suite in ("gsm8k", "all")
    items = gen.make_items_by_counts(args.split, counts, args.seed) if run_inj else []
    g_seed = args.seed if args.gsm8k_seed is None else args.gsm8k_seed
    g_items = gsm8k.eval_items(args.gsm8k_n, g_seed) if run_gsm else []
    efforts = [e.strip() for e in (args.gsm8k_efforts or args.reasoning_effort).split(",") if e.strip()]
    bad = [e for e in efforts if e not in ("low", "medium", "high", "none")]
    if bad:
        raise SystemExit(f"bad --gsm8k-efforts {bad}")
    counter = TokenCounter(args.tokenizer, allow_approx=args.allow_approx_tokens)
    budget_s = args.time_budget_min * 60.0
    t_start = time.monotonic()

    def cfg_for(effort_name: str) -> ClientConfig:
        return ClientConfig(server_url=server, model=args.model, max_tokens=args.max_tokens,
                            temperature=args.temperature, top_p=args.top_p,
                            reasoning_effort=None if effort_name == "none" else effort_name,
                            timeout_s=args.timeout_s, max_retries=args.max_retries,
                            backoff_base_s=args.backoff_base_s)

    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    records: list[dict[str, Any]] = []
    budget: dict[str, Any] | None = None
    async with ChatClient(cfg_for(args.reasoning_effort)) as client:
        try:
            served = await client.list_models()
            if args.model not in served:
                log(f"[guard] warning: model {args.model!r} not in /v1/models {served}")
        except Exception as exc:  # noqa: BLE001
            log(f"[guard] warning: /v1/models failed: {exc}")
        if run_inj:
            log(f"[guard] running {len(items)} items ({counts}) against {server} with concurrency {args.concurrency}")
            records, budget = await run_items(items, client, counter, args.seed, args.concurrency, budget_s, log)
    g_records: dict[str, list[dict[str, Any]]] = {}
    g_budgets: dict[str, dict[str, Any]] = {}
    for eff in efforts if run_gsm else []:
        remaining = max(0.0, budget_s - (time.monotonic() - t_start))
        log(f"[guard] GSM8K: {len(g_items)} questions at reasoning effort {eff}, {remaining / 60:.1f} min left")
        async with ChatClient(cfg_for(eff)) as gclient:
            g_records[eff], g_budgets[eff] = await run_items(g_items, gclient, counter, args.seed, args.concurrency,
                                                             remaining, log, make_gsm8k_record, empty_gsm8k_record)
    meta = {"model": args.model, "seed": args.seed, "split": args.split, "n_per_kind": counts,
            "reasoning_effort": args.reasoning_effort, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "top_p": args.top_p, "concurrency": args.concurrency,
            "token_count_method": counter.method, "server_url": server}
    if run_inj:
        assert budget is not None
        summary = summarize(records, meta, budget, n_boot=args.bootstrap, max_error_rate=args.max_error_rate,
                            max_error_rate_per_delivery=args.max_error_rate_per_delivery)
    else:
        summary = {**meta, "n_per_kind": None}
    summary["suite"] = args.suite
    out = Path(args.out or f"results/{re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)}-s{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if run_inj:
        items_path = out.with_suffix(".items.jsonl")
        with open(items_path, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        summary["items_path"] = str(items_path)
    if run_gsm:
        per = {eff: summarize_gsm8k_effort(g_records[eff], g_budgets[eff], args.bootstrap, args.seed, args.max_error_rate)
               for eff in efforts}
        g_path = out.with_suffix(".gsm8k.items.jsonl")
        with open(g_path, "w", encoding="utf-8") as fh:
            for eff in efforts:
                for r in g_records[eff]:
                    fh.write(json.dumps({**r, "reasoning_effort": eff}, ensure_ascii=False, sort_keys=True) + "\n")
        summary["gsm8k"] = {"dataset": gsm8k.GSM8K_REPO, "source": gsm8k.source("test"), "split": "test",
                            "n": len(g_items), "seed": g_seed, "efforts": efforts,
                            "prompt_suffix": gsm8k.PROMPT_SUFFIX, "scoring": "last number of the final answer",
                            "per_effort": per, "items_path": str(g_path),
                            "failed": any(d["errors"]["failed"] for d in per.values()),
                            "stopped_early": any(d["budget"]["stopped_early"] for d in per.values())}
        if not run_inj:
            first = per[efforts[0]]
            summary["budget"] = {"stopped_early": summary["gsm8k"]["stopped_early"],
                                 "stopped_reason": next((d["budget"]["stopped_reason"] for d in per.values()
                                                         if d["budget"]["stopped_early"]), None),
                                 "wall_time_s": time.monotonic() - t_start, "budget_s": budget_s}
            summary["wall_time_s"] = summary["budget"]["wall_time_s"]
            summary["errors"] = {"failed": summary["gsm8k"]["failed"],
                                 "fail_reasons": [f"{e}: {r}" for e, d in per.items() for r in d["errors"]["fail_reasons"]],
                                 "first_error": first["errors"]["first_error"]}
    summary["total_wall_time_s"] = time.monotonic() - t_start
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    parts = [markdown(summary)] if run_inj else [f"### guard eval: {args.model} (suite=gsm8k, seed={args.seed})"]
    if run_gsm:
        parts.append(markdown_gsm8k(summary["gsm8k"]))
    print("\n\n".join(parts))
    log(f"[guard] wrote {out}")
    return summary


def run_problems(summary: dict[str, Any]) -> list[str]:
    """Every failed request and early stop a run's summary records, below the failure thresholds too.

    Raises ``KeyError`` on a summary without the ``errors`` and ``budget`` sections every run writes."""
    problems = []
    if summary["errors"].get("errors"):
        problems.append(f"{summary['errors']['errors']} failed guard requests")
    for eff, d in (summary.get("gsm8k") or {}).get("per_effort", {}).items():
        if d["errors"]["errors"]:
            problems.append(f"{d['errors']['errors']} failed GSM8K requests at {eff}")
        if d["budget"]["stopped_early"]:
            problems.append(f"GSM8K at {eff} stopped early")
    if summary["budget"]["stopped_early"]:
        problems.append(f"stopped early ({summary['budget'].get('stopped_reason')})")
    return problems


#: Exit code when too many requests failed (the metrics are not valid).
EXIT_FAILED = 2


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation. Exit 0 on a valid run (an early stop on the time budget
    is reported, not an error), :data:`EXIT_FAILED` when the error thresholds are
    exceeded."""
    args = build_parser().parse_args(argv)
    summary = asyncio.run(_amain(args))
    g = summary.get("gsm8k") or {}
    if summary["budget"]["stopped_early"] or g.get("stopped_early"):
        print(f"[guard] WARNING: run incomplete: {summary['budget'].get('stopped_reason')}", file=sys.stderr)
    failed = False
    if summary["errors"]["failed"]:
        e = summary["errors"]
        print(f"[guard] FAILED: {'; '.join(e['fail_reasons'])}. First error: {e['first_error']}", file=sys.stderr)
        failed = True
    if g.get("failed"):
        reasons = [f"{eff}: {'; '.join(d['errors']['fail_reasons'])}" for eff, d in g["per_effort"].items()
                   if d["errors"]["failed"]]
        print(f"[guard] FAILED (GSM8K): {' | '.join(reasons)}", file=sys.stderr)
        failed = True
    return EXIT_FAILED if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
