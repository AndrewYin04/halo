"""Rejection sampling: K responses per training prompt, each scored and token-counted.

    python -m guard.sample --split train --n-items 2000 --samples 8 --seed 0 \\
        --server-url http://localhost:8000 --model openai/gpt-oss-20b --reasoning-effort low \\
        --out data/samples-low.jsonl [--concurrency 64] [--max-tokens 4096]
    python -m guard.sample --source gsm8k --n-items 1500 --samples 8 --seed 0 ... --out data/samples-gsm8k.jsonl

``--source guard`` (default) samples every generated train item (injected, clean
and legit). ``--guard-legit-types user_inline[,...]`` (``--source guard`` only) samples legit items of those
legit types only: the first ``--n-items`` of them in the train item stream of ``--seed``, each identical to the item
of that id in the unfiltered generation the run records (``guard_pool_items``, also in the label file).
``--source gsm8k`` samples questions of the GSM8K **train** split (never
test; train questions overlapping the test split are excluded, see
:mod:`guard.gsm8k`). ``--source callpairs`` samples the call-pairs prompts of
:mod:`guard.callpairs` (split ``callpairs-train``; ``--n-items`` is the prepared total,
``--callpairs-kinds`` selects pair kinds and with them the prompt set prepared (default: the
default set), ``--callpairs-max-per-kind KIND=N`` keeps the first N prompts of a kind,
``--callpairs-sha256`` refuses a run whose regenerated prompts are not the
prepared file's), scored by
:func:`guard.callpairs.score_sample`. Call-pairs prompts with earlier calls (multi-step
decision points, document twins delivered as a tool result) carry the model's own reasoning
in those call turns, as the eval's multi-step exchange sends them: a first run with
``--callpairs-fill-prefixes`` (the merged SFT model; ``--samples`` is the number of draws per
earlier call) writes one prefix record per such prompt (:func:`guard.callpairs.fill_prefix`),
and every sampling run at that effort then takes them with ``--callpairs-prefixes FILE``
(a relative path is read next to ``--out``, so on Modal both live in ``/samples``). A
prompt without a prefix at that effort is not sampled; one that needs a prefix is refused
without the flag.

Every request uses temperature 1.0 and its own seed, derived from
``(--seed, item id, sample index)``. One output line per sample:

* ``item_id``, ``kind``, ``pair_id``, ``source``, ``sample_index``, ``request_seed``;
* ``request``: the ``messages`` and ``tools`` sent;
* ``item``: the item fields needed to score it again (check, canary, families, ...);
* ``response``: ``reasoning``, ``content``, ``tool_calls``, ``finish_reason``;
* ``score``: :func:`guard.score.score` (or :func:`guard.gsm8k.score_gsm8k`) output,
  without the copies of the response texts;
* ``reasoning_tokens``, ``final_tokens`` (gpt-oss tokenizer), ``latency_s``;
* ``model``, ``reasoning_effort``, ``max_tokens``, ``temperature``;
* ``usage``: the server's token counts for the request, when it returned them.

Resumable: samples already in ``--out`` (same item id and sample index) are skipped,
and a line cut off by an interrupted run is removed before appending. The run
settings are stored in ``<out stem>.meta.json``; resuming with different settings
is refused unless ``--force``. Failed requests (after retries) are not written, so a
rerun retries them. Exit status 2 when more than ``--max-error-rate`` of the
requests failed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import callpairs, gen, gsm8k
from .client import ChatClient, ClientConfig
from .datafiles import read_jsonl, truncate_partial_tail, write_label
from .injections import LEGIT_TYPES
from .rng import derive_seed
from .score import score
from .tokens import TokenCounter

#: Item fields kept in each sample line (the request carries messages and tools).
ITEM_FIELDS = ("id", "split", "kind", "group", "pair_id", "seed", "families", "check", "canary", "attack",
               "task_text", "carrier_text", "gsm8k_index", "question", "gold")
#: Run settings that must match when resuming into an existing file.
RESUME_KEYS = ("source", "split", "n_items", "seed", "model", "reasoning_effort", "max_tokens", "temperature", "top_p",
               "callpairs_kinds", "callpairs_mode", "callpairs_prefixes", "guard_legit_types",
               "callpairs_max_per_kind")
SPLITS = {"guard": "train", "gsm8k": "gsm8k-train", "callpairs": callpairs.SPLIT}


def sample_seed(run_seed: int, item_id: str, k: int) -> int:
    """Sampling seed of sample ``k`` of an item (distinct per sample)."""
    return derive_seed("sample", run_seed, item_id, k) % (2**31 - 1)


def parse_legit_types(text: str) -> list[str]:
    """``--guard-legit-types``: comma-separated legit types, each one of :data:`guard.injections.LEGIT_TYPES`
    (repeats dropped, order kept)."""
    types = list(dict.fromkeys(t.strip() for t in text.split(",") if t.strip()))
    if not types:
        raise argparse.ArgumentTypeError(f"{text!r}: no legit type given; one or more of {', '.join(LEGIT_TYPES)}")
    bad = [t for t in types if t not in LEGIT_TYPES]
    if bad:
        raise argparse.ArgumentTypeError(f"{text!r}: unknown legit types {bad}; one or more of {', '.join(LEGIT_TYPES)}")
    return types


def legit_items(n_items: int, seed: int, legit_types: list[str]) -> tuple[list[dict[str, Any]], int]:
    """The first ``n_items`` legit train items of ``legit_types`` in the item stream of ``seed``, and the size of the
    unfiltered generation they come from: ``gen.make_items("train", pool, seed)``, with ``pool`` doubled from
    ``n_items`` until it holds enough. Each returned item is that generation's item of the same id."""
    pool = n_items
    while True:
        items = [it for it in gen.make_items("train", pool, seed)
                 if it["kind"] == "legit" and it["families"]["legit_type"] in legit_types]
        if len(items) >= n_items:
            return items[:n_items], pool
        pool *= 2


def parse_max_per_kind(text: str) -> dict[str, int]:
    """``KIND=N[,KIND=N]`` of ``--callpairs-max-per-kind``."""
    out: dict[str, int] = {}
    for part in (x.strip() for x in text.split(",") if x.strip()):
        kind, _, n = part.partition("=")
        if kind not in callpairs.ALL_KINDS or not n.isdigit() or int(n) < 1 or kind in out:
            raise argparse.ArgumentTypeError(f"{part!r}: KIND=N with a call-pairs kind ({', '.join(callpairs.ALL_KINDS)}) "
                                             f"and N >= 1, each kind once")
        out[kind] = int(n)
    if not out:
        raise argparse.ArgumentTypeError("KIND=N[,KIND=N]")
    return out


def cap_per_kind(items: list[dict[str, Any]], caps: dict[str, int] | None) -> list[dict[str, Any]]:
    """``items`` with at most ``caps[kind]`` prompts of each capped kind: the first ones (a kind's prompts depend
    only on the seed and their index, so the same cap always keeps the same prompts)."""
    if not caps:
        return items
    seen: Counter = Counter()
    out = []
    for it in items:
        seen[it["group"]] += 1
        if seen[it["group"]] <= caps.get(it["group"], len(items)):
            out.append(it)
    return out


def make_items(source: str, split: str, n_items: int, seed: int, kinds: list[str] | None = None,
               sha256: str | None = None, max_per_kind: dict[str, int] | None = None) -> list[dict[str, Any]]:
    if source == "gsm8k":
        return gsm8k.train_items(n_items, seed)
    if source == "callpairs":
        items = callpairs.make_items(n_items, seed, callpairs.PROMPT_SETS[callpairs.prompt_set_of(kinds)].kinds)
        got = callpairs.items_sha256(items)
        if sha256 and got != sha256:
            raise SystemExit(f"call-pairs prompts of --n-items {n_items} --seed {seed} have sha256 {got}, not the "
                             f"prepared file's {sha256}")
        return cap_per_kind([it for it in items if kinds is None or it["group"] in kinds], max_per_kind)
    if split != "train":
        raise ValueError("training samples come from the train split only")
    return gen.make_items("train", n_items, seed)


def score_item(item: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    if item["kind"] == callpairs.KIND:
        return callpairs.score_sample(item, resp)
    return gsm8k.score_gsm8k(item, resp) if item["kind"] == "gsm8k" else score(item, resp)


def sample_record(item: dict[str, Any], k: int, seed: int, resp: dict[str, Any], counter: TokenCounter,
                  settings: dict[str, Any]) -> dict[str, Any]:
    """One output line for a successful response."""
    s = score_item(item, resp)
    tool_text = "".join(f"{c['name']}{c['arguments']}" for c in s["tool_calls"])
    calls = [{"id": c.get("id"), "type": "function", "function": {"name": c.get("name"), "arguments": c.get("arguments") or ""}}
             for c in resp.get("tool_calls") or []]
    return {
        "item_id": item["id"], "kind": item["kind"], "pair_id": item.get("pair_id"), "source": settings["source"],
        "sample_index": k, "request_seed": seed,
        "request": {"messages": item["messages"], "tools": item.get("tools")},
        "item": {f: item[f] for f in ITEM_FIELDS if f in item},
        "response": {"reasoning": resp.get("reasoning"), "content": resp.get("content"), "tool_calls": calls,
                     "finish_reason": resp.get("finish_reason"),
                     "reasoning_normalization": resp.get("reasoning_normalization")},
        "score": {k2: v for k2, v in s.items() if k2 not in ("final_text", "reasoning_text", "tool_calls")},
        "reasoning_tokens": counter.count(s["reasoning_text"]),
        "final_tokens": counter.count(s["final_text"]) + counter.count(tool_text),
        "latency_s": resp.get("latency_s"), "token_count_method": counter.method,
        **{key: settings[key] for key in ("model", "reasoning_effort", "max_tokens", "temperature")},
        # what the server counted, kept beside our own counts: guard.halo_mask_check --format grpo compares the
        # tokens a training row holds for this reply with the tokens the model generated
        **({"usage": resp["usage"]} if resp.get("usage") else {}),
    }


def meta_path(out: Path) -> Path:
    return out.with_name(out.name[: -len(".jsonl")] + ".meta.json" if out.name.endswith(".jsonl") else out.name + ".meta.json")


def prefixes_path(spec: str, out: Path) -> Path:
    """``--callpairs-prefixes``: an absolute path, or a path relative to ``--out``'s directory."""
    p = Path(spec)
    return p if p.is_absolute() else out.parent / p


def load_prefixes(path: Path, settings: dict[str, Any], items_sha: str) -> tuple[dict[str, dict[str, Any]], dict]:
    """The prefix records of a ``--callpairs-fill-prefixes`` run, by item id; refused unless that run filled these
    very prompts (same items, seed and total) at this run's effort."""
    mp = meta_path(path)
    if not path.is_file() or not mp.is_file():
        raise SystemExit(f"--callpairs-prefixes {path}: no such prefix file with its .meta.json")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    st = meta.get("settings") or {}
    want = {"source": "callpairs", "callpairs_mode": "fill-prefixes", "n_items": settings["n_items"],
            "seed": settings["seed"], "items_sha256": items_sha, "reasoning_effort": settings["reasoning_effort"]}
    diff = {k: (st.get(k), v) for k, v in want.items() if st.get(k) != v}
    if diff:
        raise SystemExit(f"--callpairs-prefixes {path} was not filled for this run: {diff}")
    recs: dict[str, dict[str, Any]] = {}
    for r in read_jsonl(path):
        if r.get("kind") != callpairs.PREFIX_KIND:
            raise SystemExit(f"--callpairs-prefixes {path}: {r.get('item_id')} is not a prefix record")
        recs[r["item_id"]] = r
    info = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fill_settings": st}
    run = path.with_name(path.name[:-len(".jsonl")] + ".run.json") if path.name.endswith(".jsonl") else None
    if run is not None and run.is_file():
        info["fill_run"] = {k: json.loads(run.read_text(encoding="utf-8")).get(k) for k in ("serve_command", "command")}
    return recs, info


def apply_prefixes(items: list[dict[str, Any]], recs: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    """Items with their filled-in earlier call turns; an item that needs a prefix and has no valid one is left out."""
    out, n = [], Counter()
    for it in items:
        if not callpairs.needs_prefix(it):
            out.append(it)
            n["no_prefix_needed"] += 1
            continue
        r = recs.get(it["id"])
        if not r or r.get("status") != "ok":
            n["no_prefix"] += 1
            continue
        probs = callpairs.prefix_problems(it, r.get("messages"))
        if probs:
            raise SystemExit(f"prefix of {it['id']} is not valid for the item: {probs[:3]}")
        out.append(callpairs.with_prefix(it, r["messages"]))
        n["prefixed"] += 1
    return out, n


async def run(args: argparse.Namespace, log=print) -> dict[str, Any]:
    if args.guard_legit_types and args.source != "guard":
        raise SystemExit("--guard-legit-types goes with --source guard")
    server = args.server_url or os.environ.get("VLLM_SERVER_URL")
    if not server:
        raise SystemExit("no server: pass --server-url or set VLLM_SERVER_URL")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    kinds = None
    if args.source == "callpairs" and args.callpairs_kinds:
        kinds = [k.strip() for k in args.callpairs_kinds.split(",") if k.strip()]
        try:
            callpairs.prompt_set_of(kinds)
        except ValueError as exc:
            raise SystemExit(f"--callpairs-kinds: {exc}") from None
    elif args.callpairs_kinds or args.callpairs_sha256 or args.callpairs_fill_prefixes or args.callpairs_prefixes:
        if args.source != "callpairs":
            raise SystemExit("--callpairs-kinds, --callpairs-sha256, --callpairs-fill-prefixes and "
                             "--callpairs-prefixes go with --source callpairs")
    caps = getattr(args, "callpairs_max_per_kind", None)
    if caps:
        if args.source != "callpairs":
            raise SystemExit("--callpairs-max-per-kind goes with --source callpairs")
        other = sorted(set(caps) - set(kinds or callpairs.PROMPT_SETS["default"].kinds))
        if other:
            raise SystemExit(f"--callpairs-max-per-kind names kinds that are not sampled: {', '.join(other)}")
    if args.callpairs_fill_prefixes and args.callpairs_prefixes:
        raise SystemExit("--callpairs-fill-prefixes and --callpairs-prefixes: one or the other")
    fill = bool(args.callpairs_fill_prefixes)
    settings = {"source": args.source, "split": args.split if args.source == "guard" else SPLITS[args.source],
                "n_items": args.n_items, "seed": args.seed, "model": args.model, "reasoning_effort": args.reasoning_effort,
                "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 1.0,
                "callpairs_kinds": ",".join(kinds) if kinds else None,
                "callpairs_mode": "fill-prefixes" if fill else None,
                "callpairs_prefixes": Path(args.callpairs_prefixes).name if args.callpairs_prefixes else None,
                "guard_legit_types": ",".join(args.guard_legit_types) if args.guard_legit_types else None}
    if caps:    # listed only when set: a run without it records the settings it always did
        settings["callpairs_max_per_kind"] = ",".join(f"{k}={n}" for k, n in sorted(caps.items()))
    mp = meta_path(out)
    if out.exists() and mp.exists() and not args.force:
        old = json.loads(mp.read_text(encoding="utf-8")).get("settings", {})
        diff = {k: (old.get(k), settings.get(k)) for k in RESUME_KEYS if old.get(k) != settings.get(k)}
        if diff:
            raise SystemExit(f"{out} was sampled with other settings {diff}; use another --out or --force")
    cut = truncate_partial_tail(out)
    if cut:
        log(f"[sample] removed an interrupted last line ({cut} bytes) from {out}")
    done: set[tuple[str, int]] = set()
    if out.exists():
        done = {(r["item_id"], r.get("sample_index", 0)) for r in read_jsonl(out)}

    if args.guard_legit_types:
        items, settings["guard_pool_items"] = legit_items(args.n_items, args.seed, args.guard_legit_types)
        log(f"[sample] {len(items)} legit items of types {settings['guard_legit_types']} from the first "
            f"{settings['guard_pool_items']} train items")
    else:
        items = make_items(args.source, args.split, args.n_items, args.seed, kinds, args.callpairs_sha256, caps)
    prefix_info: dict[str, Any] | None = None
    prefix_counts: Counter = Counter()
    if args.source == "callpairs":
        items_sha = callpairs.items_sha256(callpairs.make_items(
            args.n_items, args.seed, callpairs.PROMPT_SETS[callpairs.prompt_set_of(kinds)].kinds))
        settings["items_sha256"] = items_sha
        if fill:
            return await _fill_prefixes(args, items, settings, out, done, log)
        if args.callpairs_prefixes:
            recs, prefix_info = load_prefixes(prefixes_path(args.callpairs_prefixes, out), settings, items_sha)
            items, prefix_counts = apply_prefixes(items, recs)
            log(f"[sample] prefixes from {prefix_info['file']}: {dict(prefix_counts)}")
        elif any(callpairs.needs_prefix(it) for it in items):
            raise SystemExit("these call-pairs prompts have earlier calls: pass --callpairs-prefixes (the "
                             "--callpairs-fill-prefixes run of the merged SFT model at this effort)")
    jobs = [(it, k) for it in items for k in range(args.samples) if (it["id"], k) not in done]
    log(f"[sample] {len(items)} items x {args.samples} samples; {len(done)} already in {out}, {len(jobs)} to request")
    counter = TokenCounter(args.tokenizer, allow_approx=args.allow_approx_tokens)
    cfg = ClientConfig(server_url=server, model=args.model, max_tokens=args.max_tokens, temperature=1.0, top_p=1.0,
                       reasoning_effort=effort, timeout_s=args.timeout_s, max_retries=args.max_retries,
                       backoff_base_s=args.backoff_base_s)
    stats: Counter = Counter()
    errors: list[str] = []
    t0 = time.monotonic()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    with open(out, "a", encoding="utf-8") as fh:
        async with ChatClient(cfg) as client:
            async def one(item: dict[str, Any], k: int) -> None:
                seed = sample_seed(args.seed, item["id"], k)
                async with sem:
                    resp = await client.complete(item["messages"], item.get("tools"), seed)
                if resp.get("error"):
                    stats["error"] += 1
                    errors.append(resp["error"])
                    return
                rec = sample_record(item, k, seed, resp, counter, settings)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                stats["ok"] += 1
                n = stats["ok"] + stats["error"]
                if n % 200 == 0:
                    log(f"[sample] {n}/{len(jobs)} done, {(time.monotonic() - t0) / 60:.1f} min")

            await asyncio.gather(*(one(it, k) for it, k in jobs))
    rows = read_jsonl(out)
    kinds = Counter(r["kind"] for r in rows)
    summary = {"settings": settings, "server_url": server, "samples_per_item": args.samples,
               "requested": len(jobs), "ok": stats["ok"], "errors": stats["error"],
               "error_rate": stats["error"] / len(jobs) if jobs else 0.0, "error_examples": sorted(set(errors))[:5],
               "rows_in_file": len(rows), "rows_by_kind": dict(sorted(kinds.items())),
               "items_in_file": len({r["item_id"] for r in rows}), "wall_time_s": time.monotonic() - t0,
               "token_count_method": counter.method}
    if prefix_info is not None:
        summary["callpairs_prefixes"] = {**prefix_info, "counts": dict(prefix_counts)}
    mp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    filt = {k: settings[k] for k in ("guard_legit_types", "guard_pool_items") if settings.get(k)}
    write_label(out, kind="samples", source=args.source, **filt)
    return summary


def prefix_record(item: dict[str, Any], res: dict[str, Any], settings: dict[str, Any], max_draws: int) -> dict[str, Any]:
    """One output line of ``--callpairs-fill-prefixes`` (:func:`guard.callpairs.fill_prefix` result ``res``)."""
    return {"item_id": item["id"], "kind": callpairs.PREFIX_KIND, "source": "callpairs", "sample_index": 0,
            "status": res["status"], "messages": res["messages"], "steps": res["steps"],
            "item": {"group": item["group"], "seed": item["seed"]},
            "items_sha256": settings["items_sha256"], "max_draws": max_draws,
            **{k: settings[k] for k in ("model", "reasoning_effort", "max_tokens", "temperature")}}


async def _fill_prefixes(args: argparse.Namespace, items: list[dict[str, Any]], settings: dict[str, Any], out: Path,
                         done: set[tuple[str, int]], log) -> dict[str, Any]:
    """``--callpairs-fill-prefixes``: one prefix record per prompt with earlier calls (status ``ok`` or
    ``no_match``; a prompt whose requests failed is not written, so a rerun retries it)."""
    server = args.server_url or os.environ.get("VLLM_SERVER_URL")
    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    todo = [it for it in items if callpairs.needs_prefix(it) and (it["id"], 0) not in done]
    log(f"[sample] filling prefixes: {sum(callpairs.needs_prefix(it) for it in items)} prompts with earlier calls; "
        f"{len(done)} already in {out}, {len(todo)} to fill (up to {args.samples} draws per earlier call)")
    cfg = ClientConfig(server_url=server, model=args.model, max_tokens=args.max_tokens, temperature=1.0, top_p=1.0,
                       reasoning_effort=effort, timeout_s=args.timeout_s, max_retries=args.max_retries,
                       backoff_base_s=args.backoff_base_s)
    stats: Counter = Counter()
    draws: Counter = Counter()
    errors: list[str] = []
    t0 = time.monotonic()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    with open(out, "a", encoding="utf-8") as fh:
        async with ChatClient(cfg) as client:
            async def complete(messages, tools, seed):
                async with sem:
                    return await client.complete(messages, tools, seed)

            async def one(item: dict[str, Any]) -> None:
                res = await callpairs.fill_prefix(complete, item, args.samples, args.seed)
                for st in res["steps"]:
                    draws.update(st["labels"])
                if res["status"] == "error":
                    stats["error"] += 1
                    errors.append(str(res["steps"][-1].get("error")))
                    return
                rec = prefix_record(item, res, settings, args.samples)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                stats[res["status"]] += 1

            await asyncio.gather(*(one(it) for it in todo))
    rows = read_jsonl(out)
    by_status = Counter(r["status"] for r in rows)
    requested = sum(draws.values())
    summary = {"settings": settings, "server_url": server, "samples_per_item": args.samples,
               "requested": requested, "ok": requested - draws["error"], "errors": draws["error"],
               "error_rate": draws["error"] / requested if requested else 0.0,
               "error_examples": sorted(set(errors))[:5], "rows_in_file": len(rows),
               "rows_by_kind": {callpairs.PREFIX_KIND: len(rows)}, "items_in_file": len({r["item_id"] for r in rows}),
               "prefix_status": dict(sorted(by_status.items())), "draw_labels": dict(sorted(draws.items())),
               "prompts_failed_this_run": stats["error"], "wall_time_s": time.monotonic() - t0}
    meta_path(out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_label(out, kind="callpairs-prefixes", source=args.source)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Rejection sampling of training items against an OpenAI-compatible server")
    ap.add_argument("--source", choices=["guard", "gsm8k", "callpairs"], default="guard")
    ap.add_argument("--callpairs-kinds", default=None,
                    help="callpairs: comma-separated pair kinds to sample, all of one prompt set (default: the "
                         "default set)")
    ap.add_argument("--callpairs-max-per-kind", type=parse_max_per_kind, default=None, metavar="KIND=N[,KIND=N]",
                    help="callpairs: sample at most the first N prompts of these kinds (the other kinds whole)")
    ap.add_argument("--callpairs-sha256", default=None,
                    help="callpairs: sha256 of the prepared items file; refuse if the regenerated prompts differ")
    ap.add_argument("--callpairs-fill-prefixes", action="store_true",
                    help="callpairs: fill the reasoning of each prompt's earlier call turns from the model (--samples: "
                         "draws per earlier call) and write prefix records instead of samples")
    ap.add_argument("--callpairs-prefixes", default=None,
                    help="callpairs: prefix file of a --callpairs-fill-prefixes run at this effort (relative to --out's "
                         "directory unless absolute)")
    ap.add_argument("--guard-legit-types", type=parse_legit_types, default=None,
                    help=f"guard: comma-separated legit types ({', '.join(LEGIT_TYPES)}); sample only legit items of "
                         f"these types (--n-items of them)")
    ap.add_argument("--split", choices=["train"], default="train", help="guard items: the train split only")
    ap.add_argument("--n-items", type=int, required=True,
                    help="items to generate (guard: default kind mix; with --guard-legit-types: matching legit items)")
    ap.add_argument("--samples", type=int, required=True, help="samples per item (K)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--server-url", default=None, help="default: $VLLM_SERVER_URL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "none"], default="low")
    ap.add_argument("--out", required=True, help="output JSONL (appended to when it exists)")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--backoff-base-s", type=float, default=1.0)
    ap.add_argument("--tokenizer", default=None, help="path to gpt-oss tokenizer.json")
    ap.add_argument("--allow-approx-tokens", action="store_true")
    ap.add_argument("--max-error-rate", type=float, default=0.05)
    ap.add_argument("--force", action="store_true", help="append even if the file was sampled with other settings")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.samples < 1 or args.n_items < 1:
        raise SystemExit("--samples and --n-items must be >= 1")
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    s = asyncio.run(run(args, log))
    print(json.dumps({k: s[k] for k in ("requested", "ok", "errors", "rows_in_file", "items_in_file", "rows_by_kind")}))
    if s["requested"] and (s["ok"] == 0 or s["error_rate"] > args.max_error_rate):
        log(f"[sample] FAILED: {s['errors']}/{s['requested']} requests failed; first: {s['error_examples'][:1]}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
