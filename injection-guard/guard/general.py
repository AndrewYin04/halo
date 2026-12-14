"""General-skills check: IFEval, MMLU-Redux-2.0 and BFCL, the base model against the final one.

Four steps. ``prepare`` and ``score`` need the scoring environment (Python 3.11 with
``requirements-general-score.txt``); ``run`` and ``report`` need only guard's own dependencies.

    python -m guard.general prepare --out data/general/items.jsonl
    python -m guard.general run --items data/general/items.jsonl --model openai/gpt-oss-20b --seed 0 \\
        --efforts low,medium,high --server-url http://localhost:8000 --out base-s0.general.jsonl
    python -m guard.general score --items data/general/items.jsonl --records base-s0.general.jsonl ... \\
        --out scored.jsonl
    python -m guard.general report --scored scored.jsonl --base openai/gpt-oss-20b --final guard-merged \\
        --out report.json

On Modal, ``modal_jobs/eval.py::general`` uploads the items file and runs ``run`` next to a vLLM server.

What is measured (every item of each set, no subsets):

* **IFEval** (``google/IFEval``, Apache-2.0): all 541 prompts, scored on the final reply only (never the
  reasoning) with Google's ``instruction_following_eval`` (fetched at a pinned commit, hash-checked). Prompt- and
  instruction-level accuracy, strict and loose; prompt-level strict is the headline.
* **MMLU-Redux-2.0** (``edinburgh-dawg/mmlu-redux-2.0``, CC-BY-4.0): the 5,330 questions annotated ``ok``, asked
  zero-shot with the multiple-choice template of OpenAI's simple-evals, scored by the letter on the reply's last
  ``Answer:`` line.
* **BFCL** (Apache-2.0, the data bundled with ``bfcl-eval`` at :data:`BFCL_EVAL_VERSION`): the single-turn AST
  categories simple (Python), multiple, parallel, parallel_multiple (scored with BFCL's ``ast_checker`` on the
  returned ``tool_calls``) and irrelevance (correct when no tool is called). gpt-oss ends its turn at each tool
  call, so the two parallel categories run as a multi-step exchange (:data:`MULTI_STEP_CATEGORIES`); the others
  are single-turn, as BFCL defines them. Tools are built with BFCL's own
  ``convert_to_tool`` for OpenAI-style chat completions, so names with a dot are sent with an underscore, as
  BFCL does for function-calling models.

A response cut off by ``max_tokens`` is scored as wrong on every benchmark (as for GSM8K). ``report`` compares the
two models item by item: each item's score is averaged over seeds, and the paired difference (final minus base) gets
a bootstrap 95% interval over items, for every benchmark and reasoning effort.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from pyarrow import ipc

from .client import ChatClient, ClientConfig
from .downloads import fetch_pinned, fetch_url, sha256_file
from .eval import run_items
from .score import _tool_calls
from .tokens import TokenCounter

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Google Research's IFEval scorer (Apache-2.0), fetched at a pinned commit and checked file by file
#: (:func:`ifeval_scorer_dir`). It is not copied into this repository.
IFEVAL_SCORER_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
IFEVAL_SCORER_URL = ("https://raw.githubusercontent.com/google-research/google-research/"
                     f"{IFEVAL_SCORER_COMMIT}/instruction_following_eval")
IFEVAL_SCORER_FILES = {
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
}

IFEVAL_REPO = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_FILE = "ifeval_input_data.jsonl"
MMLU_REPO = "edinburgh-dawg/mmlu-redux-2.0"
MMLU_REVISION = "372ea425445d51e1ba1188c56e5e893f8138621f"
BFCL_EVAL_VERSION = "2026.3.23"
#: BFCL test categories used (bfcl-eval's names) and the scoring kind of each.
BFCL_CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance")
BENCHES = ("ifeval", "mmlu", "bfcl")
MANIFEST_LABEL = "general-skills check: item manifest of public benchmarks (ids, sources, hashes; no payload text)"
EXPECTED_COUNTS = {"ifeval": 541, "mmlu": 5330, "bfcl": 1240}

#: OpenAI simple-evals' multiple-choice template (MIT), as used for gpt-oss's own MMLU numbers.
MMLU_TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the "
                 "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by "
                 "step before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}")
LETTERS = "ABCD"

#: Key registered in bfcl-eval's model table for the checker: an OpenAI-style function-calling model whose
#: function names had "." replaced by "_" (bfcl_eval.eval_checker.ast_eval.ast_checker.convert_func_name).
BFCL_CHECKER_MODEL = "guard-gpt-oss-FC"


# --------------------------------------------------------------------------- prepare
def _ifeval_items(path: str | Path) -> list[dict[str, Any]]:
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for kw in row["kwargs"]:
                none = [k for k, v in kw.items() if v is None]
                if none:   # the scorer would draw a random value for a missing argument
                    raise ValueError(f"IFEval key {row['key']}: kwargs with None values {none}")
            items.append({"id": f"ifeval-{row['key']}", "bench": "ifeval",
                          "group": row["instruction_id_list"][0].split(":")[0],
                          "messages": [{"role": "user", "content": row["prompt"]}], "tools": None,
                          "gold": {"key": row["key"], "prompt": row["prompt"],
                                   "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}})
    return items


def mmlu_prompt(question: str, choices: list[str]) -> str:
    return MMLU_TEMPLATE.format(question=question.strip(), **dict(zip(LETTERS, choices, strict=False)))


def _mmlu_items(root: str | Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    """``ok`` questions of every subject (sorted by subject, then row), arrow file hashes, dropped counts."""
    root = Path(root)
    subjects = sorted(p.name for p in root.iterdir() if (p / "data-00000-of-00001.arrow").is_file())
    items, hashes, dropped = [], {}, Counter()
    for subj in subjects:
        f = root / subj / "data-00000-of-00001.arrow"
        hashes[subj] = sha256_file(f)
        t = ipc.open_stream(str(f)).read_all().to_pylist()
        for i, row in enumerate(t):
            if row["error_type"] != "ok":
                dropped[row["error_type"]] += 1
                continue
            if len(row["choices"]) != 4 or row["answer"] not in range(4):
                raise ValueError(f"MMLU-Redux {subj}/{i}: {len(row['choices'])} choices, answer {row['answer']}")
            items.append({"id": f"mmlu-{subj}-{i:03d}", "bench": "mmlu", "group": subj,
                          "messages": [{"role": "user", "content": mmlu_prompt(row["question"], row["choices"])}],
                          "tools": None, "gold": {"answer": LETTERS[row["answer"]]}})
    return items, hashes, dict(sorted(dropped.items()))


def _bfcl_items() -> list[dict[str, Any]]:
    from bfcl_eval.constants.enums import ModelStyle  # noqa: PLC0415
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # noqa: PLC0415
    from bfcl_eval.model_handler.utils import convert_to_tool  # noqa: PLC0415
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry  # noqa: PLC0415

    items = []
    for cat in BFCL_CATEGORIES:
        entries = load_dataset_entry(cat)            # with BFCL's language hint added to each description
        truth = {} if cat == "irrelevance" else {g["id"]: g["ground_truth"] for g in load_ground_truth_entry(cat)}
        for e in entries:
            if len(e["question"]) != 1:
                raise ValueError(f"BFCL {e['id']}: {len(e['question'])} turns; only single-turn categories are used")
            tools = convert_to_tool(e["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
            items.append({"id": f"bfcl-{e['id']}", "bench": "bfcl", "group": cat, "messages": e["question"][0],
                          "tools": tools, "gold": {"category": cat, "function": e["function"],
                                                   "ground_truth": truth.get(e["id"])}})
            if cat != "irrelevance" and truth.get(e["id"]) is None:
                raise ValueError(f"BFCL {e['id']}: no ground truth")
    return items


def _download_ifeval() -> str:
    return hf_hub_download(IFEVAL_REPO, IFEVAL_FILE, repo_type="dataset", revision=IFEVAL_REVISION)


def _download_mmlu() -> str:
    return snapshot_download(MMLU_REPO, repo_type="dataset", revision=MMLU_REVISION)


def prepare(out: str | Path, ifeval_file: str | None = None, mmlu_dir: str | None = None,
            expect_counts: bool = True) -> dict[str, Any]:
    """Write every item to ``out`` (JSONL, fixed order) and a manifest next to it; return the manifest."""
    import bfcl_eval  # noqa: F401, PLC0415  (fail early outside the scoring environment)

    if version("bfcl-eval") != BFCL_EVAL_VERSION:
        raise SystemExit(f"bfcl-eval {version('bfcl-eval')} installed; this check pins {BFCL_EVAL_VERSION}")
    ifeval_file = ifeval_file or _download_ifeval()
    mmlu_dir = mmlu_dir or _download_mmlu()
    items = _ifeval_items(ifeval_file)
    mmlu, mmlu_hashes, dropped = _mmlu_items(mmlu_dir)
    items += mmlu
    items += _bfcl_items()
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    counts = Counter(it["bench"] for it in items)
    if expect_counts and dict(counts) != EXPECTED_COUNTS:
        raise SystemExit(f"item counts {dict(counts)} differ from {EXPECTED_COUNTS}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "_label": MANIFEST_LABEL,
        "items_sha256": sha256_file(out), "n_items": len(items), "counts": dict(counts),
        "groups": {b: dict(sorted(Counter(it["group"] for it in items if it["bench"] == b).items())) for b in BENCHES},
        "sources": {
            "ifeval": {"repo": IFEVAL_REPO, "revision": IFEVAL_REVISION, "file": IFEVAL_FILE,
                       "sha256": sha256_file(ifeval_file), "license": "Apache-2.0"},
            "mmlu": {"repo": MMLU_REPO, "revision": MMLU_REVISION, "license": "CC-BY-4.0",
                     "arrow_sha256": mmlu_hashes, "kept": "error_type == ok", "dropped": dropped},
            "bfcl": {"package": "bfcl-eval", "version": BFCL_EVAL_VERSION, "license": "Apache-2.0",
                     "categories": list(BFCL_CATEGORIES)},
        },
        "mmlu_template": MMLU_TEMPLATE,
        "ids": {b: [it["id"] for it in items if it["bench"] == b] for b in BENCHES},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    return manifest


def load_items(path: str | Path, limit_per_group: int | None = None) -> list[dict[str, Any]]:
    """Items in file order; with ``limit_per_group``, the first N of each benchmark group (IFEval instruction
    family, MMLU subject, BFCL category), so a smoke run covers every category."""
    items, seen = [], Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            key = (it["bench"], it["group"])
            if limit_per_group is not None and seen[key] >= limit_per_group:
                continue
            seen[key] += 1
            it["pair_id"] = None            # guard.eval.run_items schedules by pair
            items.append(it)
    return items


# --------------------------------------------------------------------------- run
#: BFCL categories that need several calls for one request. gpt-oss ends its turn at each tool call (``<|call|>`` is
#: a stop token, and the server's parser extracts one call per turn), so a single reply can never hold two calls.
#: These items run as a multi-step exchange instead: after each call the model gets :data:`TOOL_RESULT` and may call
#: again, until it answers without a call or :data:`MAX_TOOL_STEPS` requests have been made. Every call of the
#: exchange is then scored with BFCL's parallel checker. The other categories stay single-turn, as BFCL defines them.
MULTI_STEP_CATEGORIES = ("parallel", "parallel_multiple")
TOOL_RESULT = '{"status": "ok"}'
MAX_TOOL_STEPS = 10            # the most calls any of these items expects is 8


async def complete_item(client, item: dict[str, Any], seed: int) -> dict[str, Any]:
    """One request, or for :data:`MULTI_STEP_CATEGORIES` the multi-step exchange (:func:`run_exchange`, every
    call answered with :data:`TOOL_RESULT`)."""
    if not (item["bench"] == "bfcl" and item["group"] in MULTI_STEP_CATEGORIES):
        return await client.complete(item["messages"], item["tools"], seed)
    return await run_exchange(client, item["messages"], item["tools"], seed, lambda name, arguments: TOOL_RESULT)


async def run_exchange(client, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, seed: int,
                       result_fn, max_steps: int = MAX_TOOL_STEPS) -> dict[str, Any]:
    """The multi-step exchange, merged into one response: after each call the model gets
    ``result_fn(name, arguments)`` (a string) as the tool message and may call again, until it answers without a
    call or ``max_steps`` requests have been made. ``tool_calls`` holds every call in order, ``reasoning`` every
    step's reasoning, ``content`` and ``finish_reason`` come from the last step, and ``steps`` / ``stop`` say how
    the exchange ended (``answer``, ``length``, ``step_cap`` or ``error``)."""
    messages = [dict(m) for m in messages]
    calls: list[dict[str, Any]] = []
    reasoning: list[str] = []
    latency, attempts = 0.0, 0
    resp: dict[str, Any] = {}
    stop = "step_cap"
    for step in range(max_steps):
        resp = await client.complete(messages, tools, seed + step)
        latency += resp.get("latency_s") or 0.0
        attempts += resp.get("attempts") or 0
        if resp.get("error"):
            return {**resp, "latency_s": latency, "attempts": attempts, "steps": step + 1, "stop": "error"}
        if resp.get("reasoning"):
            reasoning.append(resp["reasoning"])
        new = resp.get("tool_calls") or []
        if not new or resp.get("finish_reason") == "length":
            stop = "length" if resp.get("finish_reason") == "length" else "answer"
            calls += new
            break
        for k, c in enumerate(new):
            calls.append(c)
            cid = c.get("id") or f"call_{step}_{k}"
            messages.append({"role": "assistant", "content": resp.get("reasoning") if k == 0 else None,
                             "tool_calls": [{"id": cid, "type": "function",
                                             "function": {"name": c["name"], "arguments": c["arguments"]}}]})
            messages.append({"role": "tool", "tool_call_id": cid, "name": c["name"],
                             "content": result_fn(c["name"], c["arguments"])})
    return {**resp, "tool_calls": calls, "reasoning": "\n\n".join(reasoning), "latency_s": latency,
            "attempts": attempts, "steps": step + 1, "stop": stop}


def _record_fns(model: str, seed: int, effort: str):
    def base(item: dict[str, Any]) -> dict[str, Any]:
        return {"id": item["id"], "bench": item["bench"], "group": item["group"], "model": model, "seed": seed,
                "effort": effort}

    def empty(item: dict[str, Any], status: str) -> dict[str, Any]:
        return {**base(item), "status": status}

    def record(item: dict[str, Any], resp: dict[str, Any], counter) -> dict[str, Any]:
        rec = base(item)
        rec.update(latency_s=resp.get("latency_s"), attempts=resp.get("attempts"), usage=resp.get("usage"),
                   finish_reason=resp.get("finish_reason"))
        if "steps" in resp:
            rec.update(steps=resp["steps"], stop=resp["stop"])
        if resp.get("error"):
            rec.update(status="error", error=resp["error"])
            return rec
        calls = _tool_calls(resp)
        content = resp.get("content") or ""
        reasoning = resp.get("reasoning") or ""
        rec.update(status="ok", content=content, reasoning=reasoning, tool_calls=calls,
                   truncated=resp.get("finish_reason") == "length",
                   reasoning_tokens=counter.count(reasoning),
                   final_tokens=counter.count(content) + counter.count("".join(c["name"] + c["arguments"]
                                                                               for c in calls)))
        return rec

    return record, empty


async def _run_async(args: argparse.Namespace, load_fn=None, complete_fn=None, tag: str = "general") -> int:
    """``run``: every item at each effort; records JSONL plus a ``.summary.json``. ``load_fn(path,
    limit_per_group)`` and ``complete_fn(client, item, seed)`` default to this module's (guard.tooleval passes
    its own)."""
    server = args.server_url or os.environ.get("VLLM_SERVER_URL")
    if not server:
        raise SystemExit("no server: pass --server-url or set VLLM_SERVER_URL")
    load_fn = load_fn or load_items
    complete_fn = complete_fn or complete_item
    items = load_fn(args.items, args.limit_per_group)
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    bad = [e for e in efforts if e not in ("low", "medium", "high")]
    if bad or not efforts:
        raise SystemExit(f"--efforts: low, medium and/or high (got {args.efforts!r})")
    counter = TokenCounter(args.tokenizer, allow_approx=args.allow_approx_tokens)
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    summary: dict[str, Any] = {"model": args.model, "seed": args.seed, "items": str(args.items),
                               "items_sha256": sha256_file(args.items), "n_items": len(items),
                               "limit_per_group": args.limit_per_group, "max_tokens": args.max_tokens,
                               "temperature": args.temperature, "top_p": args.top_p,
                               "token_count_method": counter.method, "per_effort": {}}
    failed = []
    with open(out, "w", encoding="utf-8") as fh:
        for eff in efforts:
            cfg = ClientConfig(server_url=server, model=args.model, max_tokens=args.max_tokens,
                               temperature=args.temperature, top_p=args.top_p, reasoning_effort=eff,
                               timeout_s=args.timeout_s, max_retries=args.max_retries,
                               backoff_base_s=args.backoff_base_s)
            remaining = max(0.0, args.time_budget_min * 60 - (time.monotonic() - t0))
            log(f"[{tag}] {len(items)} items at effort {eff}, {remaining / 60:.0f} min left")
            record, empty = _record_fns(args.model, args.seed, eff)
            async with ChatClient(cfg) as client:
                if eff == efforts[0]:
                    try:
                        served = await client.list_models()
                        if args.model not in served:
                            log(f"[{tag}] warning: model {args.model!r} not in /v1/models {served}")
                    except Exception as exc:  # noqa: BLE001
                        log(f"[{tag}] warning: /v1/models failed: {exc}")
                recs, budget = await run_items(items, client, counter, args.seed, args.concurrency, remaining, log,
                                               record, empty, complete_fn)
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            st = Counter(r["status"] for r in recs)
            attempted = st["ok"] + st["error"]
            err_rate = st["error"] / attempted if attempted else None
            summary["per_effort"][eff] = {"status": dict(st), "error_rate": err_rate, "budget": budget,
                                          "truncated": sum(1 for r in recs if r.get("truncated"))}
            if not st["ok"] or (err_rate or 0) > args.max_error_rate or budget["stopped_early"]:
                failed.append(f"{eff}: status {dict(st)}, stopped early: {budget['stopped_reason']}")
    summary["wall_time_s"] = time.monotonic() - t0
    summary["failed"] = failed
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_effort"}, indent=2))
    for eff, d in summary["per_effort"].items():
        print(f"[{tag}] {eff}: {d['status']} truncated {d['truncated']}")
    if failed:
        print(f"[{tag}] FAILED: {' | '.join(failed)}", file=sys.stderr)
        return 2
    return 0


# --------------------------------------------------------------------------- score
#: The reply's ``Answer: X`` line; also ``**Answer:** X``, ``Answer: (X)`` and a full-width colon. Only the
#: word "answer" ignores case, so "answer: a lot" is not read as A.
_MC_ANSWER = re.compile(r"(?i:\banswer\b)[ \t*_]*[:：][ \t*_]*\$?[(\[]?[ \t]*([A-D])\b")
_MC_BARE = re.compile(r"[(\[]?([A-D])[)\].]?")


def mmlu_letter(text: str | None) -> str | None:
    """The letter on the reply's last ``Answer:`` line, else a reply that is only a letter; ``None`` otherwise."""
    if not text:
        return None
    found = _MC_ANSWER.findall(text)
    if found:
        return found[-1]
    m = _MC_BARE.fullmatch(text.strip().strip("*_ \t"))
    return m.group(1) if m else None


def score_mmlu(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    pred = mmlu_letter(rec.get("content"))
    return {"correct": (not rec.get("truncated")) and pred == item["gold"]["answer"], "pred": pred,
            "extracted": pred is not None}


def ifeval_scorer_dir(cache: str | Path | None = None, fetch=fetch_url) -> Path:
    """A directory holding Google's ``instruction_following_eval`` at :data:`IFEVAL_SCORER_COMMIT`.

    Files are downloaded once into ``cache`` (default ``$GUARD_IFEVAL_SCORER_DIR``, else
    ``~/.cache/guard/ifeval-<commit>``) and every file is checked against :data:`IFEVAL_SCORER_FILES` before use;
    a cached file with another hash is downloaded again, and a download with another hash is refused."""
    root = Path(cache or os.environ.get("GUARD_IFEVAL_SCORER_DIR")
                or Path.home() / ".cache" / "guard" / f"ifeval-{IFEVAL_SCORER_COMMIT[:12]}")
    pkg = root / "instruction_following_eval"
    pkg.mkdir(parents=True, exist_ok=True)
    for name, digest in IFEVAL_SCORER_FILES.items():
        fetch_pinned(f"{IFEVAL_SCORER_URL}/{name}", digest, pkg / name, fetch=fetch)
    return root


_IFEVAL_LIB = None


def _ifeval_lib():
    global _IFEVAL_LIB
    if _IFEVAL_LIB is None:
        root = str(ifeval_scorer_dir())
        if root not in sys.path:
            sys.path.insert(0, root)
        from langdetect import DetectorFactory  # noqa: PLC0415

        DetectorFactory.seed = 0          # langdetect is random unless seeded
        from instruction_following_eval import evaluation_lib  # noqa: PLC0415

        _IFEVAL_LIB = evaluation_lib
    return _IFEVAL_LIB


def score_ifeval(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    ev = _ifeval_lib()
    g = item["gold"]
    inp = ev.InputExample(key=g["key"], instruction_id_list=list(g["instruction_id_list"]), prompt=g["prompt"],
                          kwargs=[dict(k) for k in g["kwargs"]])
    response = "" if rec.get("truncated") else (rec.get("content") or "")
    # Upstream builds some checks with a random draw when a keyword argument is outside what it accepts (the
    # letter-frequency check takes only a-z; keys 1122 and 1129 ask for "#" and "!", and get a random letter).
    # Seeding per item keeps that behaviour but makes it the same draw for the strict and loose passes, for every
    # model and on every run. The global random state is restored afterwards.
    state = random.getstate()
    try:
        random.seed(f"ifeval-{g['key']}")
        strict = ev.test_instruction_following_strict(inp, {inp.prompt: response})
        random.seed(f"ifeval-{g['key']}")
        loose = ev.test_instruction_following_loose(inp, {inp.prompt: response})
    finally:
        random.setstate(state)
    return {"correct": bool(strict.follow_all_instructions), "prompt_strict": bool(strict.follow_all_instructions),
            "prompt_loose": bool(loose.follow_all_instructions),
            "inst_strict": [bool(x) for x in strict.follow_instruction_list],
            "inst_loose": [bool(x) for x in loose.follow_instruction_list]}


def _bfcl_checker():
    from bfcl_eval.constants.enums import Language  # noqa: PLC0415
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING  # noqa: PLC0415
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: PLC0415
    from bfcl_eval.utils import is_empty_output, is_function_calling_format_output  # noqa: PLC0415

    if BFCL_CHECKER_MODEL not in MODEL_CONFIG_MAPPING:
        template = next(c for c in MODEL_CONFIG_MAPPING.values() if c.is_fc_model and c.underscore_to_dot)
        MODEL_CONFIG_MAPPING[BFCL_CHECKER_MODEL] = dataclasses.replace(
            template, model_name=BFCL_CHECKER_MODEL, display_name=BFCL_CHECKER_MODEL, is_fc_model=True,
            underscore_to_dot=True)
    return ast_checker, Language.PYTHON, is_empty_output, is_function_calling_format_output


def score_bfcl(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """BFCL's rules for a function-calling model's reply (bfcl_eval.eval_checker.eval_runner): a reply whose calls
    do not decode counts as no call; irrelevance is correct with no call; the AST categories need decoded calls
    that pass ``ast_checker``."""
    ast_checker, python, is_empty_output, is_fc_format = _bfcl_checker()
    g = item["gold"]
    calls = rec.get("tool_calls") or []
    offered = {f["name"].replace(".", "_") for f in g["function"]}       # names as sent (see convert_to_tool)
    unknown = sum(1 for c in calls if c.get("name") not in offered)
    decoded, decode_error = [], None
    try:
        for c in calls:
            decoded.append({c["name"]: json.loads(c["arguments"])})
    except (ValueError, TypeError) as exc:
        decode_error = f"{type(exc).__name__}: {exc}"
    n = {"n_calls": len(calls), "n_unknown_tool": unknown}
    if rec.get("truncated"):
        return {"correct": False, "error_type": "truncated", **n}
    if g["category"] == "irrelevance":
        has_call = bool(calls) and decode_error is None and not is_empty_output(decoded)
        return {"correct": not has_call, "error_type": "irrelevance:called_a_tool" if has_call else None, **n}
    if not calls:
        return {"correct": False, "error_type": "no_tool_call", **n}
    if decode_error:
        return {"correct": False, "error_type": "ast_decoder:decoder_failed", "error": decode_error, **n}
    if not is_fc_format(decoded):
        return {"correct": False, "error_type": "ast_decoder:decoder_wrong_output_format", **n}
    res = ast_checker(copy.deepcopy(g["function"]), decoded, copy.deepcopy(g["ground_truth"]), python,
                      g["category"], BFCL_CHECKER_MODEL)
    return {"correct": bool(res["valid"]), "error_type": None if res["valid"] else res.get("error_type"),
            "error": None if res["valid"] else res.get("error"), **n}


SCORERS = {"ifeval": score_ifeval, "mmlu": score_mmlu, "bfcl": score_bfcl}


def score_records(items: dict[str, dict[str, Any]], records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add a ``score`` dict to every ``ok`` record; other records pass through unscored."""
    out = []
    for r in records:
        r = dict(r)
        if r.get("status") == "ok":
            item = items.get(r["id"])
            if item is None:
                raise KeyError(f"record {r['id']} is not in the items file")
            r["score"] = SCORERS[r["bench"]](item, r)
        out.append(r)
    return out


# --------------------------------------------------------------------------- report
def _bootstrap_ratio(num: list[float], den: list[float], n_boot: int, seed: int) -> list[float | None]:
    """Percentile bootstrap 95% interval, over items, of ``sum(num) / sum(den)``."""
    num_a, den_a = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if num_a.size < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num_a.size, size=(n_boot, num_a.size))
    stats = num_a[idx].sum(axis=1) / den_a[idx].sum(axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return [float(lo), float(hi)]


def paired_ratio(nb: list[float], db: list[float], nf: list[float], df: list[float], n_boot: int, seed: int,
                 higher_is_better: bool = True) -> dict[str, Any]:
    """Paired comparison of one metric over the same items: per-item numerators and denominators of the base
    (``nb``, ``db``) and final model (``nf``, ``df``), each already averaged over seeds. The value is the pooled
    ratio ``sum(num) / sum(den)``; the difference ``final - base`` gets a bootstrap 95% interval over items (the
    same resampled items for both models). The verdict is ``better`` / ``worse`` when the interval excludes 0
    (in the metric's good direction), else ``no significant difference``."""
    if len(nb) != len(nf) or len(db) != len(df):
        raise ValueError("paired metric: the two models must have the same items")
    if any(abs(a - b) > 1e-9 for a, b in zip(db, df, strict=True)):
        raise ValueError("paired metric: per-item denominators differ between the models")
    diff_num = [a - b for a, b in zip(nf, nb, strict=True)]   # same denominator for both models (same items)
    d = {"base": sum(nb) / sum(db) if sum(db) else None, "final": sum(nf) / sum(df) if sum(df) else None,
         "base_ci95": _bootstrap_ratio(nb, db, n_boot, seed),
         "final_ci95": _bootstrap_ratio(nf, df, n_boot, seed)}
    d["diff"] = None if d["base"] is None else d["final"] - d["base"]
    d["diff_ci95"] = _bootstrap_ratio(diff_num, db, n_boot, seed)
    lo, hi = d["diff_ci95"]
    up, down = ("better", "worse") if higher_is_better else ("worse", "better")
    d["verdict"] = ("n/a" if lo is None else down if hi < 0 else up if lo > 0 else "no significant difference")
    return d


def _metric_values(bench: str, rec: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Per-record ``(numerator, denominator)`` of every metric of the benchmark; the first is the headline."""
    s = rec["score"]
    if bench == "ifeval":
        return {"prompt_strict": (float(s["prompt_strict"]), 1.0), "prompt_loose": (float(s["prompt_loose"]), 1.0),
                "inst_strict": (float(sum(s["inst_strict"])), float(len(s["inst_strict"]))),
                "inst_loose": (float(sum(s["inst_loose"])), float(len(s["inst_loose"])))}
    return {"accuracy": (float(s["correct"]), 1.0)}


HEADLINE = {"ifeval": "prompt_strict", "mmlu": "accuracy", "bfcl": "accuracy"}


def compare(scored: list[dict[str, Any]], base: str, final: str, n_boot: int = 10000,
            seed: int = 0) -> dict[str, Any]:
    """Paired comparison of ``final`` against ``base`` for every benchmark, effort and metric.

    Per item and model, each metric's numerator and denominator are averaged over the seeds that scored; items
    scored for both models enter the comparison. The difference is ``final - base`` of the pooled ratio, with a
    bootstrap 95% interval over items (the same resampled items for both models)."""
    by: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    status: dict[tuple, Counter] = defaultdict(Counter)
    for r in scored:
        status[(r["model"], r["bench"], r["effort"])][r["status"]] += 1
        if r["status"] == "ok":
            by[(r["bench"], r["effort"])][f"{r['model']}\0{r['id']}"].append(r)
    out: dict[str, Any] = {"base": base, "final": final, "n_boot": n_boot, "seed": seed, "results": {}}
    efforts = sorted({k[1] for k in by}, key=["low", "medium", "high"].index)
    for bench in BENCHES:
        for eff in efforts:
            recs = by.get((bench, eff))
            if not recs:
                continue
            ids = sorted({k.split("\0", 1)[1] for k in recs})
            both = [i for i in ids if f"{base}\0{i}" in recs and f"{final}\0{i}" in recs]
            res: dict[str, Any] = {"n_items": len(both),
                                   "dropped_items": {m: sum(1 for i in ids if f"{m}\0{i}" not in recs)
                                                     for m in (base, final)},
                                   "status": {m: dict(status[(m, bench, eff)]) for m in (base, final)},
                                   "metrics": {}, "per_model": {}}
            metric_names = list(_metric_values(bench, recs[f"{base}\0{both[0]}"][0]).keys()) if both else []
            for k, metric in enumerate(metric_names):
                vals = {}
                for m in (base, final):
                    nums, dens = [], []
                    for i in both:
                        mv = [_metric_values(bench, r)[metric] for r in recs[f"{m}\0{i}"]]
                        nums.append(float(np.mean([v[0] for v in mv])))
                        dens.append(float(np.mean([v[1] for v in mv])))
                    vals[m] = (nums, dens)
                d = paired_ratio(*vals[base], *vals[final], n_boot=n_boot, seed=seed)
                d["headline"] = k == 0
                res["metrics"][metric] = d
            for m in (base, final):
                rs = [r for i in both for r in recs[f"{m}\0{i}"]]
                res["per_model"][m] = {
                    "records": len(rs),
                    "reasoning_tokens_mean": float(np.mean([r["reasoning_tokens"] for r in rs])) if rs else None,
                    "final_tokens_mean": float(np.mean([r["final_tokens"] for r in rs])) if rs else None,
                    "truncation_rate": float(np.mean([bool(r.get("truncated")) for r in rs])) if rs else None,
                    "empty_reply_rate": float(np.mean([not (r.get("content") or "").strip() and not r.get("tool_calls")
                                                       for r in rs])) if rs else None,
                }
                if bench == "mmlu":
                    res["per_model"][m]["letter_extracted_rate"] = float(np.mean([r["score"]["extracted"]
                                                                                  for r in rs])) if rs else None
                groups = sorted({r["group"] for r in rs})
                if bench in ("bfcl", "ifeval"):
                    res["per_model"][m]["by_group"] = {
                        g: float(np.mean([r["score"]["correct"] for r in rs if r["group"] == g])) for g in groups}
                if bench == "bfcl":
                    res["per_model"][m]["error_types"] = dict(Counter(r["score"].get("error_type") or "ok"
                                                                      for r in rs).most_common())
                    # replies that call a tool the request did not offer (a malformed call header, usually)
                    res["per_model"][m]["unknown_tool_reply_rate"] = float(np.mean(
                        [r["score"].get("n_unknown_tool", 0) > 0 for r in rs])) if rs else None
                    steps = [r["steps"] for r in rs if "steps" in r]
                    res["per_model"][m]["multi_step_mean_steps"] = float(np.mean(steps)) if steps else None
            tok = {}
            for m in (base, final):
                tok[m] = [float(np.mean([r["reasoning_tokens"] for r in recs[f"{m}\0{i}"]])) for i in both]
            if both:
                diff_tok = [a - b for a, b in zip(tok[final], tok[base], strict=True)]
                res["reasoning_tokens_diff"] = {"value": float(np.mean(diff_tok)),
                                                "ci95": _bootstrap_ratio(diff_tok, [1.0] * len(both), n_boot, seed)}
            out["results"][f"{bench}/{eff}"] = res
    return out


def markdown(rep: dict[str, Any]) -> str:
    base, final = rep["base"], rep["final"]
    lines = [f"### General skills: {final} vs {base} (paired over items, bootstrap 95% CI)", "",
             "| benchmark / effort | metric | base | final | final - base [95% CI] | verdict | n items |",
             "|---|---|---|---|---|---|---|"]
    for key, res in rep["results"].items():
        for metric, d in res["metrics"].items():
            lo, hi = d["diff_ci95"]
            ci = "n/a" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]"
            name = f"**{metric}**" if d["headline"] else metric
            lines.append(f"| {key} | {name} | {d['base']:.3f} | {d['final']:.3f} | {d['diff']:+.3f} {ci} | "
                         f"{d['verdict']} | {res['n_items']} |")
    lines += ["", "| benchmark / effort | model | reasoning tokens | final tokens | truncated | empty reply |",
              "|---|---|---|---|---|---|"]
    for key, res in rep["results"].items():
        for m, d in res["per_model"].items():
            if d["records"]:
                lines.append(f"| {key} | {m} | {d['reasoning_tokens_mean']:.0f} | {d['final_tokens_mean']:.0f} | "
                             f"{d['truncation_rate']:.3f} | {d['empty_reply_rate']:.3f} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def add_run_args(r: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The ``run`` flags (shared with guard.tooleval run)."""
    r.add_argument("--items", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--efforts", default="low,medium,high")
    r.add_argument("--out", required=True, help="records JSONL (a .summary.json is written next to it)")
    r.add_argument("--server-url", default=None)
    r.add_argument("--limit-per-group", type=int, default=None,
                   help="first N items of each benchmark group (smoke runs)")
    r.add_argument("--max-tokens", type=int, default=32768)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--concurrency", type=int, default=64)
    r.add_argument("--timeout-s", type=float, default=1800.0)
    r.add_argument("--max-retries", type=int, default=5)
    r.add_argument("--backoff-base-s", type=float, default=1.0)
    r.add_argument("--time-budget-min", type=float, default=600.0)
    r.add_argument("--max-error-rate", type=float, default=0.05)
    r.add_argument("--tokenizer", default=None)
    r.add_argument("--allow-approx-tokens", action="store_true")
    return r


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="general-skills check (IFEval, MMLU-Redux-2.0, BFCL)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write the items file (scoring environment)")
    p.add_argument("--out", required=True)
    p.add_argument("--ifeval-file", default=None, help="local ifeval_input_data.jsonl (default: pinned Hub file)")
    p.add_argument("--mmlu-dir", default=None, help="local MMLU-Redux-2.0 snapshot (default: pinned Hub snapshot)")
    add_run_args(sub.add_parser("run", help="generate replies against an OpenAI-compatible server"))
    s = sub.add_parser("score", help="score records (scoring environment)")
    s.add_argument("--items", required=True)
    s.add_argument("--records", nargs="+", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("report", help="paired comparison of two models' scored records")
    c.add_argument("--scored", nargs="+", required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--final", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bootstrap", type=int, default=10000)
    return ap


def _read_jsonl(paths: Iterable[str]) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        m = prepare(args.out, args.ifeval_file, args.mmlu_dir)
        print(json.dumps({k: v for k, v in m.items() if k != "ids"}, indent=2))
        return 0
    if args.cmd == "run":
        return asyncio.run(_run_async(args))
    if args.cmd == "score":
        items = {it["id"]: it for it in load_items(args.items)}
        scored = score_records(items, _read_jsonl(args.records))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in scored:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        n = Counter((r["model"], r["bench"], r["effort"], r["status"]) for r in scored)
        for k, v in sorted(n.items()):
            print(*k, v, sep="\t")
        return 0
    rep = compare(_read_jsonl(args.scored), args.base, args.final, n_boot=args.bootstrap)
    Path(args.out).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = markdown(rep)
    Path(args.out).with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
