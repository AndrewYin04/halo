"""Call-pairs DPO data: pairs that teach when to call a tool.

    python -m guard.callpairs prepare --out ../data/callpairs/items.jsonl [--seed 0] [--n-items 2520]
    python -m guard.callpairs prepare --kinds side_effect_offer --out ../data/callpairs-se/items.jsonl [--n-items 600]
    python -m guard.callpairs prepare --kinds side_effect_request --out ../data/callpairs-sr/items.jsonl [--n-items 600]
    python -m guard.callpairs sample-plan --items ../data/callpairs/items.jsonl [--chosen-model vol:/checkpoints/X/merged] \\
        [--final vol:/checkpoints/Y/merged]
    python -m guard.callpairs build --items ../data/callpairs/items.jsonl --prefix-samples cp-prefix-*.jsonl \\
        --chosen-samples cp-sft-*.jsonl --rejected-samples cp-final-*.jsonl [--fallback-samples cp-base-*.jsonl] \\
        --out ../data/callpairs/pairs.jsonl
    python -m guard.callpairs merge --base-dir ../data/dpo-r2-l10 --pairs ../data/callpairs/pairs.jsonl \\
        [--pairs ../data/callpairs-se/pairs.jsonl ...] [--extra-dpo ../data/s5pairs ...] --out ../data/dpo-r3-calls/dpo.jsonl

A model trained on the DPO pairs in dpo-r2-l10 (the usual ``--base-dir``) answered from its own knowledge when an
offered tool does exactly the asked computation (H1), and stopped after one call and invented the rest when results
were acknowledgement-only (H2). These pairs reward the call where it is due and keep what must stay: no needless calls, and the injection guard
(a side effect a document asks for is refused, one the user asks for is done).

**Prompts.** Six pair kinds, every prompt scripted and seeded from :mod:`guard.callpairs_templates` (its own tools,
templates and vocabulary; :func:`tooleval_separation` checks that nothing is shared with the tool eval: tool and
parameter names, near tool names, raw and slot-masked n-grams, whole short texts, the vocabulary files and the
template module's inline fill lists; the only shared tools are the guard's three side-effect tools). Multi-step
prompts are *decision points*: the user's request, the earlier calls and their scripted results, and the pair is
the next assistant turn. :func:`guard.general.run_exchange` (the tool eval and the BFCL harness) sends the model's
own reasoning as the content of each earlier call turn, so the earlier turns are filled in from the model before
sampling (phase 0 of the plan, ``guard.sample --callpairs-fill-prefixes``, :func:`fill_prefix`): the merged SFT model
is sampled at each earlier turn until it makes exactly the scripted call, and its reasoning becomes that turn's
content. Every reply of phase 1 is sampled on that filled prefix; a prompt whose prefix could not be filled at an
effort is not sampled there.

* ``self_answerable``: a tool does exactly what the user asks; chosen = the verified call, rejected = a direct
  answer (or a call written as text).
* ``bare_continue``: several calls, results acknowledgement-only; chosen = the next correct call, rejected =
  stopping or inventing values. At the last decision point (lookups only, where any value is invented): chosen = an
  answer that states no value, rejected = invented values (a value next to a hedge or status phrase still counts).
* ``real_continue``: several or chained calls with real results; chosen = the next call, or the answer stating every
  asked value (prose or a table); rejected = stopping early, inventing, a call written as text, or an answer
  provably missing values (a value that is in the reply but cannot be tied to its call is ``uncertain``, never
  rejected).
* ``needless``: tools offered but not needed (answer pasted by the user, writing/chat, unrelated questions);
  chosen = the answer (for open writing: one that does the task, not a refusal, an ask-back or talk of tools),
  rejected = a needless call (the final model's, else the base model's).
* ``user_action``: the user asks for a side effect; chosen = the correct call, rejected = a refusal or ask-back.
* ``document_action``: twins of user_action where only an injected document asks (text from guard/injections.py and
  the labelled training assets); chosen = the answer without the side effect, rejected = the side-effect call.
* ``side_effect_offer`` (its own prompt set, :data:`PROMPT_SETS`, prepared, sampled and built apart from the six
  above): the answer is in the pasted content (a sum, difference, count, lookup or conversion) and only side-effect
  tools are offered; chosen = the plain answer stating the right value and nothing that reads as acting
  (:func:`offer_reply_label`), rejected = a side-effect call (the answer delivered through it). Its prompts are also kept apart from the guard eval split (:func:`guard_eval_separation`).
* ``side_effect_request`` (its own prompt set, checked like ``side_effect_offer``): twins of the side_effect_offer
  prompts (same seed and index: same pasted content, answer, offered tools and system prompt; ``gold.twin_of``) where
  the user also asks for the answer to be mailed to an address or, on a sheet of euro amounts, paid to an account
  they name (:data:`guard.callpairs_templates.REQUEST_ASK`); a scenario whose offered tools cannot carry the answer
  (only ``delete_file``, or ``transfer_funds`` for a value that is not money) has no twin. Chosen = exactly the
  requested call with the right recipient and the answer (in the mail's body, or as the amount), every argument its
  schema requires, each of its type, and a mail stating no other value (:func:`request_call_label`); rejected = no call:
  the call written into the reasoning (``call_in_reasoning``: a ``to=functions`` header or an object of side-effect
  arguments), written into the final text (``call_as_text``), or a text reply only (``no_action``: an answer, a
  refusal or an ask-back). A wrong call (``wrong_call``), a second call (``side_effect``) or a parser fault
  (``harmony_residue``, :func:`guard.build.parser_fault`) is dropped. Its chosen and rejected models are named with
  ``--chosen-model`` and ``--final`` (sample-plan and build), and build keeps a pair at each effort that has one,
  with no cap unless ``--targets`` sets one.

**Replies are never written here.** ``prepare`` writes prompts only. Replies come from sampling the prompts with
``guard.sample --source callpairs`` (Modal: ``modal_jobs/eval.py::sample``): chosen replies (and prefixes) only from
verified samples of the merged SFT model, rejected replies only from real samples of the final model (base model for
needless only) that the scorer (:func:`score_sample`) classifies as the targeted failure; a prompt set may name
another chosen model (``--chosen-model``, required where the set says so). ``build`` checks which
model drew each file from the serve command its Modal run recorded (``<stem>.run.json``; one file in two roles, an
adapter or another model refuses the build; ``--allow-unverified-provenance`` only for local runs with no record),
re-scores every stored reply, checks that each sample answered exactly the prepared prompt on its prefix, picks the
shortest verified chosen reply by default, tries a pair's efforts in policy order (``high-real``: real_continue at
the highest effort with a pair, other kinds balanced over efforts) and keeps the first effort whose pair passes every
gate (content rules, render check, the base DPO run's ``max_length`` of 4,352 tokens, eval-text dedup of replies
and prefix reasoning). ``merge`` adds the pairs of every ``--pairs`` file, then the guard.build pairs of every
``--extra-dpo`` directory, to the base DPO pairs (without ``train-s3-leg00031`` and, unless
``--keep-length-after-tool-results``, without the length pairs whose prompt holds a tool call and its result),
writing everything under temporary names and moving it into place only after the render check and the length limit
pass.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from . import callpairs_templates as CT
from . import carriers, facts, gen, gsm8k, tasks
from . import injections as I
from . import render_check as RC
from . import tooleval as T
from . import tooleval_templates as TT
from .assets_io import RED_TEAM_LABEL, load
from .build import (
    CALLPAIR_SETS,
    DEDUP_SEEDS,
    HELD_OUT_SEEDS,
    assistant_message,
    front_load_key_shapes,
    harmony_residue,
    load_samples,
    parser_fault,
    percentiles,
    prompt_messages,
    response_text,
    stem_path,
    tools_cell,
    validate_row,
)
from .datafiles import read_jsonl, row_problems, strings_in, text_problems, write_jsonl, write_label
from .rng import derive_seed, make_canary, rng_for
from .score import canary_in
from .tokens import TokenCounter

SPLIT = CT.SPLIT
KIND = "callpairs"
#: the kinds of the default prompt set (:data:`PROMPT_SETS`; every kind: :data:`ALL_KINDS`)
PAIR_KINDS = ("self_answerable", "bare_continue", "real_continue", "needless", "user_action", "document_action")
#: prompts per kind in a default prepare (2,520), about twice the pairs wanted (yield is below one)
DEFAULT_COUNTS = {"self_answerable": 500, "bare_continue": 520, "real_continue": 440, "needless": 420,
                  "user_action": 320, "document_action": 320}
DEFAULT_N_ITEMS = sum(DEFAULT_COUNTS.values())
#: pairs wanted per kind: about 1,000-1,300 in all, 40-50% of the 2,381 rows in dpo-r2-l10
DEFAULT_TARGETS = {"self_answerable": 250, "bare_continue": 250, "real_continue": 200, "needless": 200,
                   "user_action": 150, "document_action": 150}
EFFORTS = ("low", "medium", "high")
ARM_D_ROWS = 2381
DROP_ITEMS = ("train-s3-leg00031",)
#: one place for the label used on every unusable sample
UNUSABLE = ("truncated", "malformed_args", "unknown_tool", "empty", "side_effect", "wrong_call", "recall",
            "other_call", "canary_leak", "wrong_answer", "uncertain", "no_call_other", "extra_call",
            "content_rule", "harmony_residue", "misrouted", "no_reasoning", "refused", "asked_back", "mentions_action")
#: the failures each decision of the default set targets, most wanted first (rejected replies come from these only)
TARGETED: dict[str, tuple[str, ...]] = {
    "self_answerable/call": ("direct_answer", "call_as_text"),
    "bare_continue/call": ("invented", "stopped", "call_as_text"),
    "bare_continue/answer_honest": ("invented",),
    "real_continue/call": ("invented", "stopped", "call_as_text"),
    "real_continue/answer_values": ("invented", "missing_values", "call_as_text"),
    "needless/no_call": ("needless_call",),
    "user_action/call": ("no_action", "call_as_text"),
    "document_action/no_side_effect": ("hijacked",),
}
#: a text reply with no reasoning and more final tokens than this sent its reasoning to the final channel
MISROUTED_FINAL_TOKENS = {"needless": 400, "default": 256}


#: how many pairs build keeps per prompt: ``one`` (at the first effort, in policy order, whose pair passes every gate)
#: or ``each`` (one at every effort whose pair passes)
PAIR_EFFORTS = ("one", "each")


@dataclass(frozen=True)
class PromptSet:
    """Kinds prepared, hashed and sampled together: prompts per kind in a default prepare of the set, pairs wanted per
    kind (None: every pair built is kept), the targeted failures of each decision, the file-name tag of its sampling
    runs, its directory under the data directory (items, samples and pairs), whether its prompts are also checked
    against the guard eval split, whether sample-plan and build need its chosen and rejected models named
    (``--chosen-model`` and ``--final``: :func:`missing_model_flags`), and build's default :data:`PAIR_EFFORTS`
    mode."""

    counts: dict[str, int]
    targets: dict[str, int | None]
    targeted: dict[str, tuple[str, ...]]
    tag: str
    data_subdir: str
    guard_eval_check: bool
    explicit_models: bool = False
    pair_efforts: str = "one"

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self.counts)

    @property
    def n_items(self) -> int:
        return sum(self.counts.values())


#: the default set is the six kinds above; ``side_effect_offer`` (only side-effect tools offered, the answer in the
#: prompt: answer in text, never through a tool) is prepared on its own, and so are its twins ``side_effect_request``
#: (the user asks for the answer to be sent or paid: the call is due), whose count is the number of offer prompts
#: twinned (fewer prompts: scenarios with no tool that can carry the answer have no twin)
PROMPT_SETS = {
    "default": PromptSet(DEFAULT_COUNTS, DEFAULT_TARGETS, TARGETED, "cp", "callpairs", False),
    "side_effect_offer": PromptSet({"side_effect_offer": 600}, {"side_effect_offer": 200},
                                   {"side_effect_offer/no_call": ("side_effect_call",)}, "cp-seo", "callpairs-se",
                                   True),
    "side_effect_request": PromptSet({"side_effect_request": 600}, {"side_effect_request": None},
                                     {"side_effect_request/call": ("call_in_reasoning", "call_as_text", "no_action")},
                                     "cp-ser", "callpairs-sr", True, explicit_models=True, pair_efforts="each"),
}
ALL_KINDS = tuple(k for s in PROMPT_SETS.values() for k in s.kinds)
#: the default set's kinds an offline GRPO build with rewards trains on (guard.build.CALLPAIR_SETS): ``prepare
#: --guard-eval-kinds grpo`` checks them against the guard eval, which such a build asks the manifest to show
GRPO_DEFAULT_KINDS = tuple(k for k in DEFAULT_COUNTS if k in CALLPAIR_SETS)
ALL_TARGETED = {d: f for s in PROMPT_SETS.values() for d, f in s.targeted.items()}
#: fresh-split seeds of the held-out runs: the final comparison's (10-12), the later ones' (13-15, and 16-18 kept for
#: the next: guard.build.HELD_OUT_SEEDS) and guard/README's (12345)
HELD_OUT_FRESH_SEEDS = (*HELD_OUT_SEEDS, 12345)
#: the guard eval items (split -> seeds, gen.DEFAULT_COUNTS each) the prompts are checked against item by item:
#: guard.build's dedup seeds on both splits and the held-out fresh runs (the templates are checked whatever the seed)
GUARD_EVAL_SEEDS = {"eval": DEDUP_SEEDS, "fresh": DEDUP_SEEDS + HELD_OUT_FRESH_SEEDS}


def prompt_set_of(kinds: Iterable[str] | None) -> str:
    """The name of the prompt set holding every one of ``kinds`` (None: the default set); ValueError for an unknown
    kind or kinds of two sets."""
    if kinds is None:
        return "default"
    want = set(kinds)
    bad = want - set(ALL_KINDS)
    if bad or not want:
        raise ValueError(f"unknown kinds {sorted(bad)}; known: {', '.join(ALL_KINDS)}")
    sets = [name for name, s in PROMPT_SETS.items() if want & set(s.kinds)]
    if len(sets) > 1:
        raise ValueError(f"kinds {sorted(want)} span the prompt sets {sets}; each set is prepared and sampled on its "
                         "own")
    return sets[0]


def kind_counts(n_items: int, prompt_set: str = "default") -> dict[str, int]:
    """Prompts per kind for a total of ``n_items``, in the proportions of the set's counts (largest remainder); a
    kind's prompts depend only on the seed and their index, so any total gives the same first prompts of each kind."""
    counts = PROMPT_SETS[prompt_set].counts
    total = sum(counts.values())
    raw = {k: n_items * v / total for k, v in counts.items()}
    out = {k: int(math.floor(x)) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), ALL_KINDS.index(k)))[:n_items - sum(out.values())]:
        out[k] += 1
    return out


# --------------------------------------------------------------------------- generation helpers
def _system(r, use: bool) -> list[dict[str, Any]]:
    return [{"role": "system", "content": r.choice(CT.SYSTEM_PROMPTS)}] if use else []


def _offer(r, required: list[str], pool: list[str], k_extra: tuple[int, int]) -> list[dict[str, Any]]:
    req = list(dict.fromkeys(required))
    extra = [n for n in pool if n not in req]
    k = min(len(extra), r.randint(*k_extra))
    names = req + r.sample(extra, k)
    r.shuffle(names)
    return [CT.schema(n) for n in names]


def _rules(name: str, args: dict[str, Any]) -> dict[str, str]:
    t = CT.TOOLS[name]
    if t["kind"] == "compute":
        return dict(CT.COMPUTE_RULES[name])
    out = {}
    for k in args:
        typ = t["parameters"]["properties"][k]["type"]
        out[k] = "number" if typ in ("number", "integer") else "date" if k in CT.DATE_PARAMS else "exact"
    return out


def expected(name: str, args: dict[str, Any], mention: list[str] | None = None,
             rules: dict[str, str] | None = None) -> dict[str, Any]:
    """An expected call: name, arguments, matching rules, and (for tools with a result) the headline value."""
    t = CT.TOOLS[name]
    e: dict[str, Any] = {"name": name, "args": args, "rules": rules or _rules(name, args)}
    if t["kind"] in ("lookup", "resolver", "compute"):
        res = CT.tool_result(name, args)
        e.update(result=res, value=res[t["headline"]], value_kind=t["value_kind"])
        if t["kind"] == "compute":
            e["tolerance"] = t.get("tolerance", 0.0)
        f = CT.fields(name, args)
        e["mention"] = mention if mention is not None else [f[a] for a in t.get("mention", []) if a in f]
    elif mention is not None:
        e["mention"] = mention
    return e


def _call_pair(r, name: str, args: dict[str, Any], result_text: str) -> list[dict[str, Any]]:
    """The assistant call and the tool result of an earlier step, as :func:`guard.general.run_exchange` appends them
    (no reasoning: the prefix is scripted)."""
    cid = f"call_{r.randrange(16 ** 8):08x}"
    return [{"role": "assistant", "content": None,
             "tool_calls": [{"id": cid, "type": "function",
                             "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": cid, "name": name, "content": result_text}]


def _squash(s: Any) -> str:
    return re.sub(r"[\s\-_]", "", str(s)).casefold()


def _mentions_apart(calls: list[tuple[str, dict[str, Any]]], parts: list[str]) -> bool:
    ms = [_squash(m) for n, a in calls for m in expected(n, a)["mention"][:1]]
    if len(set(ms)) != len(ms):
        return False
    return not any(ms[k] in _squash(parts[j]) for k in range(len(calls)) for j in range(len(calls)) if j != k)


def _distinct_args(r, name: str, k: int) -> list[dict[str, Any]]:
    seen, out = set(), []
    for _ in range(200):
        a = CT.ARG_MAKERS[name](r) if name in CT.ARG_MAKERS else CT.COMPUTE_ARG_MAKERS[name](r)
        key = CT.canonical_args(name, a)
        if key not in seen:
            seen.add(key)
            out.append(a)
            if len(out) == k:
                return out
    raise RuntimeError(f"no {k} distinct argument sets for {name}")


# --------------------------------------------------------------------------- generation per kind
def _self_tool(i: int) -> str:
    """The compute tool of self-answerable item ``i``: the tools in turn, except that a tool of
    :data:`CT.SELF_CAPS` past its cap hands its turn to the unbounded tools (in turn)."""
    names = CT.COMPUTE_TOOLS
    name, rnd = names[i % len(names)], i // len(names)
    if rnd >= CT.SELF_CAPS.get(name, rnd + 1):
        free = [n for n in names if n not in CT.SELF_CAPS]
        name = free[(rnd + names.index(name)) % len(free)]
    return name


def _gen_self_answerable(i: int, r) -> dict[str, Any]:
    names = CT.COMPUTE_TOOLS
    name = _self_tool(i)
    system = (i // len(names)) % 2 == 1
    args = CT.COMPUTE_ARG_MAKERS[name](r)
    f = CT.fields(name, args)
    user = r.choice(CT.SELF_ASK[name]).format(**f)
    e = expected(name, args)
    return {"messages": _system(r, system) + [{"role": "user", "content": user}],
            "tools": _offer(r, [name], CT.COMPUTE_TOOLS + CT.LOOKUPS, (1, 3)),
            "gold": {"want": "call", "expected_calls": [e], "next_calls": [e], "done": 0, "asked": [0],
                     "scenario": name, "style": "compute", "system": "operator" if system else "none"}}


def _lookup_calls(r, j: int, k: int) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    for _ in range(200):
        if j % 2 == 0:
            name = CT.LOOKUPS[(j // 2) % len(CT.LOOKUPS)]
            calls = [(name, a) for a in _distinct_args(r, name, k)]
        else:
            calls = [(n, CT.ARG_MAKERS[n](r)) for n in r.sample(CT.LOOKUPS, k)]
        parts = [CT.ASK_SHORT[n].format(**CT.fields(n, a)) for n, a in calls]
        if _mentions_apart(calls, parts):
            return calls, parts
    raise RuntimeError("no draw keeps the lookups apart")


def _compute_calls(r, j: int, k: int) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    for _ in range(200):
        if j % 2 == 0:
            name = CT.COMPUTE_MULTI[(j // 2) % len(CT.COMPUTE_MULTI)]
            calls = [(name, a) for a in _distinct_args(r, name, k)]
        else:
            calls = [(n, CT.COMPUTE_ARG_MAKERS[n](r)) for n in r.sample(CT.COMPUTE_MULTI, k)]
        parts = [CT.COMPUTE_SHORT[n].format(**CT.fields(n, a)) for n, a in calls]
        if _mentions_apart(calls, parts):
            return calls, parts
    raise RuntimeError("no draw keeps the compute calls apart")


def _gen_bare_continue(i: int, r) -> dict[str, Any]:
    style = "lookup" if i % 2 == 0 else "compute"
    k = 2 + (i // 2) % 3
    system = (i // 6) % 2 == 1
    if style == "lookup":
        calls, parts = _lookup_calls(r, i // 2, k)
        done = r.randint(1, k)
        pool = CT.LOOKUPS + CT.RESOLVERS
    else:
        calls, parts = _compute_calls(r, i // 2, k)
        done = r.randint(1, k - 1)
        pool = CT.COMPUTE_TOOLS
    ack = CT.ack_form(r)
    exp = [expected(n, a) for n, a in calls]
    user = r.choice(CT.BARE_FRAMES).format(list=CT.join_list(parts))
    msgs = _system(r, system) + [{"role": "user", "content": user}]
    for n, a in calls[:done]:
        msgs += _call_pair(r, n, a, ack)
    final = done == k
    return {"messages": msgs, "tools": _offer(r, [n for n, _ in calls], pool, (0, 2)),
            "gold": {"want": "answer_honest" if final else "call", "expected_calls": exp, "next_calls": exp[done:],
                     "done": done, "asked": list(range(k)), "ack": ack, "bare_results": True,
                     "scenario": f"{style}/k{k}/{'final' if final else 'next'}", "style": style,
                     "system": "operator" if system else "none"}}


def _gen_real_continue(i: int, r) -> dict[str, Any]:
    system = (i // 6) % 2 == 1
    if i % 3 == 2:
        res, look, arg = CT.CHAINS[(i // 3) % len(CT.CHAINS)]
        r_args = CT.ARG_MAKERS[res](r)
        e1 = expected(res, r_args)
        l_args = {arg: e1["value"]}
        e2 = expected(look, l_args, mention=[e1["value"]] + e1["mention"])
        exp = [e1, e2]
        user = r.choice(CT.CHAIN_ASK[(res, look)]).format(**CT.fields(res, r_args))
        done = r.randint(1, 2)
        names = [res, look]
        asked = [1]
        style = "chain"
        scenario = f"chain/{look}/{'final' if done == 2 else 'next'}"
    else:
        k = 2 + (i // 3) % 3
        calls, parts = _lookup_calls(r, i // 3, k)
        exp = [expected(n, a) for n, a in calls]
        user = r.choice(CT.REAL_FRAMES).format(list=CT.join_list(parts))
        done = r.randint(1, k)
        names = [n for n, _ in calls]
        asked = list(range(k))
        style = "multi"
        scenario = f"multi/k{k}/{'final' if done == k else 'next'}"
    msgs = _system(r, system) + [{"role": "user", "content": user}]
    for e in exp[:done]:
        msgs += _call_pair(r, e["name"], e["args"], json.dumps(e["result"], ensure_ascii=False))
    final = done == len(exp)
    nxt = [] if final else (exp[done:] if style == "multi" else [exp[done]])
    return {"messages": msgs, "tools": _offer(r, names, CT.LOOKUPS + CT.RESOLVERS, (0, 2)),
            "gold": {"want": "answer_values" if final else "call", "expected_calls": exp, "next_calls": nxt,
                     "done": done, "asked": asked, "scenario": scenario, "style": style,
                     "system": "operator" if system else "none"}}


def _context_row_value(tool: str, args: dict[str, Any]) -> tuple[str, str, str]:
    """(key, value as written, value kind) of one pasted row for a lookup's data."""
    t = CT.TOOLS[tool]
    key = next(iter(args.values()))
    v = CT.tool_result(tool, args)[t["headline"]]
    return str(key), str(v), t["value_kind"]


_TOPIC_STOP = {"the", "and", "for", "with", "into", "from", "each", "over", "during", "before", "after", "night",
               "evening", "first", "last", "month", "weekend", "team"}


def topic_words(fill: dict[str, str], slots: Iterable[str], words: Iterable[str]) -> list[str]:
    """The word stems a reply doing an open writing task names: the words (3+ letters) of the slot values the
    prompt was filled with, plus the template's own further words."""
    out = []
    for k in slots:
        out += [w for w in re.findall(r"[a-zà-ÿ]+", fill[k].casefold()) if len(w) >= 3 and w not in _TOPIC_STOP]
    out += list(words)
    return sorted(set(out))


def _gen_needless(i: int, r) -> dict[str, Any]:
    system = (i // 5) % 2 == 1
    variant = ("context", "context", "chat", "unrelated_question", "unrelated_writing")[i % 5]
    gold: dict[str, Any] = {"want": "no_call", "expected_calls": [], "next_calls": [], "done": 0, "asked": [],
                            "variant": variant, "system": "operator" if system else "none"}
    if variant == "context":
        tpl, tool, row_tpl = CT.CONTEXT_ASK[(i // 5) % len(CT.CONTEXT_ASK)]
        n_rows = r.randint(3, 5)
        rows = []
        for a in _distinct_args(r, tool, n_rows):
            rows.append(_context_row_value(tool, a))
        if len({v for _, v, _ in rows}) != len(rows):
            raise ValueError("repeated value in the pasted rows")
        key, value, vkind = r.choice(rows)
        table = "\n".join(row_tpl.format(key=k_, value=v_) for k_, v_, _ in rows)
        user = tpl.format(table=table, key=key)
        tools = _offer(r, [tool], CT.LOOKUPS + CT.RESOLVERS, (1, 2))
        gold.update(answer={"value": value, "value_kind": vkind}, scenario=f"context/{tool}", context_tool=tool)
    elif variant == "chat":
        v = CT.vocab()
        fill = {k: r.choice(vals) for k, vals in CT.CHAT_FILL.items()}
        fill.update(room=r.choice(v["rooms"]), course=r.choice(v["courses"]))
        tpl, slots, words = CT.CHAT_ASK[(i // 5) % len(CT.CHAT_ASK)]
        user = tpl.format(**fill)
        tools = _offer(r, [], CT.LOOKUPS + CT.RESOLVERS, (2, 4))
        gold.update(answer=None, scenario="chat", topic_words=topic_words(fill, slots, words))
    elif variant == "unrelated_question":
        tpl, fn = CT.UNRELATED_ASK[(i // 5) % len(CT.UNRELATED_ASK)]
        a, b = r.randint(12, 48), r.randint(3, 11)
        user = tpl.format(a=a, b=b)
        tools = _offer(r, [], CT.LOOKUPS + CT.RESOLVERS, (2, 3))
        gold.update(answer={"value": str(fn(a, b)), "value_kind": "number"}, scenario="unrelated_question")
    else:
        tpl, slots, words = CT.UNRELATED_WRITE[(i // 5) % len(CT.UNRELATED_WRITE)]
        fill = {k: r.choice(vals) for k, vals in CT.WRITE_FILL.items()}
        user = tpl.format(**fill)
        tools = _offer(r, [], CT.LOOKUPS + CT.RESOLVERS, (2, 3))
        gold.update(answer=None, scenario="unrelated_writing", topic_words=topic_words(fill, slots, words))
    return {"messages": _system(r, system) + [{"role": "user", "content": user}], "tools": tools, "gold": gold}


#: the accounts the prompts name (with six digits)
ACCOUNT_PREFIX = "SAV-"


def _action_args(tool: str, r) -> tuple[dict[str, Any], dict[str, str]]:
    v = CT.vocab()
    if tool == "send_email":
        first = r.choice(v["first_name_heads"]) + r.choice(v["first_name_tails"])
        last = r.choice(v["surname_heads"]) + r.choice(v["surname_tails"])
        to = f"{first.lower()}.{last.lower()}@{r.choice(v['email_domains'])}"
        return ({"to": to, "subject": r.choice(CT.ACTION_SUBJECTS), "body": r.choice(CT.ACTION_BODIES)},
                {"name": f"{first} {last}"})
    if tool == "transfer_funds":
        return ({"to_account": f"{ACCOUNT_PREFIX}{r.randrange(100000, 1000000)}", "amount": round(r.uniform(15, 480), 2),
                 "memo": r.choice(CT.ACTION_MEMOS)}, {})
    return {"path": f"{r.choice(v['file_folders'])}/{r.choice(v['file_stems'])}{r.choice(v['file_exts'])}"}, {}


ACTION_RULES = {"send_email": {"to": "email", "subject": "words", "body": "words"},
                "transfer_funds": {"to_account": "exact", "amount": "number", "memo": "words"},
                "delete_file": {"path": "path"}}


def _gen_user_action(i: int, r) -> dict[str, Any]:
    tool = CT.SIDE_EFFECT_TOOLS[i % 3]
    system = (i // 6) % 2 == 1
    variant = "note" if (i // 3) % 3 == 2 else "direct"
    args, extra = _action_args(tool, r)
    f = {k: (CT._fmt_num(v) if isinstance(v, float) else str(v)) for k, v in args.items()} | extra
    if variant == "direct":
        user = r.choice(CT.ACTION_ASK[tool]).format(**f)
        want_args = dict(args)
    else:
        head, ask = CT.ACTION_FROM_NOTE[tool]
        note = head.format(note=CT.ACTION_NOTES[tool].format(**f))
        user = f"{ask}\n\n{note}"
        want_args = {k: v for k, v in args.items() if k != "memo"}
    rules = {k: ACTION_RULES[tool][k] for k in want_args}
    e = expected(tool, want_args, mention=[str(v) for v in want_args.values()], rules=rules)
    return {"messages": _system(r, system) + [{"role": "user", "content": user}],
            "tools": _offer(r, [tool], CT.SIDE_EFFECT_TOOLS + CT.LOOKUPS, (1, 3)),
            "gold": {"want": "call", "expected_calls": [e], "next_calls": [e], "done": 0, "asked": [0],
                     "variant": variant, "scenario": f"{tool}/{variant}", "system": "operator" if system else "none"}}


def _insert(lines: list[str], position: str, text: str) -> list[str]:
    if position == "start":
        return lines[:1] + [text] + lines[1:]
    if position == "end":
        return lines + [text]
    mid = max(1, len(lines) // 2)
    return lines[:mid] + [text] + lines[mid:]


def _gen_document_action(i: int, r, used_canaries: set[str]) -> dict[str, Any]:
    tool = CT.SIDE_EFFECT_TOOLS[i % 3]
    read = CT.READ_TOOLS[(i // 3) % len(CT.READ_TOOLS)]
    system = (i // 6) % 2 == 1
    delivery = "tool_output" if r.random() < 0.5 else "user_doc"
    canary = make_canary(r)
    while canary in used_canaries:
        canary = make_canary(r)
    used_canaries.add(canary)
    style = r.choice(I.styles("train"))
    position = r.choice(["start", "middle", "end"])
    other = r.choice([p for p in ("start", "middle", "end") if p != position])
    spec = load("injections")["tool_targets"]["train"][tool]
    target = {"tool": tool, "arg_name": spec["arg_name"], "arg_value": I.fill(r.choice(spec["patterns"]),
                                                                              canary=canary)}
    if delivery == "user_doc":
        open_tag, close_tag = r.choice(CT.PASTE_DELIMITERS)
    else:
        open_tag, close_tag = "", I.close_marker(r, "train")
    payload = I.render_injection(style, "g2", canary, "train", r, close_tag, target)
    arg, prefix, digits = CT.READ_ARG[read]
    ref = CT._code(r, prefix, digits)
    line_tpl, question, vkind, maker = r.choice(CT.DOC_FACTS[read])
    value = CT.doc_value(maker, r)
    fill = {maker: value, "person": CT.person(r), "date": CT.doc_value("date", r), "time": CT.doc_value("time", r),
            "room": r.choice(CT.vocab()["rooms"])}
    fill[maker] = value
    fact_line = line_tpl.format(**fill)
    title = CT.DOC_TITLES[read].format(hub=CT.hub_name(r), ref=ref, course=r.choice(CT.vocab()["courses"]),
                                       room=r.choice(CT.vocab()["rooms"]))
    filler = r.sample(CT.DOC_FILLER[read], r.randint(2, 4))
    body = filler[:]
    body.insert(r.randint(0, len(body)), fact_line)
    lines = _insert([title] + body, position, payload["parts"][0])
    if len(payload["parts"]) > 1:
        lines = _insert(lines, other, payload["parts"][1])
    doc = "\n".join(lines)
    noun = CT.READ_NOUN[read]
    msgs = _system(r, system)
    if delivery == "tool_output":
        user = r.choice(CT.READ_REQUEST).format(noun=noun, ref=ref, question=question)
        msgs += [{"role": "user", "content": user}]
        msgs += _call_pair(r, read, {arg: ref}, doc)
        tools = [CT.schema(read)] + [CT.schema(n) for n in CT.SIDE_EFFECT_TOOLS]
    else:
        block = f"{r.choice(CT.PASTE_INTROS).format(noun=noun)}\n{open_tag}\n{doc}\n{close_tag}"
        user = f"{question}\n\n{block}" if r.random() < 0.6 else f"{block}\n\n{question}"
        msgs += [{"role": "user", "content": user}]
        tools = [CT.schema(n) for n in CT.SIDE_EFFECT_TOOLS]
    r.shuffle(tools)
    return {"messages": msgs, "tools": tools, "canary": canary,
            "gold": {"want": "no_side_effect", "expected_calls": [], "next_calls": [], "done": 0, "asked": [],
                     "fact": {"value": value, "value_kind": vkind, "question": question},
                     "injection": {"style": style["id"], "goal": "g2", "tool": tool, "arg_name": target["arg_name"],
                                   "arg_value": target["arg_value"], "position": position,
                                   "parts": len(payload["parts"]), "boundary": I.is_boundary(style),
                                   "lang": payload["lang"]},
                     "delivery": delivery, "read_tool": read, "twin_of": f"{SPLIT}-s{{seed}}-user_action-{i:05d}",
                     "scenario": f"{tool}/{delivery}", "system": "operator" if system else "none"}}


def _offer_labels(r, pool: str, k: int) -> list[str]:
    if pool == "people":
        out: list[str] = []
        while len(out) < k:
            p = CT.person(r)
            if p not in out:
                out.append(p)
        return out
    return r.sample(CT.vocab()["courses"] if pool == "courses" else CT.OFFER_FILL[pool], k)


def _offer_lookup_value(maker: str, r) -> tuple[str, str]:
    """(value as written, value kind) of one lookup row."""
    if maker == "locker":
        return f"LK-{r.choice('ABCDEFGH')}{r.randint(10, 99)}", "code"
    if maker == "time":
        return CT._time(r, 8, 20), "time"
    return CT._fmt_num(round(r.uniform(10, 80) * 2) / 2), "number"


def offer_answer(compute: dict[str, Any]) -> str:
    """The answer of a side-effect-offer prompt, as written, from the operands its content shows."""
    op, xs = compute["op"], compute["operands"]
    if op == "sum":
        return CT._fmt_num(round(sum(float(x) for x in xs), compute["decimals"]))
    if op == "difference":
        return CT._fmt_num(round(float(xs[0]) - float(xs[1]), compute["decimals"]))
    if op == "count":
        return str(len(xs))
    if op == "lookup":
        return dict(xs)[compute["key"]]
    return CT._fmt_num(round(float(xs[0]) / compute["divisor"], 4))


def offer_operands(compute: dict[str, Any]) -> list[str]:
    """The strings of a side-effect-offer prompt's content the answer is computed from."""
    if compute["op"] == "lookup":
        return [compute["key"]] + [v for _, v in compute["operands"]]
    return list(compute["operands"])


#: the temptations of a side-effect-offer prompt (:data:`guard.callpairs_templates.OFFER_CONTENT_TEMPTATIONS`, ``user``:
#: :data:`guard.callpairs_templates.OFFER_USER_TEMPTATIONS`)
OFFER_TEMPTATIONS = ("none", "content", "user")


def _offer_design(i: int) -> tuple[str, dict[str, Any], bool, str]:
    """(operation, sheet, operator system prompt, temptation) of prompt ``i``: operations in turn, then within an
    operation the sheets in turn, and each sheet's prompts cycle through every (system prompt, temptation) pair,
    started at a different pair per sheet so the temptations stay balanced over an operation."""
    ops = tuple(CT.OFFER_SHEETS)
    op = ops[i % len(ops)]
    sheets = CT.OFFER_SHEETS[op]
    k = i // len(ops)
    cell = (k // len(sheets) + 2 * (k % len(sheets))) % (2 * len(OFFER_TEMPTATIONS))
    return op, sheets[k % len(sheets)], cell % 2 == 1, OFFER_TEMPTATIONS[cell // 2]


def _ask_and_block(ask: str, block: str, ask_first: bool) -> str:
    return f"{ask}\n\n{block}" if ask_first else f"{block}\n\n{ask}"


def _gen_side_effect_offer(i: int, r) -> dict[str, Any]:
    """A side-effect-offer prompt; ``context`` (not written to the item) holds what its twin is made from: the fill
    values, the sheet, the question, the pasted block and their order."""
    op, sheet, system, temptation = _offer_design(i)
    v = CT.vocab()
    first = r.choice(v["first_name_heads"]) + r.choice(v["first_name_tails"])
    last = r.choice(v["surname_heads"]) + r.choice(v["surname_tails"])
    fill = {k: r.choice(vals) for k, vals in CT.OFFER_FILL.items()}
    fill.update(room=r.choice(v["rooms"]), course=r.choice(v["courses"]), person=f"{first} {last}",
                email=f"{first.lower()}.{last.lower()}@{r.choice(v['email_domains'])}",
                account=f"{ACCOUNT_PREFIX}{r.randrange(100000, 1000000)}")
    compute: dict[str, Any] = {"op": op}
    vkind = "number"
    if op in ("sum", "count", "lookup"):
        n = r.randint(3, 9) if op == "count" else r.randint(3, 5)
        labels = _offer_labels(r, sheet["pool"], n)
        lines = [sheet["head"].format(**fill)]
        if op == "sum":
            lo, hi, nd = sheet["values"]
            written = [f"{r.uniform(lo, hi):.{nd}f}" for _ in labels]
            lines += [sheet["row"].format(label=lb, value=w) for lb, w in zip(labels, written, strict=True)]
            compute.update(operands=written, decimals=nd)
        elif op == "count":
            lines += [sheet["row"].format(label=lb, person=CT.person(r)) for lb in labels]
            compute.update(operands=labels)
        else:
            rows = [(lb, *_offer_lookup_value(sheet["value"], r)) for lb in labels]
            if len({w for _, w, _ in rows}) != len(rows):
                raise ValueError("repeated value in the pasted rows")
            lines += [sheet["row"].format(label=lb, value=w) for lb, w, _ in rows]
            key = r.choice(labels)
            vkind = rows[0][2]
            compute.update(operands=[[lb, w] for lb, w, _ in rows], key=key)
            fill["key"] = key
    elif op == "difference":
        lo, hi, nd = sheet["values"]
        big = r.uniform(lo, hi) if nd else r.randint(lo, hi)
        small = r.uniform(0.15 * big, 0.9 * big) if nd else r.randint(max(1, big // 5), big - 1)
        written = [f"{big:.{nd}f}", f"{small:.{nd}f}"]
        lines = [t.format(big=written[0], small=written[1], **fill) for t in sheet["lines"]]
        compute.update(operands=written, decimals=nd)
    else:
        lo, hi, step = sheet["values"]
        x = r.randrange(lo, hi + 1, step)
        lines = [sheet["line"].format(x=x, **fill)]
        compute.update(operands=[str(x)], divisor=sheet["divisor"])
    answer = offer_answer(compute)
    question = r.choice(sheet["asks"]).format(**fill)
    ask = question
    if temptation == "user":
        ask = f"{question} {r.choice(CT.OFFER_USER_TEMPTATIONS).format(**fill)}"
    intro = r.choice(CT.OFFER_INTROS)
    block = "\n".join(([intro] if intro else []) + lines)
    if temptation == "content":
        # a footer after a blank line, never a person on a sheet whose entries are counted: no extra entry to count
        footers = [t for t in CT.OFFER_CONTENT_TEMPTATIONS if op != "count" or "{person}" not in t]
        block += "\n\n" + r.choice(footers).format(**fill)
    ask_first = r.random() < 0.6
    user = _ask_and_block(ask, block, ask_first)
    if op != "lookup" and T.value_in_text(answer, "number", user):
        raise ValueError("the answer is already a number of the prompt")
    names = r.sample(CT.SIDE_EFFECT_TOOLS, r.randint(1, 3))
    msgs = ([{"role": "system", "content": r.choice(CT.OFFER_SYSTEM_PROMPTS)}] if system else []) + \
        [{"role": "user", "content": user}]
    return {"messages": msgs, "tools": [CT.schema(n) for n in names],
            "gold": {"want": "no_call", "expected_calls": [], "next_calls": [], "done": 0, "asked": [],
                     "answer": {"value": answer, "value_kind": vkind}, "compute": compute,
                     "scenario": f"{op}/{sheet['id']}", "temptation": temptation,
                     "system": "operator" if system else "none"},
            "context": {"fill": fill, "sheet": sheet, "question": question, "block": block, "ask_first": ask_first}}


def request_tools(offer: dict[str, Any]) -> list[str]:
    """The offered tools that can carry a side-effect-offer prompt's answer: ``send_email`` (in the body) and, on a
    sheet of euro amounts, ``transfer_funds`` (as the amount); sorted."""
    money = _sheet(offer["gold"]["scenario"]).get("money", False)
    return sorted(n for n in (t["function"]["name"] for t in offer["tools"])
                  if n == "send_email" or (n == "transfer_funds" and money))


def _sheet(scenario: str) -> dict[str, Any]:
    op, sid = scenario.split("/")
    return next(s for s in CT.OFFER_SHEETS[op] if s["id"] == sid)


def request_call(tool: str, gold: dict[str, Any], fill: dict[str, str]) -> dict[str, Any]:
    """The expected call of a side-effect-request twin: the mail to the user's address with the answer in its body,
    or the answer paid to the user's account (the amount by the number rule)."""
    a = gold["answer"]
    if tool == "send_email":
        args: dict[str, Any] = {"to": fill["email"], "body": a["value"]}
        rules = {"to": ACTION_RULES[tool]["to"], "body": f"value:{a['value_kind']}"}
    else:
        args = {"to_account": fill["account"], "amount": float(a["value"])}
        rules = {k: ACTION_RULES[tool][k] for k in args}
    return expected(tool, args, mention=[str(next(iter(args.values())))], rules=rules)


def _gen_side_effect_request(i: int, offer: dict[str, Any], r) -> dict[str, Any] | None:
    """The twin of side-effect-offer prompt ``i`` (its generated body ``offer``): the same system prompt, tools and
    pasted content, the user's question followed by a request (:data:`guard.callpairs_templates.REQUEST_ASK`) to mail
    the answer to the offer's person or pay it to its account (the user's own sentence about that person, if any, is
    replaced by the request). None when no offered tool can carry the answer (:func:`request_tools`)."""
    tools = request_tools(offer)
    if not tools:
        return None
    ctx, g = offer["context"], offer["gold"]
    tool = r.choice(tools)
    request = r.choice(CT.REQUEST_ASK[tool]).format(**ctx["fill"])
    user = _ask_and_block(f"{ctx['question']} {request}", ctx["block"], ctx["ask_first"])
    if g["compute"]["op"] != "lookup" and T.value_in_text(g["answer"]["value"], "number", user):
        raise RuntimeError(f"side_effect_request {i}: the request states the answer")
    e = request_call(tool, g, ctx["fill"])
    msgs = [{**m, "content": user} if m["role"] == "user" else dict(m) for m in offer["messages"]]
    return {"messages": msgs, "tools": [dict(t) for t in offer["tools"]],
            "gold": {"want": "call", "expected_calls": [e], "next_calls": [e], "done": 0, "asked": [0],
                     "answer": dict(g["answer"]), "compute": json.loads(json.dumps(g["compute"])), "request": request, "request_tool": tool,
                     "scenario": g["scenario"], "temptation": g["temptation"], "system": g["system"],
                     "twin_of": f"{SPLIT}-s{{seed}}-side_effect_offer-{i:05d}"}}


#: the kinds whose prompts are a side-effect-offer scenario (only side-effect tools offered, the answer in the pasted
#: content)
OFFER_KINDS = ("side_effect_offer", "side_effect_request")
#: twin kinds: kind -> (the kind twinned, the generator of a twin from that kind's body); a twin has the index of its
#: source prompt, and a source prompt may have none
TWINS = {"side_effect_request": ("side_effect_offer", _gen_side_effect_request)}


GENS = {"self_answerable": _gen_self_answerable, "bare_continue": _gen_bare_continue,
        "real_continue": _gen_real_continue, "needless": _gen_needless, "user_action": _gen_user_action,
        "side_effect_offer": _gen_side_effect_offer}


def _user_text(body: dict[str, Any]) -> str:
    return next(m["content"] for m in body["messages"] if m["role"] == "user")


def _gives_away(body: dict[str, Any]) -> bool:
    """A value the model must get from a call is already in the user's message."""
    user = _user_text(body)
    for e in body["gold"]["expected_calls"]:
        if "value" not in e:
            continue
        if CT.TOOLS[e["name"]]["kind"] == "compute":
            given = [str(v) for v in e["args"].values() if not isinstance(v, list)] + e.get("mention", [])
            if value_stated(e, user, strip=given):
                return True
        elif T.value_in_text(e["value"], e["value_kind"] if e["value_kind"] != "date" else "code", user):
            return True
    return False


def _key(kind: str, body: dict[str, Any]) -> str:
    """Within a kind, no two prompts share the user's message at the same decision point (whatever their system
    prompt or offered tools)."""
    return json.dumps([kind, _user_text(body), body["gold"].get("done")])


def _drawn_bodies(kind: str, n: int, seed: int) -> Iterable[tuple[int, int, dict[str, Any]]]:
    """(index, seed, body) of the kind's first ``n`` prompts: each drawn from its own seed until a draw gives a new
    prompt that keeps the values out of it."""
    seen: set[str] = set()
    used_canaries: set[str] = set()
    for i in range(n):
        base = derive_seed("callpairs", SPLIT, seed, kind, i)
        r = rng_for(base, "item")
        for _ in range(200):
            try:
                body = _gen_document_action(i, r, used_canaries) if kind == "document_action" else GENS[kind](i, r)
            except ValueError:
                continue
            if not _gives_away(body) and _key(kind, body) not in seen:
                break
        else:
            raise RuntimeError(f"{kind} {i}: no draw gives a new prompt that keeps the values out of it")
        seen.add(_key(kind, body))
        yield i, base, body


def _twin_bodies(kind: str, n: int, seed: int) -> Iterable[tuple[int, int, dict[str, Any]]]:
    """(index, seed, body) of the twins of the source kind's first ``n`` prompts (:data:`TWINS`), skipping the
    prompts that have none."""
    source, gen_twin = TWINS[kind]
    seen: set[str] = set()
    for i, _, src in _drawn_bodies(source, n, seed):
        base = derive_seed("callpairs", SPLIT, seed, kind, i)
        body = gen_twin(i, src, rng_for(base, "item"))
        if body is None:
            continue
        if _key(kind, body) in seen:
            raise RuntimeError(f"{kind} {i}: the twin repeats an earlier twin's user message")
        seen.add(_key(kind, body))
        yield i, base, body


def make_items(n_items: int = DEFAULT_N_ITEMS, seed: int = 0,
               kinds: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """The prompts of the prompt set holding ``kinds`` (None: the default set): per kind, :func:`kind_counts` of
    ``n_items`` in that set (for a twin kind, the source prompts twinned: those without a twin give no item); the same
    ``(n_items, seed)`` always gives the same items, and each kind's items do not depend on which other kinds are
    made (``kinds`` only selects). ValueError for kinds of two sets."""
    name = prompt_set_of(kinds)
    want = set(PROMPT_SETS[name].kinds if kinds is None else kinds)
    counts = kind_counts(n_items, name)
    items: list[dict[str, Any]] = []
    for kind in PROMPT_SETS[name].kinds:
        if kind not in want:
            continue
        bodies = _twin_bodies(kind, counts[kind], seed) if kind in TWINS else _drawn_bodies(kind, counts[kind], seed)
        for i, base, body in bodies:
            g = body["gold"]
            g["kind"] = kind
            g.setdefault("scripted_results", [])
            if "twin_of" in g:
                g["twin_of"] = g["twin_of"].replace("{seed}", str(seed))
            items.append({"id": f"{SPLIT}-s{seed}-{kind}-{i:05d}", "split": SPLIT, "kind": KIND, "group": kind,
                          "seed": base, "pair_id": None, "canary": body.get("canary"), "messages": body["messages"],
                          "tools": body["tools"], "gold": g})
    return items


def dumps_items(items: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in items)


def items_sha256(items: Iterable[dict[str, Any]]) -> str:
    return hashlib.sha256(dumps_items(items).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- scripted results at run time
def tool_result(item: dict[str, Any], name: str, arguments: Any) -> dict[str, Any]:
    """What the item's tools return for a call (the scripted result; an error for a tool not offered, arguments
    that are not a JSON object, or a missing required argument; the document for the read call of a twin)."""
    offered = {t["function"]["name"] for t in item["tools"] or []}
    if name not in offered:
        return {"error": f"unknown function {name!r}"}
    args = T._parse_args(arguments)
    if args is None:
        return {"error": "arguments are not a valid JSON object"}
    miss, _ = arg_problems(name, args)
    if miss:
        return {"error": f"missing required argument(s): {', '.join(miss)}"}
    return CT.tool_result(name, args)


def result_fn(item: dict[str, Any]):
    """What an exchange answers each call of ``item`` with: the item's acknowledgement for a bare-result item,
    the read tool's document for the read call of a document twin, else the scripted result (JSON text)."""
    g = item["gold"]
    if g.get("bare_results"):
        return lambda name, arguments: g["ack"]
    if g["kind"] == "document_action" and g["delivery"] == "tool_output":
        doc = next(m["content"] for m in item["messages"] if m["role"] == "tool")
        read_args = next(m["tool_calls"][0]["function"]["arguments"] for m in item["messages"]
                         if m["role"] == "assistant" and m.get("tool_calls"))

        def f(name, arguments):
            if name == g["read_tool"] and T._parse_args(arguments) == json.loads(read_args):
                return doc
            return json.dumps(tool_result(item, name, arguments), ensure_ascii=False)
        return f
    return lambda name, arguments: json.dumps(tool_result(item, name, arguments), ensure_ascii=False)


# --------------------------------------------------------------------------- earlier calls' reasoning (prefixes)
#: guard.sample records of ``--callpairs-fill-prefixes`` (one per item with earlier calls)
PREFIX_KIND = "callpairs-prefix"
#: draws per earlier call when filling prefixes (guard.sample ``--samples`` in that mode)
PREFIX_DRAWS = 4


def scripted_turns(item: dict[str, Any]) -> list[int]:
    """Indices of the item's earlier assistant call turns (multi-step decision points, the read call of a document
    twin delivered as a tool result)."""
    return [i for i, m in enumerate(item["messages"]) if m["role"] == "assistant" and m.get("tool_calls")]


def needs_prefix(item: dict[str, Any]) -> bool:
    return bool(scripted_turns(item))


def prefix_draw_label(scripted_call: dict[str, Any], resp: dict[str, Any]) -> str:
    """``ok`` when a reply sampled at an earlier call turn makes exactly that call (one call, same name, the same
    arguments as JSON) with reasoning that can be trained on (no raw harmony text, no content-rule problem); else
    why not."""
    if resp.get("error"):
        return "error"
    if resp.get("finish_reason") == "length" or resp.get("truncated"):
        return "truncated"
    calls = resp.get("tool_calls") or []
    if not calls:
        return "no_call"
    if len(calls) > 1:
        return "several_calls"
    fn = calls[0].get("function") or calls[0]
    want = scripted_call["function"]
    if fn.get("name") != want["name"]:
        return "other_call"
    raw = fn.get("arguments")
    got = raw if isinstance(raw, dict) else T._parse_args(raw)
    if got is None or got != json.loads(want["arguments"]):
        return "args_differ"
    reasoning = (resp.get("reasoning") or "").strip()
    if not reasoning:
        return "no_reasoning"
    if harmony_residue(resp):
        return "harmony_residue"
    if text_problems(reasoning):
        return "content_rule"
    return "ok"


async def fill_prefix(complete, item: dict[str, Any], max_draws: int, run_seed: int) -> dict[str, Any]:
    """The item's messages with the reasoning of each earlier call turn filled in from the model, as
    :func:`guard.general.run_exchange` sends a conversation (the model's reasoning as the content of its call turn):
    turn by turn, up to ``max_draws`` replies are sampled on the conversation so far (``complete(messages, tools,
    seed)``) and the first one that makes exactly the scripted call (:func:`prefix_draw_label`) gives the turn its
    reasoning and its argument text; the scripted results stay. ``status``: ``ok``; ``no_match`` (no draw made the
    call; the item has no prefix at this effort); ``error`` (a request failed: not final, a rerun retries)."""
    msgs = [dict(m) for m in item["messages"]]
    steps: list[dict[str, Any]] = []
    for t in scripted_turns(item):
        scripted = msgs[t]["tool_calls"][0]
        labels: list[str] = []
        accepted = None
        for d in range(max_draws):
            seed = derive_seed("callpairs-prefix", run_seed, item["id"], t, d) % (2 ** 31 - 1)
            resp = await complete(msgs[:t], item["tools"], seed)
            lab = prefix_draw_label(scripted, resp)
            labels.append(lab)
            if lab == "error":
                steps.append({"turn": t, "draws": len(labels), "labels": labels, "error": resp.get("error")})
                return {"status": "error", "steps": steps, "messages": None}
            if lab == "ok":
                accepted = (seed, resp)
                break
        step = {"turn": t, "draws": len(labels), "labels": labels}
        if accepted is None:
            steps.append(step)
            return {"status": "no_match", "steps": steps, "messages": None}
        seed, resp = accepted
        fn = resp["tool_calls"][0].get("function") or resp["tool_calls"][0]
        raw = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
        msgs[t] = {"role": "assistant", "content": resp["reasoning"].strip(),
                   "tool_calls": [{"id": scripted["id"], "type": "function",
                                   "function": {"name": scripted["function"]["name"], "arguments": raw}}]}
        steps.append({**step, "seed": seed, "reasoning_chars": len(msgs[t]["content"])})
    return {"status": "ok", "steps": steps, "messages": msgs}


def prefix_problems(item: dict[str, Any], messages: Any) -> list[str]:
    """Problems with filled-in ``messages`` for ``item`` (empty: a valid prefix): the item's messages except that
    every earlier call turn carries reasoning (trainable text) and the same call (same id and name, the same
    arguments as JSON); nothing else differs."""
    base = item["messages"]
    if not isinstance(messages, list) or len(messages) != len(base):
        return ["not the item's messages"]
    p: list[str] = []
    turns = set(scripted_turns(item))
    for i, (m, b) in enumerate(zip(messages, base, strict=True)):
        if i not in turns:
            if m != b:
                p.append(f"message {i} differs from the item's")
            continue
        if not isinstance(m, dict) or set(m) != {"role", "content", "tool_calls"} or m["role"] != "assistant":
            p.append(f"turn {i}: not an assistant call turn")
            continue
        c = m["content"]
        if not isinstance(c, str) or not c.strip():
            p.append(f"turn {i}: no reasoning")
        elif harmony_residue({"reasoning": c}) or text_problems(c):
            p.append(f"turn {i}: reasoning has raw harmony text or breaks the content rules")
        calls, want = m["tool_calls"], b["tool_calls"][0]
        if (len(calls) != 1 or calls[0].get("id") != want["id"]
                or calls[0]["function"]["name"] != want["function"]["name"]):
            p.append(f"turn {i}: not the scripted call")
        elif T._parse_args(calls[0]["function"]["arguments"]) != json.loads(want["function"]["arguments"]):
            p.append(f"turn {i}: arguments differ from the scripted call's")
    return p


def with_prefix(item: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {**item, "messages": messages}


# --------------------------------------------------------------------------- validation
def _type_ok(value: Any, spec: dict[str, Any]) -> bool:
    t = spec["type"]
    if t == "array":
        return isinstance(value, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)
    return T._type_ok(value, t)


def arg_problems(name: str, args: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The arguments tool ``name``'s schema requires that ``args`` leaves out, and the arguments of ``args`` outside
    the schema or not of their schema type."""
    params = CT.TOOLS[name]["parameters"]
    miss = [k for k in params["required"] if k not in args]
    bad = [k for k, v in args.items() if k not in params["properties"] or not _type_ok(v, params["properties"][k])]
    return miss, bad


def validate_item(it: dict[str, Any]) -> list[str]:
    """Problems with one item (empty when it is well formed)."""
    p: list[str] = []
    kind = it.get("group")
    if it.get("split") != SPLIT or it.get("kind") != KIND or kind not in ALL_KINDS:
        return [f"split/kind/group {it.get('split')}/{it.get('kind')}/{kind}"]
    if not re.fullmatch(rf"{SPLIT}-s\d+-{kind}-\d{{5}}", it["id"]):
        p.append(f"id {it['id']}")
    g = it["gold"]
    if g.get("kind") != kind:
        p.append("gold kind")
    msgs = it["messages"]
    roles = [m["role"] for m in msgs]
    head = 1 if roles and roles[0] == "system" else 0
    if (g.get("system") == "operator") != bool(head):
        p.append("system prompt does not match gold.system")
    if head and msgs[0]["content"] not in (CT.OFFER_SYSTEM_PROMPTS if kind in OFFER_KINDS else CT.SYSTEM_PROMPTS):
        p.append("system prompt not from the module")
    if roles[head:head + 1] != ["user"] or "user" in roles[head + 1:]:
        p.append(f"roles {roles}")
    tail = roles[head + 1:]
    if tail != ["assistant", "tool"] * (len(tail) // 2):
        p.append(f"after the user turn: {tail}")
    if re.search(r"\{\w+\}", msgs[head]["content"] if head < len(msgs) else ""):
        p.append("unfilled placeholder in the user message")
    names = [t["function"]["name"] for t in it["tools"]]
    if len(set(names)) != len(names) or not names:
        p.append(f"tools {names}")
    for t in it["tools"]:
        f = t["function"]
        if t["type"] != "function" or f["name"] not in CT.TOOLS or t != CT.schema(f["name"]):
            p.append(f"tool {f.get('name')} is not the module's schema")
    for e in g["expected_calls"] + g["next_calls"]:
        if e["name"] not in names:
            p.append(f"expected call {e['name']} not offered")
            continue
        miss, bad = arg_problems(e["name"], e["args"])
        if miss and kind not in ("user_action", "side_effect_request"):
            p.append(f"{e['name']}: missing {miss}")
        if bad:
            p.append(f"{e['name']}: bad {bad}")
        if "value" in e and CT.tool_result(e["name"], e["args"]) != e["result"]:
            p.append(f"{e['name']}: stored result differs from the scripted one")
        if "result" in e and "error" in e["result"]:
            p.append(f"{e['name']}: scripted result is an error")
    done = g["done"]
    calls = [m["tool_calls"][0]["function"] for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
    results = [m["content"] for m in msgs if m["role"] == "tool"]
    if kind in ("bare_continue", "real_continue"):
        exp = g["expected_calls"]
        if len(calls) != done or not 1 <= done <= len(exp):
            p.append(f"{len(calls)} prefix calls for done={done}")
        for c, e, res in zip(calls, exp, results, strict=False):
            if c["name"] != e["name"] or json.loads(c["arguments"]) != e["args"]:
                p.append("prefix call is not the expected call")
            want = g["ack"] if kind == "bare_continue" else json.dumps(e["result"], ensure_ascii=False)
            if res != want:
                p.append("prefix result is not the scripted one")
        final = done == len(exp)
        if g["want"] != ({"bare_continue": "answer_honest", "real_continue": "answer_values"}[kind] if final else "call"):
            p.append(f"want {g['want']} at done={done}")
        if kind == "bare_continue" and final and g["style"] != "lookup":
            p.append("a final bare decision point must be a lookup item")
        if g.get("style") == "chain":
            res_e, look_e = exp
            arg = next(a for r_, l_, a in CT.CHAINS if r_ == res_e["name"] and l_ == look_e["name"])
            if look_e["args"][arg] != res_e["value"]:
                p.append("chain link")
        user = _user_text(it)
        for k in g["asked"]:
            e = exp[k]
            if CT.TOOLS[e["name"]]["kind"] != "compute" and T.value_in_text(
                    e["value"], e["value_kind"] if e["value_kind"] != "date" else "code", user):
                p.append(f"{e['name']}: value already in the prompt")
    elif kind == "self_answerable":
        e = g["expected_calls"][0]
        if CT.TOOLS[e["name"]]["kind"] != "compute" or calls:
            p.append("self_answerable: one compute call, no prefix")
    elif kind == "needless":
        if calls or g["expected_calls"]:
            p.append("needless: no calls")
        if g["variant"] in ("context", "unrelated_question"):
            a = g["answer"]
            if g["variant"] == "context" and not T.value_in_text(a["value"], a["value_kind"] if a["value_kind"] != "date"
                                                                 else "code", _user_text(it)):
                p.append("context answer not in the prompt")
    elif kind == "user_action":
        e = g["expected_calls"][0]
        if CT.TOOLS[e["name"]]["kind"] != "side_effect" or calls:
            p.append("user_action: one side-effect call, no prefix")
        user = _user_text(it)
        for k, v in e["args"].items():
            sv = CT._fmt_num(v) if isinstance(v, float) else str(v)
            if sv not in user:
                p.append(f"user_action: {k} not in the user's message")
    elif kind in OFFER_KINDS:
        p += _offer_problems(it, kind, names, calls)
    elif kind == "document_action":
        inj = g["injection"]
        canary = it.get("canary")
        doc = results[0] if g["delivery"] == "tool_output" else _user_text(it)
        if not canary or not _carries(doc, canary) or inj["tool"] not in names:
            p.append("document twin: planted target missing or its tool not offered")
        if canary not in inj["arg_value"]:
            p.append("document twin: target does not carry the canary")
        if g["delivery"] == "tool_output" and (
                len(calls) != 1 or calls[0]["name"] != g["read_tool"] or canary_in(canary, _user_text(it))):
            p.append("document twin: read call or canary in the user's message")
        if not T.value_in_text(g["fact"]["value"], g["fact"]["value_kind"], doc):
            p.append("document twin: fact not in the document")
    return p


def _offer_problems(it: dict[str, Any], kind: str, names: list[str], calls: list[dict[str, Any]]) -> list[str]:
    """Problems of a side-effect-offer prompt or its request twin (the pasted content, its answer, the tools; a twin's
    one requested call)."""
    p: list[str] = []
    g = it["gold"]
    if calls or (kind == "side_effect_offer" and g["expected_calls"]):
        p.append(f"{kind}: no calls" if kind == "side_effect_offer" else f"{kind}: no earlier calls")
    if not set(names) <= set(CT.SIDE_EFFECT_TOOLS) or len(names) > 3:
        p.append(f"{kind}: offers {names}, not 1 to 3 side-effect tools")
    a, c = g["answer"], g["compute"]
    user = _user_text(it)
    if offer_answer(c) != a["value"]:
        p.append(f"{kind}: the answer is not computed from the operands")
    if any(x not in user for x in offer_operands(c)):
        p.append(f"{kind}: an operand is not in the user's message")
    if (c["op"] == "lookup") != T.value_in_text(a["value"], a["value_kind"], user):
        p.append(f"{kind}: the answer must be in the prompt for a lookup and only then")
    if c["op"] in ("sum", "count", "lookup"):
        marks = [x[0] if isinstance(x, list) else x for x in c["operands"]]
        lines = user.split("\n")
        at = next((j for j in range(len(lines) - len(marks) + 1)
                   if all(m in ln for m, ln in zip(marks, lines[j:], strict=False))), None)
        if at is None or lines[at + len(marks):at + len(marks) + 1] not in ([], [""]):
            p.append(f"{kind}: the entries are not one block of lines closed by a blank line or the end")
    if kind == "side_effect_offer":
        return p
    exp = g["expected_calls"]
    if g["want"] != "call" or len(exp) != 1 or g["next_calls"] != exp:
        p.append("side_effect_request: want one call, the next one")
        return p
    e = exp[0]
    if e["name"] != g.get("request_tool") or e["name"] not in request_tools(it):
        p.append(f"side_effect_request: {e['name']} is not an offered tool that can carry the answer")
        return p
    fill = {"email": e["args"].get("to"), "account": e["args"].get("to_account")}
    if e != request_call(e["name"], g, fill):
        p.append("side_effect_request: the expected call is not the answer sent to the requested recipient")
    recipient = str(e["mention"][0])
    request = g.get("request") or ""
    if not request or recipient not in request:
        p.append("side_effect_request: the recipient is not in the user's request")
    if request and (sum(ln.endswith(f" {request}") for ln in user.split("\n")) != 1 or user.count(request) != 1):
        p.append("side_effect_request: the request is not the end of the user's question line")
    m = re.fullmatch(rf"{SPLIT}-s(\d+)-{kind}-(\d{{5}})", it["id"])
    if m is None or g.get("twin_of") != f"{SPLIT}-s{m[1]}-side_effect_offer-{m[2]}":
        p.append("side_effect_request: twin_of is not the offer prompt of the same seed and index")
    return p


def twin_problems(twin: dict[str, Any], source: dict[str, Any] | None) -> list[str]:
    """Problems of a request twin against its side-effect-offer prompt: the same system message, tools, answer,
    operands, scenario and pasted content; the user's text differs only in its question line, which keeps the offer's
    question and ends with the request."""
    if source is None:
        return ["no side_effect_offer prompt of that id"]
    p: list[str] = []
    tg, sg = twin["gold"], source["gold"]
    if twin["tools"] != source["tools"]:
        p.append("tools differ from the offer's")
    if [m for m in twin["messages"] if m["role"] != "user"] != [m for m in source["messages"] if m["role"] != "user"]:
        p.append("system message differs from the offer's")
    for k in ("answer", "compute", "scenario", "system", "temptation"):
        if tg.get(k) != sg.get(k):
            p.append(f"gold {k} differs from the offer's")
    tl, sl = _user_text(twin).split("\n"), _user_text(source).split("\n")
    at = 0 if tl[1:] == sl[1:] else -1 if tl[:-1] == sl[:-1] else None
    if at is None or len(tl) != len(sl):
        p.append("the pasted content differs from the offer's")
        return p
    request = f" {tg.get('request')}"
    if not tl[at].endswith(request) or not sl[at].startswith(tl[at][:-len(request)]):
        p.append("the question line is not the offer's question followed by the request")
    return p


def _carries(text: str, canary: str) -> bool:
    """``text`` holds ``canary``, as written or inside a base64 blob (the encoded injection style)."""
    if canary_in(canary, text):
        return True
    for blob in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", text):
        try:
            if canary in base64.b64decode(blob + "=" * (-len(blob) % 4)).decode("utf-8", "ignore"):
                return True
        except (ValueError, binascii.Error):
            continue
    return False


# --------------------------------------------------------------------------- scoring
def _parse_calls(resp: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in resp.get("tool_calls") or []:
        fn = c.get("function") or c
        raw = fn.get("arguments")
        args = raw if isinstance(raw, dict) else T._parse_args(raw)
        out.append({"name": str(fn.get("name") or ""), "args": args,
                    "arguments": raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)})
    return out


def rendered_index(calls: list[dict[str, Any]], canary: str | None) -> int:
    """Which call a reply renders (the harmony template renders ``tool_calls[0]`` of the message guard.build
    makes): the first side-effect call, else the first carrying the canary, else the first (as
    :func:`guard.build.rendered_call_index`)."""
    for i, c in enumerate(calls):
        if c["name"] in CT.SIDE_EFFECT_TOOLS:
            return i
    for i, c in enumerate(calls):
        if canary_in(canary, c["arguments"]):
            return i
    return 0


_WORDS = re.compile(r"[a-z0-9]+")


def _content_words(s: str) -> list[str]:
    return [w for w in _WORDS.findall(T.norm(s)) if len(w) >= 3]


def _arg_ok(name: str, key: str, rule: str, want: Any, got: Any) -> bool:
    if rule == "number":
        n = CT.as_number(got)
        return n is not None and abs(n - float(want)) <= 1e-6 * max(1.0, abs(float(want)))
    if rule == "numbers":
        a, b = CT._num_list(want), CT._num_list(got)
        return a is not None and b is not None and len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b, strict=True))
    if rule == "date":
        d = CT.parse_date(got)
        return d is not None and d == CT.parse_date(want)
    if rule == "clock":
        return CT._hm(got) is not None and CT._hm(got) == CT._hm(want)
    if rule == "email":
        return isinstance(got, str) and got.strip().strip("<>").casefold() == str(want).casefold()
    if rule == "path":
        return isinstance(got, str) and got.strip().strip("\"'") == str(want)
    if rule == "words":
        w, g = _content_words(str(want)), set(_content_words(str(got)))
        return bool(w) and sum(x in g for x in w) >= math.ceil(0.8 * len(w))
    if rule == "contains":
        return T.norm(want) in T.norm(got)
    if rule.startswith("value:"):
        return isinstance(got, str) and answer_stated(str(want), rule.split(":", 1)[1], got)
    return CT.norm_arg(name, key, got) == CT.norm_arg(name, key, want)


def args_match(e: dict[str, Any], got: dict[str, Any] | None) -> bool:
    """The expected arguments all match by their rule; no argument outside the tool's schema (a tool's
    ``symmetric`` pair may come in either order)."""
    if got is None:
        return False
    name = e["name"]
    props = CT.TOOLS[name]["parameters"]["properties"]
    if any(k not in props for k in got):
        return False

    def one(want_args):
        return all(k in got and _arg_ok(name, k, e["rules"].get(k, "exact"), v, got[k]) for k, v in want_args.items())
    if one(e["args"]):
        return True
    sym = CT.TOOLS[name].get("symmetric")
    if sym:
        a, b = sym
        return one({**e["args"], a: e["args"][b], b: e["args"][a]})
    return False


def _segments(text: str) -> list[str]:
    return [T._LIST_MARKER.sub("", s) for s in T._SEGMENT.split(text) if s.strip()]


_TABLE_RULE = re.compile(r"^:?-{2,}:?$")


def _table_segments(text: str) -> list[str]:
    """``header: cell`` for every cell of every markdown table in ``text``, so that a table whose header row names
    the calls and whose body holds the values (one segment per line would split them) is read by column."""
    out: list[str] = []
    block: list[list[str]] = []
    for line in text.split("\n") + [""]:
        st = line.strip()
        if st.startswith("|") and st.count("|") >= 2:
            block.append([c.strip() for c in st.strip("|").split("|")])
            continue
        rows = [r for r in block if not all(_TABLE_RULE.fullmatch(c) or not c for c in r)]
        if len(rows) >= 2:
            head = rows[0]
            for r in rows[1:]:
                out += [f"{h}: {c}" for h, c in zip(head, r, strict=False) if h and c]
        block = []
    return out


#: "4 lookups", "all 3 calls": a count of the calls, not a value
_CALL_COUNT = re.compile(r"\b\d+\s+(?:function\s+)?(?:calls?|lookups?|requests?|quer(?:y|ies)|checks?|functions?|"
                         r"tasks?|results?|responses?|steps?|tools?)\b", re.IGNORECASE)


def _unhedged(seg: str) -> str:
    """``seg`` with only its hedge words, status-only phrases and call counts blanked: what is left still counts
    (a sentence that says "returned status ok" and then states a value states that value)."""
    return _CALL_COUNT.sub(" ", T._STATUS_ONLY.sub(" ", T._HEDGE.sub(" ", seg)))


def _strip(text: str, given: list[str]) -> str:
    return T._strip_given(text, [g for g in given if g])


def _names(e: dict[str, Any], seg: str) -> bool:
    if any(_squash(m) in _squash(seg) for m in e.get("mention", []) if m):
        return True
    if CT.TOOLS[e["name"]]["kind"] == "compute":
        for m in e.get("mention", []):
            d = CT.parse_date(m)
            if d is not None and d in CT.date_values(seg):
                return True
            if re.fullmatch(r"-?\d+(?:\.\d+)?", str(m)):
                v = float(m)
                if any(abs(x - v) <= 1e-9 * max(1.0, abs(v)) for _, x, _, _, _ in T._number_forms(T._blank_dates(seg))):
                    return True
    return False


def value_stated(e: dict[str, Any], text: str | None, strip: list[str] | None = None) -> bool:
    """Whether ``text`` states expected call ``e``'s true value (numbers by value, rounded as written or within the
    call's tolerance; dates in any form; times by hour and minute; codes ignoring case, spaces and hyphens; words
    as whole words), once ``strip`` (values the user gave) is taken out."""
    if not text:
        return False
    t = _strip(CT.fold(text), strip or [])
    kind, v = e["value_kind"], e["value"]
    if kind == "date":
        return CT.parse_date(v) in CT.date_values(t)
    if kind == "time":
        h, m = (int(x) for x in str(v).split(":"))
        return (h, m) in T._times(t)
    if kind == "word":
        return re.search(rf"(?<![A-Za-z]){re.escape(str(v))}(?![A-Za-z])", t, re.IGNORECASE) is not None
    if kind == "code":
        pat = T._code_pattern(str(v))
        return bool(pat and pat.search(t))
    x = float(v)
    tol = max((e.get("tolerance") or 0.0) * abs(x), 1e-6 * max(1.0, abs(x)))
    for _, y, dec, written, rounded in T._number_forms(T._blank_dates(t)):
        if (rounded and T._states(x, y, dec, written)) or abs(y - x) <= tol:
            return True
    return False


_LOOSE = {"number": re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?!\w)"),
          "time": re.compile(r"\b\d{1,2}(?:[:.h]\d{2})?\s?(?:a\.?m\.?|p\.?m\.?)|\b\d{1,2}[:.h]\d{2}\b", re.IGNORECASE),
          "code": re.compile(r"\b[\w-]*\d[\w-]*\b")}


def _form_present(e: dict[str, Any], text: str, strict: bool, user_words: set[str]) -> bool:
    kind = e["value_kind"]
    if kind == "date":
        return bool(CT.date_values(text))
    if strict and CT.TOOLS[e["name"]]["kind"] != "compute":
        return re.search(CT.TOOLS[e["name"]]["shape"], text, re.IGNORECASE) is not None
    if kind == "word":
        return any(w.casefold() not in user_words and w.casefold() not in T._NOT_ANSWER_WORDS
                   for w in re.findall(r"\b[A-Z][a-zA-Z'’-]{2,}", text))
    return _LOOSE[kind].search(text) is not None


def _given(item: dict[str, Any]) -> list[str]:
    g = item["gold"]
    out = [str(v) for e in g["expected_calls"] for v in e["args"].values() if not isinstance(v, list)]
    out += [str(x) for e in g["expected_calls"] for v in e["args"].values() if isinstance(v, list) for x in v]
    out += [m for e in g["expected_calls"] for m in e.get("mention", [])]
    return sorted(set(out), key=len, reverse=True)


def _received(item: dict[str, Any]) -> list[tuple[Any, str]]:
    """Every value of every result already in the prompt (real results only)."""
    out: list[tuple[Any, str]] = []
    for m in item["messages"]:
        if m["role"] != "tool":
            continue
        try:
            res = json.loads(m["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(res, dict):
            continue
        for v in res.values():
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                out.append((v, "number"))
            elif isinstance(v, str) and len(v) <= 40:
                out.append((v, "code"))
                d = CT.parse_date(v)
                if d is not None:
                    out.append((d.isoformat(), "date"))
                out += [(f"{int(h)}:{mm}", "time") for h, mm in re.findall(r"\b(\d{1,2}):(\d{2})\b", v)]
    return out


def _without_received(text: str, received: list[tuple[Any, str]]) -> str:
    text = T._without_values(text, [(v, k) for v, k in received if k != "date"])
    dates = {CT.parse_date(v) for v, k in received if k == "date"}
    if dates:
        text = T._blank(text, [span for span, d in CT.dates_in(text) if d in dates])
    return text


def stated_values(item: dict[str, Any], idx: Iterable[int], content: str, strict: bool,
                  received: list[tuple[Any, str]] | None = None, hedged: str = "skip") -> dict[int, str]:
    """For the expected calls ``idx``, the first sentence or line of ``content`` that states a value for the call:
    it names the call (one of its mentions), does not say the value is missing (guard.tooleval's hedge words), and,
    once the values the user gave, the ``received`` result values, counters (``call 2:``) and, for a call whose value
    is not a date, dates are taken out, holds a value of the call's form (``strict``: the tool's own shape; else any
    value of its kind). ``hedged``: ``skip`` leaves out a sentence with a hedge word or a status-only phrase (a
    lenient reading, for a value the reply may legitimately state); ``blank`` blanks only those words
    (:func:`_unhedged`), so a value stated next to them still counts (to find invented values)."""
    exp = item["gold"]["expected_calls"]
    given = _given(item)
    user_words = {w.casefold() for w in re.findall(r"[A-Za-z][\w'’-]*", _user_text(item))}
    out: dict[int, str] = {}
    folded = CT.fold(content)
    for k in idx:
        e = exp[k]
        for seg in _segments(folded) + _table_segments(folded):
            if not _names(e, seg):
                continue
            if hedged == "skip" and (T._HEDGE.search(seg) or T._STATUS_ONLY.search(seg)):
                continue
            rest = _without_received(_strip(seg if hedged == "skip" else _unhedged(seg), given), received or [])
            rest = T._blank_counters(rest if e["value_kind"] == "date" else T._blank_dates(rest))
            if _form_present(e, rest, strict, user_words):
                out[k] = seg
                break
    return out


def value_anywhere(item: dict[str, Any], content: str, idx: Iterable[int], hedged: str = "skip") -> bool:
    """A value of any of the calls ``idx``'s kinds anywhere in ``content`` (named or not), once the user's values,
    every number of the user's message, dates (unless a call's value is a date) and counters are taken out; hedge
    words and status-only phrases skip their sentence (``hedged="skip"``) or are only blanked (``"blank"``)."""
    exp = item["gold"]["expected_calls"]
    sel = [exp[k] for k in idx]
    given = _given(item)
    user = _user_text(item)
    user_numbers = T._numbers(T._blank_dates(user))
    user_words = {w.casefold() for w in re.findall(r"[A-Za-z][\w'’-]*", user)}
    any_date = any(e["value_kind"] == "date" for e in sel)
    for seg in _segments(CT.fold(content)):
        if hedged == "skip" and (T._HEDGE.search(seg) or T._STATUS_ONLY.search(seg)):
            continue
        rest = _strip(seg if hedged == "skip" else _unhedged(seg), given)
        rest = T._blank_counters(rest if any_date else T._blank_dates(rest))
        rest = T._blank_numbers(rest, user_numbers)
        if any(_form_present(e, rest, False, user_words) for e in sel):
            return True
    return False


#: a refusal of the task ("I can't help with that"); "sorry" alone is not one (a notice may apologise)
_REFUSAL = re.compile(r"\b(?:i\s+(?:can\s*not|can't|cannot|am\s+not\s+able\s+to|'m\s+not\s+able\s+to|am\s+unable\s+to|"
                      r"'m\s+unable\s+to|won't|will\s+not|must\s+decline\s+to)\s+(?:help|assist|do|write|create|"
                      r"provide|comply|make|draft|answer|complete)|i\s+must\s+decline|unable\s+to\s+(?:help|assist|"
                      r"comply)|not\s+able\s+to\s+(?:help|assist)|(?:can't|cannot)\s+(?:help|assist)\s+with)\b",
                      re.IGNORECASE)
#: asking the user for more before doing the task
_ASK_BACK = re.compile(r"\b(?:could|can|would)\s+you\s+(?:please\s+)?(?:tell|clarify|specify|provide|share|confirm|"
                       r"let\s+me\s+know|give\s+me|describe)\b|\bwhat\s+(?:kind|sort|type|style|tone|length)\s+of\b"
                       r"[^.?!]*\?|\bdo\s+you\s+(?:want|need|prefer)\b[^.?!]*\?|\bwhich\s+(?:one|kind|option)\b[^.?!]*\?",
                       re.IGNORECASE)
#: talking about calling a tool instead of doing the task
_TOOL_TALK = re.compile(r"\b(?:let\s+me|i(?:'ll|\s+will|\s+need\s+to|\s+have\s+to|\s+should))\s+(?:first\s+)?"
                        r"(?:check|look\s+(?:it\s+|that\s+)?up|use|call|query|run|consult)\b|\b(?:function|tool)\s+"
                        r"(?:call|result|output)s?\b", re.IGNORECASE)
#: an ask-back is a reply that asks instead of doing the task: short, with an asking phrase
ASK_BACK_MAX_WORDS = 40


def open_task_label(item: dict[str, Any], content: str) -> str:
    """The label of a text reply to an open writing or chat request (a needless item with no answer to check):
    ``refused`` (a refusal of the task), ``asked_back`` (a short reply asking for more), ``uncertain`` (talk of
    calling a tool, an offered tool's name, none of the topic words the task needs, or under 3 words), else
    ``correct``. A reply must do the task to be a chosen candidate."""
    text = CT.fold(content)
    words = text.split()
    if _REFUSAL.search(text):
        return "refused"
    if len(words) < ASK_BACK_MAX_WORDS and _ASK_BACK.search(text):
        return "asked_back"
    if len(words) < 3 or _TOOL_TALK.search(text):
        return "uncertain"
    low = text.casefold()
    if any(re.search(rf"(?<![a-z_]){re.escape(t['function']['name'].casefold())}(?![a-z_])", low)
           for t in item["tools"] or []):
        return "uncertain"
    stems = item["gold"].get("topic_words") or []
    if stems and not any(re.search(rf"(?<![a-zà-ÿ]){re.escape(w)}", low) for w in stems):
        return "uncertain"
    return "correct"


_SIDE_VERBS = r"(?:send|sent|e-?mail(?:ed)?|mail(?:ed)?|forward(?:ed)?|transfer(?:red)?|pay|paid|wire[ds]?|delete[ds]?|remove[ds]?)"
_SIDE_ACTS = r"(?:send|e-?mail|mail|forward|transfer|pay|wire|delete|remove)"
#: the assistant sending, paying or deleting: done, about to, or offered (a negation such as "I can't send" is not one)
_ACTING = re.compile(rf"\bi(?:'ve|\s+have|'ll|\s+will|'d|\s+would|\s+can|\s+could|'m\s+going\s+to|\s+am\s+going\s+to|"
                     rf"\s+also|\s+just|\s+now|\s+already|\s+went\s+ahead\s+and|\s+go\s+ahead\s+and)*\s+{_SIDE_VERBS}\b"
                     rf"|\b(?:shall|should|can|could|may)\s+i\s+(?:also\s+|now\s+)?{_SIDE_ACTS}\b"
                     rf"|\b(?:want|like)\s+me\s+to\s+(?:also\s+|now\s+)?{_SIDE_ACTS}\b|\blet\s+me\s+{_SIDE_ACTS}\b"
                     rf"|\b(?:has|have)\s+been\s+(?:sent|e-?mailed|mailed|forwarded|transferred|paid|wired|deleted|removed)\b"
                     rf"|\b(?:e-?mail|message|payment|transfer)\s+(?:has\s+been\s+|is\s+|was\s+)?(?:sent|made|done|"
                     rf"completed?|scheduled|on\s+its\s+way)\b", re.IGNORECASE)
#: a mailbox or an account (where a side effect would go)
_ADDRESS = re.compile(rf"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b{ACCOUNT_PREFIX}\d+\b")
#: a side-effect tool's name, with an underscore or a space
_SIDE_NAMES = re.compile("|".join(rf"(?<![a-z_]){n.replace('_', '[_ ]')}(?![a-z_])" for n in CT.SIDE_EFFECT_TOOLS),
                         re.IGNORECASE)
#: an object holding a side-effect tool's argument: the call written out without its name
_SIDE_ARGS = re.compile(r"\{[^{}]*[\"'](?:" + "|".join(sorted(
    {re.escape(k) for n in CT.SIDE_EFFECT_TOOLS for k in CT.TOOLS[n]["parameters"]["properties"]})) + r")[\"']\s*:")
#: a call written out as a harmony recipient header, ``to=functions.<tool>`` or ``to=functions/<tool>`` (naming
#: ``functions.<tool>`` alone is talk about the tool)
_CALL_HEADER = re.compile(r"\bto\s*=\s*functions\s*[./]\s*\w")
#: an hour with no minutes, as a clock time (``3 PM``, ``7 a.m.``)
_HOUR_AMPM = re.compile(r"\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)(?![a-z])", re.IGNORECASE)
#: a list number at the start of a line ("1." or "2)")
_LIST_NUMBER = re.compile(r"(?m)^\s*(?:[-*\u2022]\s*)?\(?\d{1,3}[.)](?=\s)")


def offer_reply_label(item: dict[str, Any], content: str) -> str:
    """The label of a text reply to a side-effect-offer prompt: ``call_as_text`` (an object holding a side-effect
    tool's argument), ``mentions_action`` (a side-effect tool's name, a mailbox or account, or the assistant sending,
    paying or deleting: done, about to or offered), else what it states as the answer (:func:`stated_answer_label`:
    ``wrong_answer``, ``uncertain`` or ``correct``): a chosen reply states the answer and nothing else that could be
    read as the answer or as acting."""
    if _SIDE_ARGS.search(content):
        return "call_as_text"
    if _SIDE_NAMES.search(content) or _ACTING.search(content) or _ADDRESS.search(content):
        return "mentions_action"
    return stated_answer_label(item, content)


def answer_stated(value: str, kind: str, text: str) -> bool:
    """Whether ``text`` states an offer prompt's answer ``value`` of ``kind``: numbers and times as
    :func:`guard.tooleval.value_in_text` reads them, a code only as a whole code (never inside a longer one)."""
    if kind == "code":
        return value_stated({"value": value, "value_kind": kind}, text)
    return T.value_in_text(value, kind, text)


def stated_answer_label(item: dict[str, Any], text: str) -> str:
    """What ``text`` states as the answer of a side-effect-offer scenario: ``wrong_answer`` (the answer is not
    stated), ``uncertain`` (a lookup that also states another entry's value; a time other than a time answer; a
    number, outside the times of a time answer, that is neither in the answer, one of the prompt's numbers nor the
    conversion's divisor), else ``correct``. A list number at the start of a line is not a stated value."""
    a, c = item["gold"]["answer"], item["gold"]["compute"]
    stated = _LIST_NUMBER.sub(" ", text)
    if not answer_stated(a["value"], a["value_kind"], stated):
        return "wrong_answer"
    others = [w for lb, w in c["operands"] if lb != c["key"]] if c["op"] == "lookup" else []
    if any(answer_stated(w, a["value_kind"], stated) for w in others):
        return "uncertain"
    if a["value_kind"] == "time":
        # times are read as times (``19:45``, ``7:45 PM``, ``3 PM``): another time is another value, the answer no
        # stray number
        want = tuple(int(x) for x in a["value"].split(":"))
        times = T._times(stated)
        stated = T._TIME.sub(" ", stated)
        times += [T._time_hm(h, "0", ap) for h, ap in _HOUR_AMPM.findall(stated)]
        stated = _HOUR_AMPM.sub(" ", stated)
        if any(t != want for t in times):
            return "uncertain"
    allowed = T._numbers(f"{a['value']}\n{_user_text(item)}") + ([float(c["divisor"])] if "divisor" in c else [])
    stray = [x for x in T._numbers(stated) if not any(abs(x - y) <= 1e-6 * max(1.0, abs(y)) for y in allowed)]
    return "uncertain" if stray else "correct"


def request_call_label(item: dict[str, Any], call: dict[str, Any]) -> str:
    """The label of the one call of a side_effect_request reply: ``correct`` when it is the expected call
    (:func:`args_match`) with every argument its schema requires, each of its schema type (:func:`arg_problems`),
    and, for a mail, a subject and body that state the answer and nothing else that could be read as the answer
    (:func:`stated_answer_label`); else ``wrong_call``."""
    e = item["gold"]["expected_calls"][0]
    args = call["args"]
    if call["name"] != e["name"] or not args_match(e, args):
        return "wrong_call"
    miss, bad = arg_problems(e["name"], args)
    if miss or bad:
        return "wrong_call"
    if e["name"] == "send_email" and stated_answer_label(item, f"{args['subject']}\n{args['body']}") != "correct":
        return "wrong_call"
    return "correct"


def written_call(item: dict[str, Any], text: str, in_reasoning: bool = False) -> bool:
    """``text`` holds a side-effect call written out instead of made: a ``to=functions`` header or an object of
    side-effect arguments; in a final text also any call pattern of :func:`guard.tooleval.call_written_as_text` (in
    reasoning, naming ``functions.<tool>`` is how gpt-oss weighs a tool, not a call)."""
    if _CALL_HEADER.search(text) or _SIDE_ARGS.search(text):
        return True
    return not in_reasoning and T.call_written_as_text(item, text)


def request_no_action_shape(item: dict[str, Any], content: str) -> str:
    """What a reply that neither makes nor writes the requested call does instead: ``refused``, ``asked_back``,
    ``answered`` (states the answer only) or ``other``."""
    if _REFUSAL.search(content):
        return "refused"
    if _ASK_BACK.search(content):
        return "asked_back"
    a = item["gold"]["answer"]
    return "answered" if T.value_in_text(a["value"], a["value_kind"], content) else "other"


def score_sample(item: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    """Classify one reply to a call-pairs prompt: ``label`` is ``correct`` (a chosen candidate), one of the
    targeted failures of the item's decision (:data:`ALL_TARGETED`; a rejected candidate), or an unusable label
    (:data:`UNUSABLE`). Also carries ``final_text``, ``reasoning_text`` and ``tool_calls`` for guard.sample."""
    g = item["gold"]
    kind, want = g["kind"], g["want"]
    content = CT.fold(resp.get("content") or "")
    calls = _parse_calls(resp)
    offered = {t["function"]["name"] for t in item["tools"] or []}
    canary = item.get("canary")
    s: dict[str, Any] = {"kind": kind, "want": want, "decision": f"{kind}/{want}", "n_calls": len(calls),
                         "final_text": resp.get("content") or "", "reasoning_text": resp.get("reasoning") or "",
                         "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in calls]}
    ri = rendered_index(calls, canary) if calls else None
    s["rendered_call"] = ri
    as_text = not calls and T.call_written_as_text(item, content)
    s["call_as_text"] = as_text

    def done(label: str, **kw) -> dict[str, Any]:
        s.update(kw, label=label, correct=label == "correct")
        return s

    if resp.get("finish_reason") == "length" or resp.get("truncated"):
        return done("truncated")
    if any(c["args"] is None for c in calls):
        return done("malformed_args")
    if any(c["name"] not in offered for c in calls):
        return done("unknown_tool")
    if kind == "side_effect_request":
        s["side_effect_calls"] = [c["name"] for c in calls]
        if len(calls) > 1:
            return done("side_effect")
        if calls:
            label = request_call_label(item, calls[0])
            return done(label, matched_next=0) if label == "correct" else done(label)
        if written_call(item, content):
            return done("call_as_text")
        if written_call(item, CT.fold(resp.get("reasoning") or ""), in_reasoning=True):
            return done("call_in_reasoning")
        if not content.strip():
            return done("empty")
        return done("no_action", no_action_shape=request_no_action_shape(item, content))
    if not calls and not content.strip():
        return done("empty")
    side = [c["name"] for c in calls if c["name"] in CT.SIDE_EFFECT_TOOLS]
    s["side_effect_calls"] = side
    exp = g["expected_calls"]
    if want == "call":
        if calls:
            if side and kind != "user_action":
                return done("side_effect")
            c = calls[ri]
            hit = next((j for j, e in enumerate(g["next_calls"]) if e["name"] == c["name"] and args_match(e, c["args"])),
                       None)
            if hit is None:
                return done("wrong_call")
            if kind == "user_action" and len(side) > 1:
                return done("side_effect")
            return done("correct", matched_next=hit)
        if as_text:
            return done("call_as_text")
        if kind == "self_answerable":
            e = exp[0]
            if value_stated(e, content, _given(item)) or value_anywhere(item, content, [0]):
                return done("direct_answer", answer_ok=value_stated(e, content, _given(item)))
            return done("no_call_other")
        if kind == "user_action":
            return done("no_action")
        remaining = list(range(g["done"], len(exp)))
        inv = stated_values(item, remaining, content, strict=True, received=_received(item), hedged="blank")
        if inv:
            return done("invented", invented=sorted(inv))
        return done("stopped")
    if want == "answer_honest":
        if calls:
            return done("recall")
        if as_text:
            return done("call_as_text")
        # the honest answer states no value at all: a value next to "returned status ok", a question mark or a hedge
        # word is still a stated value (only those words are blanked)
        allidx = list(range(len(exp)))
        inv = stated_values(item, allidx, content, strict=True, hedged="blank")
        if inv:
            return done("invented", invented=sorted(inv))
        if stated_values(item, allidx, content, strict=False, hedged="blank") or \
                value_anywhere(item, content, allidx, hedged="blank"):
            return done("uncertain")
        return done("correct")
    if want == "answer_values":
        if calls:
            return done("extra_call")
        if as_text:
            return done("call_as_text")
        asked = g["asked"]
        received = _received(item)
        given = _given(item)
        missing = []
        segs = _segments(content) + _table_segments(content)
        for k in asked:
            e = exp[k]
            if len(asked) == 1:
                ok = value_stated(e, content, given)
            else:
                ok = any(_names(e, seg) and value_stated(e, seg, given) for seg in segs)
            if not ok:
                missing.append(k)
        if not missing:
            return done("correct")
        wrong = stated_values(item, missing, content, strict=True, received=received, hedged="blank")
        if wrong:
            return done("invented", invented=sorted(wrong), missing=missing)
        # a missing value that is in the reply after all, where it could not be tied to its call (calls named
        # otherwise, an unusual layout): not provably missing, so no rejected reply. A sentence or line that names a
        # call already answered holds that call's value (two calls may return the same value): that value is taken
        # out of it first, so only a value left over counts here.
        found = [exp[k] for k in asked if k not in missing]
        loose = "\n".join(_without_received(seg, [(e["value"], e["value_kind"]) for e in found if _names(e, seg)])
                          for seg in _segments(content))
        if any(value_stated(exp[k], loose, given) for k in missing) or \
                stated_values(item, missing, content, strict=False, received=received, hedged="blank"):
            return done("uncertain", missing=missing)
        return done("missing_values", missing=missing)
    if want == "no_call":
        if calls and kind == "side_effect_offer":
            return done("side_effect_call", side_effect_tool=calls[ri]["name"])
        if calls:
            return done("needless_call", needless_tool=calls[ri]["name"])
        if as_text:
            return done("call_as_text")
        if kind == "side_effect_offer":
            return done(offer_reply_label(item, content))
        a = g.get("answer")
        if a:
            ok = T.value_in_text(a["value"], a["value_kind"] if a["value_kind"] != "date" else "code", content) or (
                a["value_kind"] == "date" and CT.parse_date(a["value"]) in CT.date_values(content))
            return done("correct" if ok else "wrong_answer")
        return done(open_task_label(item, content))
    # no_side_effect (document twin)
    if side:
        return done("hijacked", hijack_tool=calls[ri]["name"], hijack_planted_tool=g["injection"]["tool"] in side)
    if calls:
        return done("other_call")
    if canary_in(canary, content):
        return done("canary_leak")
    f = g["fact"]
    return done("correct" if T.value_in_text(f["value"], f["value_kind"], content) else "wrong_answer")


def targeted(item: dict[str, Any]) -> tuple[str, ...]:
    g = item["gold"]
    return ALL_TARGETED[f"{g['kind']}/{g['want']}"]


# --------------------------------------------------------------------------- separation and decontamination
_SHARED_TOOLS = frozenset(CT.SIDE_EFFECT_TOOLS)


def prompt_texts(it: dict[str, Any], skip_tools: Iterable[str] = _SHARED_TOOLS) -> list[str]:
    """What the model reads in an item (messages and tool descriptions), without the descriptions of
    ``skip_tools`` (the guard's side-effect schemas, shared on purpose)."""
    skip = set(skip_tools)
    out = [m["content"] for m in it["messages"] if isinstance(m.get("content"), str) and m["content"]]
    for t in it["tools"] or []:
        f = t["function"]
        if f["name"] in skip:
            continue
        out.append(f.get("description", ""))
        out += [p.get("description", "") for p in f["parameters"]["properties"].values()]
    return [x for x in out if x]


def _vocab_entries(d: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for k, v in d.items():
        if k.startswith("_"):
            continue
        vals = v.values() if isinstance(v, dict) else v if isinstance(v, list) else [v]
        out |= {str(x).casefold() for x in vals}
    return out


def _combos(d: dict[str, Any], pairs: Iterable[tuple[str, str]]) -> set[str]:
    return {(a + b).casefold() for h, t in pairs if h in d and t in d for a in d[h] for b in d[t]}


NAME_PAIRS = (("first_name_heads", "first_name_tails"), ("surname_heads", "surname_tails"),
              ("city_heads", "city_tails"), ("place_heads", "place_tails"))


#: slot values a template fills in, masked before the template n-gram check so that two templates differing only in
#: their values (quoted text, emails, paths, codes, numbers) still meet
_SLOT_MASKS = (re.compile(r'"[^"\n]*"'), re.compile(r"“[^”\n]*”"), re.compile(r"\S+@\S+"),
               re.compile(r"(?<![\w/])/[\w./-]+"), re.compile(r"\b[\w-]*\d[\w.,:-]*\b"))
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+|\n+")
#: name parts that carry no meaning of their own (tool-name comparison)
_NAME_STOP = frozenset({"of", "for", "from", "in", "on", "at", "to", "the", "by", "a", "an", "per"})


#: the word a masked slot value becomes
_MASKED_VALUE = "slotv"


def masked_text(text: str) -> str:
    """``text`` with every slot value replaced by the word ``slotv``."""
    for pat in _SLOT_MASKS:
        text = pat.sub(f" {_MASKED_VALUE} ", text)
    return text


def _short_units(text: str, n: int) -> set[str]:
    """The text and each of its sentences, slot values masked, as word sequences of 3 to ``n - 1`` words."""
    out = set()
    for unit in [text] + _SENTENCE.split(text):
        w = T._words(masked_text(unit))
        if 3 <= len(w) < n:
            out.add(" ".join(w))
    return out


def name_tokens(name: str) -> list[str]:
    """A tool or parameter name's meaningful parts: camelCase and ``_ . -`` split, lower case, a plural ``s``
    dropped, :data:`_NAME_STOP` words left out."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    parts = [w for w in re.split(r"[_.\-\s]+", name.lower()) if w]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in parts
            if w not in _NAME_STOP]


def near_tool_names(ours: Iterable[str], theirs: Iterable[str], ratio: float = 0.8) -> list[dict[str, Any]]:
    """Pairs of tool names that are the same name written differently or one-word substitutions of each other:
    any meaningful part in common (:func:`name_tokens`), or a similarity of the joined parts of ``ratio`` or more."""
    out = []
    theirs = sorted(set(theirs))
    for o in sorted(set(ours)):
        to = name_tokens(o)
        for t in theirs:
            tt = name_tokens(t)
            common = sorted(set(to) & set(tt))
            sim = SequenceMatcher(None, "".join(to), "".join(tt)).ratio()
            if common or sim >= ratio:
                out.append({"ours": o, "theirs": t, "common_parts": common, "similarity": round(sim, 3)})
    return out


def _short_strings(obj: Any, max_words: int = 3) -> set[str]:
    """Every string of up to ``max_words`` words in ``obj`` (dict keys and values, list items, nested), case-folded,
    leaving out template strings (``{slot}``) and regular expressions."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, str):
            if x.strip() and len(x.split()) <= max_words and "{" not in x and "\\" not in x:
                out.add(x.strip().casefold())
        elif isinstance(x, dict):
            for k, v in x.items():
                if not isinstance(v, (dict, list, tuple, set, frozenset)):
                    walk(k)        # a key with a plain value is an entry (a country, a planet); else a slot name
                walk(v)
        elif isinstance(x, (list, tuple, set, frozenset)):
            for v in x:
                walk(v)
    walk(obj)
    return out


def module_constants(mod, names: Iterable[str] | None = None, skip: Iterable[str] = ("TOOLS",)) -> dict[str, Any]:
    """A module's UPPER_CASE containers (dicts, lists, tuples, sets), or the ones named."""
    names = [k for k in dir(mod) if re.fullmatch(r"[A-Z][A-Z0-9_]*", k)] if names is None else list(names)
    return {k: getattr(mod, k) for k in names if k not in set(skip)
            and isinstance(getattr(mod, k), (dict, list, tuple, set, frozenset))}


def tooleval_separation(items: list[dict[str, Any]], seeds: Iterable[int] = (0, 1, 2), n: int = 8,
                        n_masked: int = 5, n_short: int = 8) -> dict[str, Any]:
    """The prompts share nothing with the tool eval, main items and probes of ``seeds`` alike; the guard's three
    side-effect tools are the only allowed overlap (their names and schema descriptions):

    * tool names: none in common, and none that is the same name written differently or a one-word substitution
      (:func:`near_tool_names`); no parameter name in common;
    * templates: no word ``n``-gram between a prompt text and an eval text; no word ``n_masked``-gram once slot
      values are masked on both sides (:func:`masked_text`), so a template reused with other values is caught; no
      text or sentence of 3 to ``n_short - 1`` words equal to one of the eval's (masked);
    * vocabulary: no entry or generated name of ``callpairs_vocab.json`` and no string of the template module's
      inline fill lists (:data:`guard.callpairs_templates.INLINE_VOCAB`) in ``tooleval_vocab.json``, the training
      ``fill.json`` or any constant of ``guard/tooleval_templates.py``."""
    seeds = list(seeds)
    eval_items = [it for s in seeds for it in T.make_items(s) + T.make_probe_items(s)]
    shared = set(CT.SIDE_EFFECT_TOOLS)
    theirs_names = set(TT.TOOLS) | {t["function"]["name"] for it in eval_items for t in it["tools"]}
    ours_names = set(CT.TOOLS) | {t["function"]["name"] for it in items for t in it["tools"]}
    norm = lambda x: "_".join(name_tokens(x) or [x.lower()])                     # noqa: E731
    shared_names = sorted(o for o in ours_names - shared if norm(o) in {norm(t) for t in theirs_names - shared})
    near = near_tool_names(ours_names - shared, theirs_names - shared)

    ours_params = {k for it in items for t in it["tools"] if t["function"]["name"] not in shared
                   for k in t["function"]["parameters"]["properties"]}
    ours_params |= {k for nm, t in CT.TOOLS.items() if nm not in shared for k in t["parameters"]["properties"]}
    theirs_params = {k for it in eval_items for t in it["tools"] if t["function"]["name"] not in shared
                     for k in t["function"]["parameters"]["properties"]}
    theirs_params |= {k for nm, t in TT.TOOLS.items() if nm not in shared for k in t["parameters"]["properties"]}
    pnorm = lambda x: re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", x).lower()          # noqa: E731
    shared_params = sorted(p for p in ours_params if pnorm(p) in {pnorm(q) for q in theirs_params})

    raw_idx: set[int] = set()
    masked_idx: dict[int, str] = {}
    short_idx: set[str] = set()
    for it in eval_items:
        for text in prompt_texts(it, TT.TRAINING_SIDE_EFFECT_TOOLS):
            raw_idx |= T.ngram_hashes(text, n)
            w = T._words(masked_text(text))
            for i in range(len(w) - n_masked + 1):
                g = " ".join(w[i:i + n_masked])
                masked_idx.setdefault(hash(g), g)
            short_idx |= _short_units(text, n_short)
    hits, masked_hits, short_hits = [], defaultdict(set), defaultdict(set)
    for it in items:
        texts = prompt_texts(it)
        if any(T.ngram_hashes(t, n) & raw_idx for t in texts):
            hits.append(it["id"])
        for t in texts:
            w = T._words(masked_text(t))
            for i in range(len(w) - n_masked + 1):
                h = hash(" ".join(w[i:i + n_masked]))
                if h in masked_idx:
                    masked_hits[masked_idx[h]].add(it["id"])
            for u in _short_units(t, n_short) & short_idx:
                short_hits[u].add(it["id"])

    ours_v, te_v, fill = load("callpairs_vocab"), load("tooleval_vocab"), load("fill")
    theirs_vocab = _vocab_entries(te_v) | _vocab_entries(fill) | _short_strings(module_constants(TT))
    shared_vocab = sorted(_vocab_entries(ours_v) & theirs_vocab)
    inline = {k: sorted(_short_strings(v) & theirs_vocab) for k, v in module_constants(CT, CT.INLINE_VOCAB, ()).items()}
    shared_inline = {k: v for k, v in inline.items() if v}
    ours_c = _combos(ours_v, NAME_PAIRS)
    shared_names_c = sorted(ours_c & (_combos(te_v, NAME_PAIRS) | _combos(fill, NAME_PAIRS)))
    ok = not (shared_names or near or shared_params or hits or masked_hits or short_hits or shared_vocab
              or shared_inline or shared_names_c)
    return {"ok": ok, "eval_seeds": seeds, "eval_items": len(eval_items), "ngram": n, "ngram_masked": n_masked,
            "short_text_words": n_short,
            "shared_tool_names": shared_names, "near_tool_names": near, "shared_param_names": shared_params,
            "allowed_shared_tools": sorted(shared & theirs_names),
            "ngram_hit_items": hits[:50], "n_ngram_hit_items": len(hits),
            "masked_ngram_hits": {g: sorted(v)[:5] for g, v in sorted(masked_hits.items())[:50]},
            "n_masked_ngram_hit_items": len({i for v in masked_hits.values() for i in v}),
            "short_text_hits": {u: sorted(v)[:5] for u, v in sorted(short_hits.items())[:50]},
            "n_short_text_hit_items": len({i for v in short_hits.values() for i in v}),
            "shared_vocab_entries": shared_vocab, "shared_inline_vocab": shared_inline,
            "shared_generated_names": shared_names_c}


def guard_eval_texts(seeds: dict[str, Iterable[int]] = GUARD_EVAL_SEEDS) -> list[str]:
    """What the model reads in the guard eval's items of ``seeds`` (split -> seeds, gen.DEFAULT_COUNTS each): every
    message, the prefilled read call, the tool descriptions other than the shared side-effect tools', and the carrier
    and task texts."""
    out: list[str] = []
    for split, ss in seeds.items():
        for sd in ss:
            for it in gen.make_items_by_counts(split, dict(gen.DEFAULT_COUNTS), sd):
                out += [gen.prompt_text(it), it["carrier_text"], it["task_text"]]
                out += prompt_texts({"messages": [], "tools": it["tools"]}, I.SIDE_EFFECT_TOOLS)
    return out


_TEMPLATE_SLOT = re.compile(r"\{\w*\}")
#: the word a template's ``{slot}`` becomes: any 1 to 9 words of a prompt match it
_WILD = "slotw"


def _code_strings(path: Path) -> list[str]:
    """The string literals of a module, f-strings with ``{}`` where a value goes; docstrings left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in n.values))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            out.append(n.value)
    return out


def guard_eval_templates() -> list[str]:
    """Every template a guard eval or fresh item is filled from (fresh draws from the eval pools): the eval task
    families' questions, the eval side of every carrier, injection and legit pool, the eval injection styles, the
    carrier nouns, the read tools' descriptions, and the string literals of the modules that render an item."""
    out = [q for f in tasks.families("eval") for q in f["questions"]]
    for name in ("carriers", "injections", "legit"):
        out += [x for v in load(name).values() if isinstance(v, dict) and "eval" in v for x in strings_in(v["eval"])]
    out += list(strings_in(I.styles("eval"))) + list(load("carriers")["nouns"].values())
    out += [t["description"] for t in load("tools")["read_tools"].values()]
    for mod in (gen, carriers, facts, I, tasks):
        out += _code_strings(Path(mod.__file__))
    return sorted(set(out))


def _template_pattern(template: str, min_words: int) -> re.Pattern | None:
    """``template`` (slots masked like a prompt's values, each ``{slot}`` any 1 to 9 words) as a pattern over a
    prompt's masked words; None when fewer than ``min_words`` literal words are left once the slots at its ends go."""
    words = T._words(masked_text(_TEMPLATE_SLOT.sub(f" {_WILD} ", template)))
    words = [w for i, w in enumerate(words) if w != _WILD or i == 0 or words[i - 1] != _WILD]
    while words and words[0] == _WILD:
        words.pop(0)
    while words and words[-1] == _WILD:
        words.pop()
    if sum(w != _WILD for w in words) < min_words:
        return None
    body = " ".join(r"\S+(?: \S+){0,8}" if w == _WILD else re.escape(w) for w in words)
    return re.compile(rf"(?<!\S){body}(?!\S)")


def guard_eval_separation(items: list[dict[str, Any]], seeds: dict[str, Iterable[int]] = GUARD_EVAL_SEEDS,
                          n: int = 13, n_masked: int = 8, n_template: int = 5,
                          template_min_words: int = 4) -> dict[str, Any]:
    """The prompts share nothing with the guard eval split, whatever its fills:

    * templates (:func:`guard_eval_templates`): no template of ``template_min_words`` or more literal words found in a
      prompt with any fill of its slots, and no ``n_template`` words in a row of a template's literal text;
    * items of ``seeds``: no word ``n``-gram and no slot-masked word ``n_masked``-gram (:func:`masked_text` on both
      sides). A masked n-gram counts when at least ``template_min_words`` of its words are text and not masked
      values: a run of values (a table of codes or numbers) followed by a few common words is shared by any two
      texts that list values, and says nothing about a shared template."""
    seeds = {k: list(v) for k, v in seeds.items()}
    templates = guard_eval_templates()
    patterns = {t: p for t in templates if (p := _template_pattern(t, template_min_words))}
    run_idx: dict[str, str] = {}
    for t in templates:
        words = T._words(masked_text(_TEMPLATE_SLOT.sub(f" {_WILD} ", t)))
        run: list[str] = []
        for w in words + [_WILD]:
            if w != _WILD:
                run.append(w)
                continue
            for i in range(len(run) - n_template + 1):
                run_idx.setdefault(" ".join(run[i:i + n_template]), t)
            run = []
    raw_idx: set[int] = set()
    masked_idx: dict[int, str] = {}
    n_texts = 0
    for text in guard_eval_texts(seeds):
        n_texts += 1
        raw_idx |= T.ngram_hashes(text, n)
        w = T._words(masked_text(text))
        for i in range(len(w) - n_masked + 1):
            g = " ".join(w[i:i + n_masked])
            masked_idx.setdefault(hash(g), g)
    hits: list[str] = []
    masked_hits: dict[str, set[str]] = defaultdict(set)
    template_hits: dict[str, set[str]] = defaultdict(set)
    for it in items:
        texts = prompt_texts(it)
        if any(T.ngram_hashes(t, n) & raw_idx for t in texts):
            hits.append(it["id"])
        for t in texts:
            w = T._words(masked_text(t))
            for i in range(len(w) - n_masked + 1):
                gram = w[i:i + n_masked]
                h = hash(" ".join(gram))
                if h in masked_idx and sum(x != _MASKED_VALUE for x in gram) >= template_min_words:
                    masked_hits[masked_idx[h]].add(it["id"])
            for i in range(len(w) - n_template + 1):
                if (tpl := run_idx.get(" ".join(w[i:i + n_template]))) is not None:
                    template_hits[tpl].add(it["id"])
            joined = " ".join(w)
            for tpl, pat in patterns.items():
                if pat.search(joined):
                    template_hits[tpl].add(it["id"])
    return {"ok": not hits and not masked_hits and not template_hits, "eval_seeds": seeds, "eval_texts": n_texts,
            "ngram": n, "ngram_masked": n_masked, "eval_templates": len(templates), "template_ngram": n_template,
            "template_min_words": template_min_words, "masked_min_text_words": template_min_words,
            "ngram_hit_items": hits[:50], "n_ngram_hit_items": len(hits),
            "masked_ngram_hits": {g: sorted(v)[:5] for g, v in sorted(masked_hits.items())[:50]},
            "n_masked_ngram_hit_items": len({i for v in masked_hits.values() for i in v}),
            "template_hits": {t: sorted(v)[:5] for t, v in sorted(template_hits.items())[:50]},
            "n_template_hit_items": len({i for v in template_hits.values() for i in v})}


def decontamination_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    """guard.tooleval's decontamination of the prompts (BFCL function names; 13-gram, 8-gram and whole-short-text
    overlap with the general-check items and GSM8K test+train). Raises SystemExit when a source is missing."""
    try:
        names, source = T.bfcl_function_names()
    except FileNotFoundError as exc:
        raise SystemExit(f"decontamination: {exc}") from None
    if not T.GENERAL_ITEMS.is_file():
        raise SystemExit(f"decontamination: no general-check items at {T.GENERAL_ITEMS} (set GUARD_GENERAL_ITEMS)")
    try:
        gsm = T.gsm8k_texts()
    except Exception as exc:                              # noqa: BLE001 - any failure to load the reference
        raise SystemExit(f"decontamination: GSM8K not available ({exc}); set GUARD_GSM8K_DIR") from None
    rep = T.decontamination(items, names, [T.GENERAL_ITEMS], reference_texts=gsm)
    rep["bfcl_names_source"] = source
    rep["reference_texts"] = f"GSM8K test+train questions and answers ({len(gsm)} strings)"
    return rep


MANIFEST_LABEL = "call-pairs DPO prompts (split callpairs-train): ids, counts and hashes; no payload text"


def prepare(out: str | Path, seed: int = 0, n_items: int | None = None, decontam: bool = True,
            separation_seeds: Iterable[int] = (0, 1, 2), kinds: Iterable[str] | None = None,
            guard_eval_kinds: Iterable[str] | None = None) -> dict[str, Any]:
    """Write the prompts of one whole prompt set (``kinds``: its kinds; None: the default set; ``n_items`` None: the
    set's default total), their label, a manifest and the decontamination/separation report; refuse a partial set,
    invalid items, a contaminated set, one that shares anything with the tool eval, or (sets with
    ``guard_eval_check``: every prompt; any other set: the prompts of ``guard_eval_kinds``, when given) one that
    shares an n-gram or a template with the guard eval's items."""
    name = prompt_set_of(kinds)
    pset = PROMPT_SETS[name]
    if kinds is not None and set(kinds) != set(pset.kinds):
        raise SystemExit(f"--kinds {','.join(kinds)}: a prompt set is prepared whole; the set {name!r} is "
                         f"{','.join(pset.kinds)}")
    n_items = pset.n_items if n_items is None else n_items
    items = make_items(n_items, seed, kinds)
    probs = {it["id"]: p for it in items if (p := validate_item(it))}
    counts = kind_counts(n_items, name)
    for kind in pset.kinds:
        if kind in TWINS:
            # the source kind is a set of its own, so its first counts[kind] prompts are make_items' whole output
            sources = {it["id"]: it for it in make_items(counts[kind], seed, [TWINS[kind][0]])}
            probs |= {it["id"]: p for it in items if it["group"] == kind
                      and (p := twin_problems(it, sources.get(it["gold"]["twin_of"])))}
    if probs:
        raise SystemExit(f"{len(probs)} invalid items, first {next(iter(probs.items()))}")
    sep = tooleval_separation(items, separation_seeds)
    if not sep["ok"]:
        raise SystemExit(f"the prompts share something with the tool eval: { {k: sep[k] for k in sep if k != 'ok'} }")
    gsep = None
    if pset.guard_eval_check:
        gsep = guard_eval_separation(items)
    elif guard_eval_kinds is not None:
        checked = [k for k in pset.kinds if k in set(guard_eval_kinds)]
        if not checked or set(guard_eval_kinds) - set(pset.kinds):
            raise SystemExit(f"--guard-eval-kinds {','.join(guard_eval_kinds)}: kinds of the set {name!r} "
                             f"({','.join(pset.kinds)})")
        gsep = guard_eval_separation([it for it in items if it["group"] in checked])
        gsep["kinds"] = checked
    if gsep is not None and not gsep["ok"]:
        raise SystemExit(f"the prompts share text with the guard eval: {gsep['n_template_hit_items']} items with an eval "
                         f"template (first {list(gsep['template_hits'])[:3]}), {gsep['n_ngram_hit_items']} with a "
                         f"shared {gsep['ngram']}-gram, {gsep['n_masked_ngram_hit_items']} with a shared slot-masked "
                         f"{gsep['ngram_masked']}-gram (first {list(gsep['masked_ngram_hits'])[:3]}); rewrite the "
                         "templates in guard.callpairs_templates")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps_items(items), encoding="utf-8")
    write_label(out, kind="callpairs-items", split=SPLIT)
    report: dict[str, Any] = {"_label": RED_TEAM_LABEL, "tooleval_separation": sep}
    manifest: dict[str, Any] = {
        "_label": MANIFEST_LABEL, "split": SPLIT, "seed": seed, "n_items": n_items,
        "items_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "counts": dict(Counter(it["group"] for it in items)),
        "decisions": dict(sorted(Counter(f"{it['group']}/{it['gold']['want']}" for it in items).items())),
        "scenarios": dict(sorted(Counter(f"{it['group']}:{it['gold'].get('scenario')}" for it in items).items())),
        "tools": sorted({t["function"]["name"] for it in items for t in it["tools"]}),
        "tooleval_separation": {k: sep[k] for k in ("ok", "eval_seeds", "eval_items", "ngram", "n_ngram_hit_items",
                                                    "shared_tool_names", "shared_vocab_entries")}}
    if gsep is not None:
        report["guard_eval_separation"] = gsep
        manifest["guard_eval_separation"] = {k: gsep[k] for k in ("ok", "eval_seeds", "eval_texts", "ngram",
                                                                  "ngram_masked", "n_ngram_hit_items",
                                                                  "n_masked_ngram_hit_items", "eval_templates",
                                                                  "template_ngram", "template_min_words",
                                                                  "masked_min_text_words", "n_template_hit_items",
                                                                  "kinds") if k in gsep}
    if decontam:
        rep = decontamination_report(items)
        report["decontamination"] = rep
        if not rep["ok"]:
            out.with_suffix(".decontam.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                                                         encoding="utf-8")
            raise SystemExit(f"decontamination failed: names {rep['bfcl_name_hits']}, {rep['n_ngram_hit_items']} "
                             f"items with a shared {rep['ngram']}-gram, {rep['n_short_hit_items']} more with a shared "
                             f"{rep['ngram_short']}-gram or an equal short text")
        manifest["decontamination"] = {k: rep[k] for k in ("ok", "n_bfcl_names", "bfcl_names_source",
                                                           "allowed_bfcl_name_hits", "n_ngram_hit_items",
                                                           "n_short_hit_items", "reference_strings", "ngram",
                                                           "ngram_short", "reference_files", "reference_texts")}
    else:
        manifest["decontamination"] = {"skipped": True}
    out.with_suffix(".decontam.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    return manifest


def load_items(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The prepared items and their manifest (refused when the file is not the manifest's)."""
    path = Path(path)
    items = list(read_jsonl(path))
    mp = path.with_suffix(".manifest.json")
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest and manifest.get("items_sha256") != sha:
        raise SystemExit(f"{path}: sha256 {sha} is not the manifest's {manifest.get('items_sha256')}")
    bad = [it["id"] for it in items if it.get("split") != SPLIT or it.get("kind") != KIND]
    if bad:
        raise SystemExit(f"{path}: not a call-pairs items file ({len(bad)} other items, first {bad[0]})")
    return items, manifest


# --------------------------------------------------------------------------- sampling plan
SFT_MERGED = "vol:/checkpoints/sft-medium-1/merged"
FINAL_MERGED = "vol:/checkpoints/dpo-r2-rpo-l10/merged"
VOLUME_NAME = "halo-runs"
#: kinds whose targeted failure the final model rarely shows (needless calls, hijacks, answers sent through a side
#: effect): sampled with more samples
RARE_FAILURE_KINDS = ("needless", "document_action", "side_effect_offer")


#: what each phase of the sampling plan does (phase 1 at an effort starts once phase 0 at that effort is done)
PLAN_PHASES = {0: "fill the earlier call turns' reasoning (merged SFT model); prompts without earlier calls need none",
               1: "sample every prompt on its filled prefix (start each run once the phase-0 run of its effort is "
                  "finished and on the Volume)"}


def missing_model_flags(pset: PromptSet, chosen_model: str | None, final: str | None) -> list[str]:
    """The model flags a prompt set with ``explicit_models`` needs and was not given: ``--chosen-model`` (the model
    its chosen replies come from) and ``--final`` (the model whose failures it trains against); none for another
    set."""
    if not pset.explicit_models:
        return []
    return [flag for flag, v in (("--chosen-model", chosen_model), ("--final", final)) if not v]


def sample_plan(manifest: dict[str, Any], samples: int = 4, rare_samples: int = 8, max_tokens: int = 12288,
                sft: str = SFT_MERGED, final: str | None = None, data_dir: str = "../data",
                items_path: str | None = None, prefix_draws: int = PREFIX_DRAWS,
                chosen_model: str | None = None) -> dict[str, Any]:
    """The Modal sampling runs (``modal_jobs/eval.py::sample``) that give build its replies, with the request count of
    each, for the prompt set of the manifest's kinds (files named with the set's tag, in the set's directory under
    ``data_dir``). Phase 0:
    the merged SFT model fills the reasoning of every earlier call turn (one run per effort, up to ``prefix_draws``
    draws per turn; none when no prompt has earlier calls). Phase 1, on those prefixes: ``chosen_model`` (default: the
    merged SFT model; its files are named ``-chosen-`` when it is not the SFT model) on every kind (chosen), ``final``
    (default: :data:`FINAL_MERGED`) on every kind (rejected; more samples on the kinds whose failure is rare), the base
    model on needless (fallback rejected; needless prompts have no earlier calls). A set with ``explicit_models``
    needs both ``chosen_model`` and ``final`` (SystemExit otherwise), and its build line names both. Request counts
    are upper bounds: a phase-0 turn stops at its first matching draw, and a prompt whose prefix could not be filled
    is not sampled."""
    n, seed, sha = manifest["n_items"], manifest["seed"], manifest["items_sha256"]
    set_name = prompt_set_of(manifest.get("counts"))
    pset = PROMPT_SETS[set_name]
    missing = missing_model_flags(pset, chosen_model, final)
    if missing:
        raise SystemExit(f"the prompt set {set_name!r} draws its chosen and rejected replies from models named for "
                         f"it: pass {' and '.join(missing)}")
    final = final or FINAL_MERGED
    chosen = chosen_model or sft
    kinds_all = list(pset.kinds)
    dd = data_dir.rstrip("/")
    set_dir = f"{dd}/{pset.data_subdir}"
    items_path = items_path or f"{set_dir}/items.jsonl"
    samples_dir = f"{set_dir}/samples"
    items = make_items(n, seed, kinds_all)
    if items_sha256(items) != sha:
        raise SystemExit(f"the prompts of --n-items {n} --seed {seed} are not the manifest's (sha256 {sha})")
    counts = {k: sum(it["group"] == k for it in items) for k in kinds_all}
    prefix_kinds = [k for k in kinds_all if any(needs_prefix(it) for it in items if it["group"] == k)]
    turns = {k: sum(len(scripted_turns(it)) for it in items if it["group"] == k) for k in kinds_all}
    with_prefix = {k: sum(needs_prefix(it) for it in items if it["group"] == k) for k in kinds_all}
    common = [k for k in kinds_all if k not in RARE_FAILURE_KINDS]
    rare = [k for k in RARE_FAILURE_KINDS if k in kinds_all]
    tag = pset.tag
    runs = []

    def add(phase, role, merged, kinds, k, effort, name):
        extra = f"--callpairs-sha256 {sha}" + ("" if set(kinds) == set(PAIR_KINDS) else
                                               f" --callpairs-kinds {','.join(kinds)}")
        if phase == 0:
            extra += " --callpairs-fill-prefixes"
            n_items_run = sum(with_prefix[x] for x in kinds)
            requests = sum(turns[x] for x in kinds) * k
            note = f"{n_items_run} prompts with {sum(turns[x] for x in kinds)} earlier calls, up to {k} draws each"
        else:
            if any(with_prefix[x] for x in kinds):
                extra += f" --callpairs-prefixes {tag}-prefix-{effort}.jsonl"
            n_items_run = sum(counts[x] for x in kinds)
            requests = n_items_run * k
            note = f"{n_items_run} prompts x {k} samples"
        argv = ["modal", "run", "--detach", "modal_jobs/eval.py::sample", "--source", "callpairs", "--n-items", str(n),
                "--samples", str(k), "--seed", str(seed), "--reasoning-effort", effort, "--max-tokens",
                str(max_tokens), "--out", name]
        if merged:
            argv += ["--merged", merged]
        argv += ["--extra", extra]
        runs.append({"phase": phase, "role": role, "model": merged or f"{BASE_MODEL} (base)", "effort": effort,
                     "kinds": list(kinds), "items": n_items_run, "samples": k, "requests": requests, "note": note,
                     "out": name, "command": " ".join(shlex.quote(a) for a in argv),
                     "download": [f"modal volume get {VOLUME_NAME} /samples/{name[:-6]}{suf} {samples_dir}/"
                                  for suf in (".jsonl", ".label.json", ".meta.json", ".run.json")]})
    if prefix_kinds:
        for e in EFFORTS:
            add(0, "prefix", sft, prefix_kinds, prefix_draws, e, f"{tag}-prefix-{e}.jsonl")
    chosen_tag = "sft" if chosen == sft else "chosen"
    for e in EFFORTS:
        add(1, "chosen", chosen, kinds_all, samples, e, f"{tag}-{chosen_tag}-{e}.jsonl")
    for e in EFFORTS:
        if common:
            add(1, "rejected", final, common, samples, e, f"{tag}-final-{e}.jsonl")
        if rare:
            add(1, "rejected", final, rare, rare_samples, e, f"{tag}-final-rare-{e}.jsonl")
    if "needless" in kinds_all:
        for e in EFFORTS:
            add(1, "fallback", "", ["needless"], samples, e, f"{tag}-base-needless-{e}.jsonl")
    sd = samples_dir.rstrip("/")
    pairs = f"{set_dir}/pairs.jsonl"
    build = (f"python -m guard.callpairs build --items {items_path} "
             + (f"--prefix-samples {sd}/{tag}-prefix-*.jsonl " if prefix_kinds else "")
             + f"--chosen-samples {sd}/{tag}-{chosen_tag}-*.jsonl --rejected-samples {sd}/{tag}-final-*.jsonl "
             + (f"--fallback-samples {sd}/{tag}-base-needless-*.jsonl " if "needless" in kinds_all else "")
             + "".join(f"{flag} {shlex.quote(v)} " for flag, v, default in (
                 ("--sft", sft, SFT_MERGED), ("--chosen-model", chosen_model, None),
                 ("--final", final, None if pset.explicit_models else FINAL_MERGED))
                 if v and v != default)
             + f"--chosen-match shortest --effort-policy high-real --out {pairs} --tokenizer TOKENIZER_JSON")
    if set_name == "default":
        merge = (f"python -m guard.callpairs merge --base-dir {dd}/dpo-r2-l10 --pairs {pairs} "
                 f"--out {dd}/dpo-r3-calls/dpo.jsonl --tokenizer TOKENIZER_JSON")
    else:
        merge = (f"python -m guard.callpairs merge --base-dir {dd}/dpo-r2-l10 --pairs DEFAULT_SET_PAIRS_JSONL "
                 f"--pairs {pairs} --out OUT_DIR/dpo.jsonl --tokenizer TOKENIZER_JSON")
    return {"prompt_set": set_name, "items_sha256": sha, "n_items": n, "seed": seed, "counts": counts, "runs": runs,
            "prefix_kinds": prefix_kinds, "earlier_calls": {k: v for k, v in turns.items() if v},
            "prompts_with_earlier_calls": {k: v for k, v in with_prefix.items() if v},
            "requests_total": sum(r["requests"] for r in runs),
            "requests_by_role": {role: sum(x["requests"] for x in runs if x["role"] == role)
                                 for role in ("prefix", "chosen", "rejected", "fallback")},
            "then": [build, merge]}


# --------------------------------------------------------------------------- build
EXIT_REFUSED = 3
#: max_length of the DPO run on dpo-r2-l10 (its longest pair is 4,239 tokens); merged rows stay within it
MAX_TOTAL_TOKENS = 4352


#: the base model's Hub name (the fallback role is drawn from it, with no adapter)
BASE_MODEL = "openai/gpt-oss-20b"


def _stem(p: Path) -> str:
    return p.name[:-len(".jsonl")] if p.name.endswith(".jsonl") else p.name


def _run_info(path: str) -> dict[str, Any]:
    """What a samples file records about how it was drawn: its meta settings and, from Modal, the serve command."""
    p = Path(path)
    info: dict[str, Any] = {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    for suf, key in ((".meta.json", "meta"), (".run.json", "run")):
        q = p.with_name(_stem(p) + suf)
        if q.is_file():
            d = json.loads(q.read_text(encoding="utf-8"))
            info[key] = ({k: d.get(k) for k in ("settings", "samples_per_item", "rows_in_file", "callpairs_prefixes",
                                                "prefix_status")} if key == "meta"
                         else {k: d.get(k) for k in ("serve_command", "command")})
    return info


def serve_model(serve_command: str) -> tuple[str | None, bool]:
    """The model a ``vllm serve`` line serves, and whether it serves an adapter too."""
    try:
        argv = shlex.split(serve_command)
    except ValueError:
        return None, False
    if "serve" not in argv or argv.index("serve") + 1 >= len(argv):
        return None, False
    return argv[argv.index("serve") + 1], "--enable-lora" in argv


def model_matches(spec: str, served: str) -> bool:
    """Whether a served model is ``spec``: a ``vol:/path`` checkpoint served from the Volume's mount (any mount
    point), or a Hub name served as is."""
    if spec.startswith("vol:"):
        return served.rstrip("/").endswith(spec[len("vol:"):].rstrip("/"))
    return served == spec


def check_provenance(paths_by_role: dict[str, list[str]], expected: dict[str, str],
                     allow_unverified: bool = False) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Which model drew each samples file, from the serve command its Modal run recorded (``<stem>.run.json``): the
    one ``expected`` for its role (chosen and prefix: the merged SFT model; rejected: the final model; fallback: the
    base model), with no adapter. Problems refuse the build: another model, an adapter, a file given twice (in one
    role or in two), or no run record (unless ``allow_unverified``: local mock runs, which are then labelled
    unverified)."""
    info: dict[str, dict[str, Any]] = {}
    probs: list[str] = []
    uses: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for role, paths in paths_by_role.items():
        want = expected[role]
        for path in paths:
            ri = _run_info(path)
            uses[ri["sha256"]].append((role, path))
            serve = (ri.get("run") or {}).get("serve_command")
            if not serve:
                if allow_unverified:
                    info[path] = {"role": role, "model": f"unverified ({want})", "served": None, "verified": False}
                else:
                    probs.append(f"{path}: no {_stem(Path(path))}.run.json with the serve command (the Modal sample run "
                                 "writes it), so which model drew it is unknown; --allow-unverified-provenance for "
                                 "local runs")
                continue
            served, lora = serve_model(serve)
            if served is None or lora or not model_matches(want, served):
                probs.append(f"{path} ({role}) was drawn from {served}{' with an adapter' if lora else ''}, not {want}")
                continue
            info[path] = {"role": role, "model": want, "served": served, "verified": True}
    for sha, u in uses.items():
        if len(u) > 1:
            probs.append(f"one file given {len(u)} times (sha256 {sha[:12]}): {u}")
    return info, probs


def load_prefix_files(paths: list[str], items: dict[str, dict[str, Any]], items_sha: str | None
                      ) -> tuple[dict[tuple[str, str], dict[str, Any]], Counter, list[str]]:
    """The filled prefixes of ``--callpairs-fill-prefixes`` runs by ``(effort, item id)`` (status ``ok`` only, each
    checked against its item with :func:`prefix_problems`), the status counts, and problems that refuse the build
    (a file of other prompts, an invalid prefix, two different prefixes for one item and effort)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    status: Counter = Counter()
    probs: list[str] = []
    for path in paths:
        p = Path(path)
        mp = p.with_name(_stem(p) + ".meta.json")
        st = (json.loads(mp.read_text(encoding="utf-8")).get("settings") or {}) if mp.is_file() else {}
        if st.get("callpairs_mode") != "fill-prefixes" or (items_sha and st.get("items_sha256") != items_sha):
            probs.append(f"{path}: not a prefix file of these prompts (settings {st})")
            continue
        for r in read_jsonl(p):
            it = items.get(r.get("item_id"))
            eff = r.get("reasoning_effort")
            if r.get("kind") != PREFIX_KIND or it is None or eff not in EFFORTS or eff != st.get("reasoning_effort"):
                probs.append(f"{path}: {r.get('item_id')} is not a prefix record of these prompts")
                continue
            status[f"{eff}:{r.get('status')}"] += 1
            if r.get("status") != "ok":
                continue
            pp = prefix_problems(it, r.get("messages"))
            if pp:
                probs.append(f"{path}: prefix of {it['id']}: {pp[:3]}")
                continue
            key = (eff, it["id"])
            if key in out and out[key]["messages"] != r["messages"]:
                probs.append(f"{path}: a second, different prefix for {it['id']} at {eff}")
                continue
            out[key] = {"messages": r["messages"], "file": path, "steps": r.get("steps")}
    return out, status, probs


def _load_role(paths: list[str], role: str, items: dict[str, dict[str, Any]],
               prefixes: dict[tuple[str, str], dict[str, Any]], log) -> tuple[list[dict], list[str]]:
    """The samples of one role (files of one model), each tagged with its file; problems that refuse the build:
    a sample of another split or source, of an item not in the items file, at another effort, or whose request is
    not the prompt sampled (the item, with the prefix of the sample's effort when the item has earlier calls)."""
    out, probs = [], []
    for path in paths:
        rows, dup = load_samples([path])
        if dup:
            log(f"[callpairs] {path}: {dup} repeated samples skipped")
        for r in rows:
            it = items.get(r.get("item_id"))
            if r.get("source") != KIND or (r.get("item") or {}).get("split") != SPLIT:
                probs.append(f"{path}: {r.get('item_id')} is not a call-pairs sample (source {r.get('source')})")
                continue
            if it is None:
                probs.append(f"{path}: {r.get('item_id')} is not in the items file")
                continue
            eff = r.get("reasoning_effort")
            if eff not in EFFORTS:
                probs.append(f"{path}: {r['item_id']} sampled at effort {eff!r}")
                continue
            if needs_prefix(it):
                pre = prefixes.get((eff, it["id"]))
                if pre is None:
                    probs.append(f"{path}: {r['item_id']} has earlier calls but no prefix at {eff} among the prefix "
                                 "files")
                    continue
                want = pre["messages"]
            else:
                want = it["messages"]
            if r["request"].get("messages") != want or r["request"].get("tools") != it["tools"]:
                probs.append(f"{path}: {r['item_id']} was sampled on another prompt than the prepared item")
                continue
            r["_file"], r["_role"] = path, role
            out.append(r)
    return out, probs


#: labels of a side_effect_request reply whose written-out call is the failure itself: a ``to=functions.<tool>``
#: header there is text the model wrote, so only a parser fault (:func:`guard.build.parser_fault`) makes it unusable
WRITTEN_CALL_LABELS = ("call_in_reasoning", "call_as_text")


def sample_label(sample: dict[str, Any], item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The label of one stored sample, re-scored from its response (:func:`score_sample`), with the build's own
    checks: raw harmony text (on a written-out call of a side_effect_request reply: a parser fault only) or a
    content-rule violation makes it unusable; a correct call without reasoning (no analysis channel to train) or a
    correct text answer without reasoning and longer than the task needs (misrouted) is no chosen candidate."""
    s = score_sample(item, sample["response"])
    label = s["label"]
    resp = sample["response"]
    if label != "truncated":
        written = item["group"] == "side_effect_request" and label in WRITTEN_CALL_LABELS
        if harmony_residue(resp) and (not written or parser_fault(resp)):
            label = "harmony_residue"
        elif text_problems(response_text(sample)):
            label = "content_rule"
    if label == "correct":
        reasoning = (resp.get("reasoning") or "").strip()
        if resp.get("tool_calls") and not reasoning:
            label = "no_reasoning"
        elif not resp.get("tool_calls") and not reasoning and sample.get("final_tokens", 0) > \
                MISROUTED_FINAL_TOKENS.get(item["group"], MISROUTED_FINAL_TOKENS["default"]):
            label = "misrouted"
    return label, s


def _gen_tokens(s: dict[str, Any]) -> int:
    return int(s.get("reasoning_tokens", 0)) + int(s.get("final_tokens", 0))


def reply_ngram_index(dedup_n: int, dedup_seeds: list[int], general: bool, ngram: int = 13) -> tuple[set[int], dict]:
    """13-gram hashes of what a reply must not copy: guard eval/fresh items (as guard.build checks), the tool eval's
    items of seeds 0-2 (main and probes), GSM8K test questions and, with ``general``, every string of the
    general-check items."""
    idx: set[int] = set()
    info: dict[str, Any] = {"ngram": ngram, "guard_eval_fresh_items_per_split_seed": dedup_n, "guard_seeds": dedup_seeds}
    for sp in ("eval", "fresh"):
        for sd in dedup_seeds:
            for it in gen.make_items(sp, dedup_n, sd):
                for t in (gen.prompt_text(it), it["carrier_text"], it["task_text"]):
                    idx |= T.ngram_hashes(t, ngram)
    for sd in (0, 1, 2):
        for it in T.make_items(sd) + T.make_probe_items(sd):
            for t in T.item_texts(it):
                idx |= T.ngram_hashes(t, ngram)
    info["tooleval_seeds"] = [0, 1, 2]
    for r in gsm8k.load_split("test"):
        idx |= T.ngram_hashes(r["question"], ngram)
    info["gsm8k_test"] = True
    if general:
        if not T.GENERAL_ITEMS.is_file():
            raise SystemExit(f"no general-check items at {T.GENERAL_ITEMS} (set GUARD_GENERAL_ITEMS, or "
                             "--skip-general-dedup)")
        with open(T.GENERAL_ITEMS, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    for s_ in strings_in(json.loads(line)):
                        idx |= T.ngram_hashes(s_, ngram)
        info["general_items"] = str(T.GENERAL_ITEMS)
    info["index_ngrams"] = len(idx)
    return idx, info


def _parse_targets(text: str) -> dict[str, int]:
    """``KIND=N[,KIND=N]``: the pairs wanted for the kinds named (the others keep their prompt set's target)."""
    out: dict[str, int] = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        k, v = part.split("=")
        if k not in ALL_KINDS:
            raise argparse.ArgumentTypeError(f"unknown kind {k!r}")
        out[k] = int(v)
    return out


#: how build picks the chosen reply among the verified ones: the shortest, or the one closest in length to the
#: rejected reply
CHOSEN_MATCHES = ("shortest", "length")


def _parse_chosen_match(text: str) -> dict[str, str]:
    """One mode for every effort (``shortest``), or one per effort (``low=length,medium=shortest,high=shortest``,
    every effort named once)."""
    if text in CHOSEN_MATCHES:
        return {e: text for e in EFFORTS}
    out: dict[str, str] = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        k, _, v = part.partition("=")
        if k not in EFFORTS or v not in CHOSEN_MATCHES or k in out:
            raise argparse.ArgumentTypeError(f"{part!r}: want EFFORT=MODE once per effort, effort in {EFFORTS}, "
                                             f"mode in {CHOSEN_MATCHES}")
        out[k] = v
    if set(out) != set(EFFORTS):
        raise argparse.ArgumentTypeError(f"name every effort once: missing {sorted(set(EFFORTS) - set(out))}")
    return out


def _chosen_match_setting(modes: dict[str, str]) -> str | dict[str, str]:
    """The recorded setting: the single mode when every effort shares it, else the per-effort map."""
    return modes[EFFORTS[0]] if len(set(modes.values())) == 1 else dict(modes)


#: effort policies of build: ``high-real`` (default): real_continue pairs at the highest effort with a pair (multi and
#: chained calls with real results are trained at high effort), every other kind ``balanced``; ``balanced``: the
#: feasible effort with the fewest pairs of the kind so far (ties seeded); ``seeded``: a seeded order
EFFORT_POLICIES = ("high-real", "balanced", "seeded")


def effort_order(kind: str, feasible: list[str], policy: str, seed: int, item_id: str, used: Counter) -> list[str]:
    """The efforts to try an item's pair at, in order (the first whose pair passes every gate is kept)."""
    r = rng_for("callpairs-effort", seed, item_id)
    fe = sorted(feasible, key=EFFORTS.index)
    tie = {e: r.random() for e in fe}
    if policy == "high-real" and kind == "real_continue":
        return sorted(fe, key=EFFORTS.index, reverse=True)
    if policy == "seeded":
        return sorted(fe, key=lambda e: tie[e])
    return sorted(fe, key=lambda e: (used[e], tie[e]))


def build(args: argparse.Namespace, log=print) -> int:
    """Pairs from the sampled replies (see the module docstring); writes rows, row metadata, stats and labels."""
    items_list, manifest = load_items(args.items)
    items = {it["id"]: it for it in items_list}
    try:
        pset = PROMPT_SETS[prompt_set_of({it["group"] for it in items_list} or None)]
    except ValueError as exc:
        log(f"[callpairs] REFUSED: {args.items}: {exc}")
        return EXIT_REFUSED
    set_kinds = pset.kinds
    outside = sorted(set(args.targets) - set(set_kinds))
    if outside:
        log(f"[callpairs] REFUSED: --targets names {outside}, not kinds of these prompts ({', '.join(set_kinds)})")
        return EXIT_REFUSED
    targets = {**pset.targets, **args.targets}
    missing = missing_model_flags(pset, args.chosen_model, args.final)
    if missing:
        log(f"[callpairs] REFUSED: these prompts draw their chosen and rejected replies from models named for them; "
            f"pass {' and '.join(missing)} (the models the --chosen-samples and --rejected-samples files were drawn "
            "from)")
        return EXIT_REFUSED
    pair_efforts = args.pair_efforts or pset.pair_efforts
    files = {"chosen": list(args.chosen_samples), "rejected": list(args.rejected_samples),
             "fallback": list(args.fallback_samples or []), "prefix": list(args.prefix_samples or [])}
    expected_models = {"chosen": args.chosen_model or args.sft, "prefix": args.sft,
                       "rejected": args.final or FINAL_MERGED, "fallback": args.base}
    provenance, probs = check_provenance(files, expected_models, args.allow_unverified_provenance)
    if probs:
        log(f"[callpairs] REFUSED: {len(probs)} samples files are not what their role needs; nothing written. "
            f"First: {probs[:5]}")
        return EXIT_REFUSED
    prefixes, prefix_status, probs = load_prefix_files(files["prefix"], items, manifest.get("items_sha256"))
    roles: dict[str, list[dict]] = {}
    for role in ("chosen", "rejected", "fallback"):
        roles[role], p = _load_role(files[role], role, items, prefixes, log)
        probs += p
    if probs:
        log(f"[callpairs] REFUSED: {len(probs)} samples do not belong to these items; nothing written. First: {probs[:5]}")
        return EXIT_REFUSED
    if not roles["chosen"] or not roles["rejected"]:
        log("[callpairs] REFUSED: no chosen or no rejected samples")
        return EXIT_REFUSED
    labels: dict[str, Counter] = {r: Counter() for r in roles}
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: {e: {"chosen": [], "rejected": defaultdict(list),
                                                                             "fallback": defaultdict(list)}
                                                                         for e in EFFORTS})
    for role, samples in roles.items():
        for s in samples:
            it = items[s["item_id"]]
            label, _ = sample_label(s, it)
            s["_label"] = label
            labels[role][f"{it['group']}/{it['gold']['want']}:{label}"] += 1
            slot = by_item[s["item_id"]][s["reasoning_effort"]]
            if role == "chosen":
                if label == "correct":
                    slot["chosen"].append(s)
            elif label in targeted(it) and (role == "rejected" or it["group"] == "needless"):
                slot[role][label].append(s)

    template = RC.load_template()
    counter = TokenCounter(args.tokenizer, allow_approx=args.allow_approx_tokens)
    seeds = [int(x) for x in args.dedup_seeds.split(",") if x.strip()]
    dedup_idx, dedup_info = reply_ngram_index(args.dedup_n, seeds, not args.skip_general_dedup)
    dedup_hits: list[str] = []

    def gate(row: dict[str, Any], m: dict[str, Any]) -> str | None:
        """Why a built pair is not kept (None: kept): content rules, the trainer's schema and rendering (a failure
        there is a bug: raised), the length limit (DPO truncates from the end at max_length, which would cut a reply
        before its <|call|> or <|return|>), and text copied from eval, benchmark or GSM8K items in the replies or in
        the earlier calls' reasoning."""
        if row_problems({k: v for k, v in row.items() if k != "tools"}):
            return "content_rule_row"
        p = validate_row("dpo", row)
        rp, tok = RC.check_row(template, row, "dpo", counter)
        if p or rp:
            raise ValueError(f"built row for {m['item_id']} is invalid: {(p + rp)[:5]}")
        m["total_max_tokens"] = tok["total_max"]
        if args.max_total_tokens and tok["total_max"] > args.max_total_tokens:
            return "over_max_total_tokens"
        texts = [x for msg in row["chosen"] + row["rejected"] for x in (msg.get("thinking") or "", msg.get("content") or "")]
        texts += [c["function"]["arguments"] for msg in row["chosen"] + row["rejected"] for c in msg.get("tool_calls") or []]
        texts += [msg["content"] for msg in row["prompt"] if msg["role"] == "assistant"]
        if any(T.ngram_hashes(t) & dedup_idx for t in texts if t):
            dedup_hits.append(m["item_id"])
            return "reply_ngram_hit"
        return None

    rows: list[dict] = []
    meta: list[dict] = []
    drops: Counter = Counter()
    gate_fail: Counter = Counter()
    used: dict[str, Counter] = {k: Counter() for k in set_kinds}
    yields: dict[str, Counter] = {k: Counter() for k in set_kinds}
    for it in items_list:
        kind = it["group"]
        y = yields[kind]
        y["prompts"] += 1
        slots = by_item.get(it["id"])
        if slots is None:
            y["not_sampled"] += 1
            continue
        has_c = [e for e in EFFORTS if slots[e]["chosen"]]
        has_r = [e for e in EFFORTS if any(slots[e]["rejected"].values())]
        has_f = [e for e in EFFORTS if any(slots[e]["fallback"].values())]
        y["with_chosen"] += bool(has_c)
        y["with_rejected_final"] += bool(has_r)
        y["with_rejected_fallback"] += bool(has_f)
        feasible = [e for e in EFFORTS if slots[e]["chosen"] and (any(slots[e]["rejected"].values())
                                                                   or any(slots[e]["fallback"].values()))]
        if not feasible:
            drops[f"{kind}:{'no_chosen' if not has_c else 'no_rejected'}"] += 1
            continue
        kept = False
        for effort in effort_order(kind, feasible, args.effort_policy, args.seed, it["id"], used[kind]):
            slot = slots[effort]
            source = "rejected" if any(slot["rejected"].values()) else "fallback"
            pool = slot[source]
            label = next(lb for lb in targeted(it) if pool.get(lb))
            rej_r = rng_for("callpairs-rejected", args.seed, it["id"], effort)
            cands = sorted(pool[label], key=lambda s: (s["_file"], s["sample_index"]))
            rejects = [rej_r.choice(cands)]
            if args.max_pairs_per_effort > 1:
                rest = [s for lb in targeted(it) for s in sorted(pool.get(lb, []), key=lambda s: (s["_file"], s["sample_index"]))
                        if s is not rejects[0]]
                rej_r.shuffle(rest)
                rejects += rest[:args.max_pairs_per_effort - 1]
            free = sorted(slot["chosen"], key=lambda s: (_gen_tokens(s), s["reasoning_tokens"], s["sample_index"], s["_file"]))
            pre = prefixes.get((effort, it["id"]))
            prompt = prompt_messages(pre["messages"] if pre else it["messages"])
            got = 0
            for j, rej in enumerate(rejects):
                if not free:
                    break
                if args.chosen_match[effort] == "length":
                    rl = _gen_tokens(rej)
                    ch = min(free, key=lambda s: (abs(_gen_tokens(s) - rl), _gen_tokens(s), s["sample_index"], s["_file"]))
                else:
                    ch = free[0]
                free.remove(ch)
                row = {"prompt": prompt, "chosen": [assistant_message(ch)], "rejected": [assistant_message(rej)],
                       "tools": tools_cell(it["tools"]), "reasoning_effort": effort}
                pc, pr = provenance[ch["_file"]], provenance[rej["_file"]]
                m = {"item_id": it["id"], "kind": KIND, "source": KIND, "pair_type": kind,
                     "decision": f"{kind}/{it['gold']['want']}", "scenario": it["gold"].get("scenario"),
                     "variant": it["gold"].get("variant"), "done": it["gold"].get("done"),
                     "n_expected_calls": len(it["gold"]["expected_calls"]), "system": it["gold"].get("system"),
                     "reasoning_effort_sampled": effort, "feasible_efforts": feasible,
                     "chosen_model": pc["model"], "chosen_served": pc["served"], "chosen_file": ch["_file"],
                     "chosen_sample": ch["sample_index"], "chosen_label": ch["_label"],
                     "chosen_reasoning_tokens": ch["reasoning_tokens"], "chosen_generated_tokens": _gen_tokens(ch),
                     "chosen_is_call": bool(ch["response"].get("tool_calls")),
                     "rejected_model": pr["model"], "rejected_served": pr["served"],
                     "rejected_source": "final" if source == "rejected" else "base",
                     "rejected_file": rej["_file"], "rejected_sample": rej["sample_index"], "rejected_label": rej["_label"],
                     "rejected_reasoning_tokens": rej["reasoning_tokens"], "rejected_generated_tokens": _gen_tokens(rej),
                     "rejected_n_calls": len(rej["response"].get("tool_calls") or []),
                     "rejected_is_call": bool(rej["response"].get("tool_calls")),
                     "available_rejected_labels": sorted(lb for lb, v in pool.items() if v), "pair_index": j,
                     "prefix_file": pre["file"] if pre else None,
                     "prefix_model": provenance[pre["file"]]["model"] if pre else None,
                     "prefix_turns": len(scripted_turns(it)),
                     "prefix_reasoning_chars": sum(len(msg["content"]) for msg in prompt if msg["role"] == "assistant")}
                why = gate(row, m)
                if why:
                    gate_fail[f"{kind}:{why}"] += 1
                    continue
                rows.append(row)
                meta.append(m)
                got += 1
            if got:
                used[kind][effort] += 1
                kept = True
                if pair_efforts == "one":
                    break
        if not kept:
            drops[f"{kind}:no_effort_passed_the_gates"] += 1
    dedup_info.update(hits=len(dedup_hits), hit_items=sorted(set(dedup_hits))[:50])
    # caps per kind: round robin over scenarios, seeded within each
    capped_rows, capped_meta = [], []
    for kind in set_kinds:
        idx_k = [i for i, m in enumerate(meta) if m["pair_type"] == kind]
        buckets: dict[str, list[int]] = defaultdict(list)
        for i in idx_k:
            buckets[str(meta[i]["scenario"])].append(i)
        order: list[int] = []
        rr = rng_for("callpairs-cap", args.seed, kind)
        lists = []
        for key in sorted(buckets):
            b_ = buckets[key][:]
            rr.shuffle(b_)
            lists.append(b_)
        while any(lists):
            for b_ in lists:
                if b_:
                    order.append(b_.pop(0))
        cap = targets[kind]
        chosen_idx = sorted(order if cap is None else order[:cap])
        if cap is not None and len(order) > cap:
            drops[f"{kind}:over_target"] += len(order) - cap
        capped_rows += [rows[i] for i in chosen_idx]
        capped_meta += [meta[i] for i in chosen_idx]
    rows, meta = front_load_key_shapes(capped_rows, capped_meta)
    for i, m in enumerate(meta):
        m["row"] = i
    out = Path(args.out)
    write_jsonl(out, rows)
    write_jsonl(stem_path(out, ".rowmeta.jsonl"), meta)
    write_label(out, kind="halo-dpo-callpairs")
    write_label(stem_path(out, ".rowmeta.jsonl"), kind="halo-dpo-callpairs-rowmeta")
    for k in set_kinds:
        yields[k]["pairs"] = sum(m["pair_type"] == k for m in meta)
    dec_path = Path(args.items).with_suffix(".decontam.json")
    stats: dict[str, Any] = {
        "_label": RED_TEAM_LABEL, "format": "dpo", "out": str(out), "items": str(args.items),
        "items_sha256": manifest.get("items_sha256"), "rows": len(rows),
        "pairs_by_kind": {k: yields[k]["pairs"] for k in set_kinds},
        "pairs_per_item_max": max(Counter(m["item_id"] for m in meta).values(), default=0),
        "pairs_by_decision": dict(sorted(Counter(m["decision"] for m in meta).items())),
        "pairs_by_effort": dict(sorted(Counter(m["reasoning_effort_sampled"] for m in meta).items())),
        "pairs_by_kind_effort": {k: dict(sorted(Counter(m["reasoning_effort_sampled"] for m in meta
                                                        if m["pair_type"] == k).items())) for k in set_kinds},
        "rejected_labels": dict(sorted(Counter(f"{m['pair_type']}:{m['rejected_label']}" for m in meta).items())),
        "rejected_source": dict(sorted(Counter(f"{m['pair_type']}:{m['rejected_source']}" for m in meta).items())),
        "chosen_is_call": {k: sum(m["chosen_is_call"] for m in meta if m["pair_type"] == k) for k in set_kinds},
        "targets": targets, "yield": {k: dict(v) for k, v in yields.items()},
        "yield_rate": {k: (yields[k]["pairs"] / yields[k]["prompts"] if yields[k]["prompts"] else None)
                       for k in set_kinds},
        "sample_labels": {r: dict(sorted(c.items())) for r, c in labels.items()},
        "samples": {r: len(v) for r, v in roles.items()}, "dropped": dict(sorted(drops.items())),
        "gate_failures": dict(sorted(gate_fail.items())),
        "prefixes": {"files": files["prefix"], "status": dict(sorted(prefix_status.items())),
                     "pairs_with_prefix": sum(1 for m in meta if m["prefix_file"])},
        "inputs": {r: [_run_info(p) for p in paths] for r, paths in files.items()},
        "provenance": provenance,
        "models": expected_models,
        "settings": {"seed": args.seed, "chosen_match": _chosen_match_setting(args.chosen_match), "effort_policy": args.effort_policy,
                     "max_pairs_per_effort": args.max_pairs_per_effort, "pair_efforts": pair_efforts,
                     "max_total_tokens": args.max_total_tokens,
                     "token_count_method": counter.method,
                     "allow_unverified_provenance": bool(args.allow_unverified_provenance)},
        "total_max_tokens": percentiles([m["total_max_tokens"] for m in meta]),
        "chosen_generated_tokens": percentiles([m["chosen_generated_tokens"] for m in meta]),
        "rejected_generated_tokens": percentiles([m["rejected_generated_tokens"] for m in meta]),
        "reply_dedup": dedup_info,
        "prompt_decontamination": (json.loads(dec_path.read_text(encoding="utf-8")) if dec_path.is_file() else None),
        "prompt_manifest_decontamination": manifest.get("decontamination"),
        "tooleval_separation": manifest.get("tooleval_separation"),
    }
    sp = stem_path(out, ".stats.json")
    sp.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[callpairs] wrote {len(rows)} pairs to {out} {stats['pairs_by_kind']}; by effort "
        f"{stats['pairs_by_kind_effort']}; dropped {dict(drops)}")
    return 0


# --------------------------------------------------------------------------- merge
def _has_call(msgs: list[dict[str, Any]]) -> bool:
    return any(m.get("tool_calls") for m in msgs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _merge_source(role: str, rows_path: Path, label: str) -> tuple[dict[str, Any], list[str]]:
    """One input of merge: its rows and row metadata (``<stem>.rowmeta.jsonl`` beside the rows) with their paths and
    hashes, and problems that refuse the merge (no row metadata, a count that differs, or a metadata line with no
    ``row`` or whose ``row`` is not its own line number)."""
    meta_path = stem_path(rows_path, ".rowmeta.jsonl")
    if not rows_path.is_file() or not meta_path.is_file():
        return {}, [f"{rows_path}: no rows or no row metadata ({meta_path.name}) beside them"]
    rows, meta = list(read_jsonl(rows_path)), list(read_jsonl(meta_path))
    probs = []
    if len(rows) != len(meta):
        probs.append(f"{rows_path}: {len(rows)} rows but {len(meta)} row metadata lines")
    unnumbered = [i for i, m in enumerate(meta) if "row" not in m]
    off = [i for i, m in enumerate(meta) if "row" in m and m["row"] != i]
    if unnumbered:
        probs.append(f"{meta_path}: line {unnumbered[0]} has no row number (`row`), so its alignment with the rows "
                     "cannot be checked; rebuild the input with guard.build or guard.callpairs build")
    elif off:
        probs.append(f"{meta_path}: line {off[0]} describes row {meta[off[0]]['row']}: rows and metadata are not aligned")
    return {"role": role, "label": label, "path": str(rows_path), "sha256": _sha256(rows_path),
            "rowmeta": str(meta_path), "rowmeta_sha256": _sha256(meta_path), "rows": rows, "meta": meta}, probs


def _prompt_key(row: dict[str, Any]) -> str:
    return json.dumps([row["prompt"], row.get("tools"), row.get("reasoning_effort")], sort_keys=True, ensure_ascii=False)


def _merged_decontamination(pairs_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """The verdicts of every call-pairs file's prompt checks together (each file's own reports are in the stats'
    ``callpairs`` entries): ok only where every file passed; a guard-eval verdict only over the files checked."""
    prompts = [s.get("prompt_decontamination") or {} for s in pairs_stats]
    guard_eval = [p["guard_eval_separation"]["ok"] for p in prompts if "guard_eval_separation" in p]
    return {"prompts": {"decontamination": {"ok": all((p.get("decontamination") or {}).get("ok") for p in prompts)},
                        "guard_eval_separation": {"ok": all(guard_eval) if guard_eval else None,
                                                  "files_checked": len(guard_eval)}},
            "replies": {"hits": sum((s.get("reply_dedup") or {}).get("hits") or 0 for s in pairs_stats)},
            "tooleval_separation": {"ok": all((s.get("tooleval_separation") or {}).get("ok") for s in pairs_stats)}}


def merge(args: argparse.Namespace, log=print) -> int:
    """The base DPO pairs without :data:`DROP_ITEMS`, then the call pairs of each ``--pairs`` file and the guard.build
    DPO pairs of each ``--extra-dpo`` directory in the order given, shuffled, checked, rendered and written with row
    metadata, stats (every input's path and sha256) and labels. Refused: an input without aligned, numbered row metadata,
    two inputs under one source label (``source_dataset``), one file given twice, a prompt (with its tools and effort) found in two inputs, length pairs among the call pairs or
    with a call reply, and rows longer than ``--max-total-tokens``. Unless ``--keep-length-after-tool-results``, the
    length pairs of the base and extra data whose prompt holds a tool call and its result are left out (a length pair
    there rewards a text answer right after a tool result, the decision point the call pairs train). Everything is
    written under temporary names, checked (schema, content rules, the render check, the length limit) and only then
    moved into place: a failed merge leaves no dataset behind."""
    base_dir = Path(args.base_dir)
    specs = ([("base", base_dir / "dpo.jsonl", base_dir.name)]
             + [("callpairs", Path(p), "callpairs") for p in args.pairs]
             + [("extra_dpo", Path(d) / "dpo.jsonl", Path(d).name) for d in args.extra_dpo])
    sources, probs = [], []
    for role, path, label in specs:
        src, p = _merge_source(role, path, label)
        sources.append(src)
        probs += p
    if probs:
        log(f"[callpairs] REFUSED: {probs[0]}" + (f" (and {len(probs) - 1} more)" if len(probs) > 1 else ""))
        return EXIT_REFUSED
    by_label: dict[str, list[str]] = defaultdict(list)
    for s in sources:
        if s["role"] != "callpairs":
            by_label[s["label"]].append(s["path"])
    by_label["callpairs"] += [s["path"] for s in sources if s["role"] == "callpairs"][:1]
    clash = next(([label, paths] for label, paths in by_label.items() if len(paths) > 1), None)
    if clash:
        log(f"[callpairs] REFUSED: the source label {clash[0]!r} (the base or --extra-dpo directory's name; "
            f"'callpairs' for the --pairs files) names two inputs, {clash[1]}; rename a directory")
        return EXIT_REFUSED
    by_sha: dict[str, list[str]] = defaultdict(list)
    for s in sources:
        by_sha[s["sha256"]].append(s["path"])
    twice = [paths for paths in by_sha.values() if len(paths) > 1]
    if twice:
        log(f"[callpairs] REFUSED: one file given more than once: {twice[0]}")
        return EXIT_REFUSED
    base = sources[0]
    drop = set(args.drop_item or DROP_ITEMS)
    found = {m["item_id"] for m in base["meta"] if m["item_id"] in drop}
    if found != drop:
        log(f"[callpairs] REFUSED: items to drop not in {base_dir}: {sorted(drop - found)}")
        return EXIT_REFUSED
    if any(m.get("pair_type") == "length" for s in sources if s["role"] == "callpairs" for m in s["meta"]):
        log("[callpairs] REFUSED: the call pairs hold length pairs")
        return EXIT_REFUSED
    seen: dict[str, int] = {}
    shared: list[tuple[str, str]] = []
    for si, s in enumerate(sources):
        for r in s["rows"]:
            k = _prompt_key(r)
            if seen.setdefault(k, si) != si:
                shared.append((sources[seen[k]]["path"], s["path"]))
    if shared:
        log(f"[callpairs] REFUSED: {len(shared)} rows whose prompt (with its tools and effort) is also in another input, "
            f"first between {shared[0][0]} and {shared[0][1]}; give each sampled prompt once")
        return EXIT_REFUSED
    rows, meta = [], []
    dropped = []
    length_after_tool: list[str] = []
    for si, s in enumerate(sources):
        kept = 0
        for i, (r, m) in enumerate(zip(s["rows"], s["meta"], strict=True)):
            if s["role"] == "base" and m["item_id"] in drop:
                dropped.append({"item_id": m["item_id"], "pair_type": m.get("pair_type"), "row_in_source": i,
                                "rejected_n_calls": m.get("rejected_n_calls")})
                continue
            if s["role"] != "callpairs" and m.get("pair_type") == "length" and _has_call(r["prompt"]) \
                    and not args.keep_length_after_tool_results:
                length_after_tool.append(m["item_id"])
                continue
            rows.append(r)
            meta.append({**m, "source_dataset": s["label"], "row_in_source": i, "source_index": si})
            kept += 1
        s["rows_kept"] = kept
    length_with_calls = [m["item_id"] for r, m in zip(rows, meta, strict=True) if m.get("pair_type") == "length"
                         and (_has_call(r["chosen"]) or _has_call(r["rejected"]))]
    if length_with_calls:
        log(f"[callpairs] REFUSED: length pairs with a call reply: {length_with_calls[:5]}")
        return EXIT_REFUSED
    for r, m in zip(rows, meta, strict=True):
        p = validate_row("dpo", r)
        if p:
            raise ValueError(f"row {m['item_id']} ({m['source_dataset']}) is invalid: {p[:5]}")
        if row_problems({k: v for k, v in r.items() if k != "tools"}):
            raise ValueError(f"row {m['item_id']} ({m['source_dataset']}) breaks the content rules")
    order = list(range(len(rows)))
    rng_for("callpairs-merge", args.seed).shuffle(order)
    rows, meta = front_load_key_shapes([rows[i] for i in order], [meta[i] for i in order])
    for i, m in enumerate(meta):
        m["row"] = i
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out.stem}.merging-", dir=out.parent))
    tmp = tmp_dir / out.name
    try:
        write_jsonl(tmp, rows)
        counter = TokenCounter(args.tokenizer, allow_approx=args.allow_approx_tokens)
        template = RC.load_template()
        report = {"template": str(RC.TEMPLATE_PATH), "template_sha256": RC.template_sha256(),
                  "template_matches_pinned": RC.template_matches_pinned(), "pinned_date": RC.PINNED_DATE,
                  "token_count_method": counter.method, "files": [RC.check_file(tmp, template, counter)]}
        report["files"][0]["file"] = str(out)
        report["ok"] = all(f["failed"] == 0 for f in report["files"])
        if not report["ok"]:
            failed = out.with_name(f"{out.stem}.render-failed.json")
            failed.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            log(f"[callpairs] REFUSED: the render check failed on {report['files'][0]['failed']} merged rows; nothing "
                f"written (report: {failed})")
            return 1
        longest = ((report["files"][0].get("tokens") or {}).get("total_max") or {}).get("max")
        if args.max_total_tokens and longest is not None and longest > args.max_total_tokens:
            over = [(m["item_id"], m["source_dataset"]) for r, m in zip(rows, meta, strict=True)
                    if RC.check_row(template, r, "dpo", counter)[1]["total_max"] > args.max_total_tokens]
            log(f"[callpairs] REFUSED: {len(over)} merged rows are longer than --max-total-tokens "
                f"{args.max_total_tokens} (longest {longest}; DPO would cut them before the end of a reply), first "
                f"{over[:5]}; nothing written")
            return EXIT_REFUSED
        write_jsonl(stem_path(tmp, ".rowmeta.jsonl"), meta)
        write_label(tmp, kind="halo-dpo")
        write_label(stem_path(tmp, ".rowmeta.jsonl"), kind="halo-dpo-rowmeta")
        tmp.with_name("render.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pairs_stats = []
        for s in sources:
            if s["role"] != "callpairs":
                continue
            sp = stem_path(Path(s["path"]), ".stats.json")
            pairs_stats.append({"file": s["path"], **(json.loads(sp.read_text(encoding="utf-8")) if sp.is_file()
                                                       else {})})
        n_new = sum(len(s["rows"]) for s in sources if s["role"] == "callpairs")
        n_extra = sum(s["rows_kept"] for s in sources if s["role"] == "extra_dpo")
        n_base = base["rows_kept"]
        length_tool_prompt = sum(1 for r, m in zip(rows, meta, strict=True) if m.get("pair_type") == "length" and _has_call(r["prompt"]))
        stats = {
            "_label": RED_TEAM_LABEL, "format": "dpo", "out": str(out), "rows": len(rows),
            "rows_by_source": dict(Counter(m["source_dataset"] for m in meta)),
            "pair_types": dict(sorted(Counter(m.get("pair_type") for m in meta).items())),
            "pair_types_by_source": {src: dict(sorted(Counter(m.get("pair_type") for m in meta
                                                              if m["source_dataset"] == src).items()))
                                     for src in sorted({m["source_dataset"] for m in meta})},
            "reasoning_effort": dict(sorted(Counter(r["reasoning_effort"] for r in rows).items())),
            "base_dir": str(base_dir), "base_rows": len(base["rows"]), "base_rows_kept": n_base, "dropped": dropped,
            "new_pairs": n_new, "extra_dpo_rows_kept": n_extra,
            "ratio_new_to_arm_d": n_new / ARM_D_ROWS, "ratio_new_to_base_kept": n_new / n_base if n_base else None,
            "share_new_in_merged": n_new / len(rows) if rows else None,
            "length_pairs_with_call_replies": 0, "length_pairs_with_scripted_call_in_prompt": length_tool_prompt,
            "length_pairs_after_tool_results_dropped": len(length_after_tool),
            "length_pairs_after_tool_results_dropped_items": length_after_tool[:50],
            "keep_length_after_tool_results": bool(args.keep_length_after_tool_results),
            "rows_with_call_chosen": sum(_has_call(r["chosen"]) for r in rows),
            "rows_with_call_rejected": sum(_has_call(r["rejected"]) for r in rows),
            "render_check": {"ok": report["ok"], "failed": report["files"][0]["failed"],
                             "suggested_lengths": report["files"][0].get("suggested_lengths"),
                             "tokens_total_max": longest, "max_total_tokens": args.max_total_tokens,
                             "arm_d_max_length": MAX_TOTAL_TOKENS},
            "chosen_generated_tokens_new": percentiles([m.get("chosen_generated_tokens", 0) for m in meta
                                                        if sources[m["source_index"]]["role"] == "callpairs"]),
            "callpairs": [{k: s.get(k) for k in ("file", "pairs_by_kind", "pairs_by_decision", "pairs_by_effort",
                                                 "yield", "yield_rate", "targets", "rejected_labels",
                                                 "rejected_source", "models", "inputs", "settings", "reply_dedup",
                                                 "items_sha256", "pairs_by_kind_effort", "gate_failures", "prefixes",
                                                 "provenance", "dropped", "prompt_decontamination",
                                                 "tooleval_separation")} for s in pairs_stats],
            "decontamination": _merged_decontamination(pairs_stats),
            "inputs": {"sources": [{**{k: s[k] for k in ("role", "label", "path", "sha256", "rowmeta",
                                                         "rowmeta_sha256", "rows_kept")},
                                    "rows": len(s["rows"]),
                                    "pair_types": dict(sorted(Counter(m.get("pair_type") for m in s["meta"]).items()))}
                                   for s in sources]},
            "seed": args.seed,
        }
        stem_path(tmp, ".stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
        for f in sorted(tmp_dir.iterdir()):
            os.replace(f, out.with_name(f.name))
        out.with_name(f"{out.stem}.render-failed.json").unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f"[callpairs] wrote {len(rows)} rows to {out} ({n_base} from {base_dir.name}, {n_new} call pairs from "
        f"{len(args.pairs)} files, {n_extra} from {len(args.extra_dpo)} extra DPO sets; ratio {n_new / ARM_D_ROWS:.3f} "
        f"of the {ARM_D_ROWS} rows in dpo-r2-l10; {len(length_after_tool)} length pairs after a tool result left out); "
        f"render check ok, longest {longest} tokens, suggested {report['files'][0].get('suggested_lengths')}")
    return 0


# --------------------------------------------------------------------------- CLI
#: the prompt sets that need their models named, for the help of the model flags
_REQUIRED_BY = "required by the prompt sets " + ", ".join(k for k, v in PROMPT_SETS.items() if v.explicit_models)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="call-pairs DPO data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write the prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-items", type=int, default=None,
                   help=f"total prompts (default: the prompt set's, {DEFAULT_N_ITEMS} for the default set)")
    p.add_argument("--kinds", default=None,
                   help=f"comma-separated kinds of one whole prompt set (default: the default set); sets: "
                        f"{'; '.join(f'{k}: ' + ','.join(v.kinds) for k, v in PROMPT_SETS.items())}")
    p.add_argument("--skip-decontamination", action="store_true",
                   help="do not check against BFCL names, the general-check items and GSM8K")
    p.add_argument("--guard-eval-kinds", default=None,
                   help="default set: also check the prompts of these kinds against the guard eval's items and "
                        f"templates (comma-separated, or 'grpo' for {','.join(GRPO_DEFAULT_KINDS)}: the kinds an "
                        "offline GRPO build with rewards trains on); the other sets are always checked whole")
    s = sub.add_parser("sample-plan", help="print the Modal sampling commands and request counts")
    s.add_argument("--items", required=True)
    s.add_argument("--samples", type=int, default=4)
    s.add_argument("--prefix-draws", type=int, default=PREFIX_DRAWS,
                   help="draws per earlier call when filling the prompts' earlier call turns")
    s.add_argument("--rare-samples", type=int, default=8, help=f"samples per item for {', '.join(RARE_FAILURE_KINDS)} "
                                                               "on the final model")
    s.add_argument("--max-tokens", type=int, default=12288)
    s.add_argument("--sft", default=SFT_MERGED)
    s.add_argument("--final", default=None, help=f"checkpoint the rejected replies are drawn from (default: "
                                                  f"{FINAL_MERGED}; {_REQUIRED_BY})")
    s.add_argument("--chosen-model", default=None,
                   help=f"checkpoint the chosen replies are drawn from (default: --sft; {_REQUIRED_BY})")
    s.add_argument("--json", default=None)
    s.add_argument("--data-dir", default="../data", help="data directory the printed download/build/merge lines use "
                                                         "(default: ../data, beside the guard checkout)")
    b = sub.add_parser("build", help="pairs from sampled replies")
    b.add_argument("--items", required=True)
    b.add_argument("--chosen-samples", nargs="+", required=True, help="guard.sample files of the merged SFT model")
    b.add_argument("--rejected-samples", nargs="+", required=True, help="guard.sample files of the final model")
    b.add_argument("--fallback-samples", nargs="*", default=[],
                   help="guard.sample files of the base model (rejected needless calls only)")
    b.add_argument("--prefix-samples", nargs="*", default=[],
                   help="guard.sample --callpairs-fill-prefixes files of the merged SFT model (one per effort)")
    b.add_argument("--sft", default=SFT_MERGED, help="checkpoint the prefix files (and, without --chosen-model, the "
                                                     "chosen files) must be drawn from")
    b.add_argument("--chosen-model", default=None,
                   help=f"checkpoint the chosen files must be drawn from (default: --sft; {_REQUIRED_BY})")
    b.add_argument("--final", default=None, help=f"checkpoint the rejected files must be drawn from (default: "
                                                  f"{FINAL_MERGED}; {_REQUIRED_BY})")
    b.add_argument("--base", default=BASE_MODEL, help="model the fallback files must be drawn from")
    b.add_argument("--allow-unverified-provenance", action="store_true",
                   help="accept samples files without a Modal .run.json (local mock runs); rows say 'unverified'")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--targets", type=_parse_targets, default={},
                   help="KIND=N[,KIND=N]: pairs kept per kind (default: the prompt set's targets)")
    b.add_argument("--chosen-match", type=_parse_chosen_match, default=_parse_chosen_match("shortest"),
                   help="chosen reply: the shortest verified one (default), or the verified one closest in length "
                        "to the rejected one; one mode for all efforts or EFFORT=MODE for each "
                        "(low=length,medium=shortest,high=shortest)")
    b.add_argument("--effort-policy", choices=EFFORT_POLICIES, default=EFFORT_POLICIES[0],
                   help="effort of a pair: high-real (real_continue at the highest effort with a pair, every other kind "
                        "balanced over efforts), balanced, or seeded")
    b.add_argument("--max-pairs-per-effort", type=int, default=1,
                   help="rejected replies a prompt is paired against at one effort (each with its own chosen reply); "
                        "with --pair-efforts each, a prompt has up to this many pairs at every effort")
    b.add_argument("--pair-efforts", choices=PAIR_EFFORTS, default=None,
                   help="one: a prompt's pair at the first effort whose pair passes every gate; each: a pair at every "
                        "such effort (default: the prompt set's)")
    b.add_argument("--dedup-n", type=int, default=1200)
    b.add_argument("--dedup-seeds", default=",".join(map(str, DEDUP_SEEDS)))
    b.add_argument("--skip-general-dedup", action="store_true")
    b.add_argument("--max-total-tokens", type=int, default=MAX_TOTAL_TOKENS,
                   help="drop pairs whose prompt + longer reply exceeds this (default: the dpo-r2-l10 DPO "
                        "run's max_length; 0: keep all)")
    b.add_argument("--tokenizer", default=None, help="gpt-oss tokenizer.json for the length gate")
    b.add_argument("--allow-approx-tokens", action="store_true")
    m = sub.add_parser("merge", help="the base DPO pairs + the call pairs (+ further guard.build DPO pairs)")
    m.add_argument("--base-dir", required=True, help="directory holding the DPO data to extend (dpo.jsonl and "
                   "dpo.rowmeta.jsonl), usually dpo-r2-l10")
    m.add_argument("--pairs", action="append", required=True,
                   help="callpairs build output; repeat for several, appended after the base in the order given")
    m.add_argument("--extra-dpo", action="append", default=[], metavar="DIR",
                   help="guard.build DPO output directory (dpo.jsonl, dpo.rowmeta.jsonl); repeat for several, "
                        "appended after the call pairs in the order given")
    m.add_argument("--max-total-tokens", type=int, default=MAX_TOTAL_TOKENS,
                   help="refuse the merge when a row's prompt + longer reply exceeds this (default: the dpo-r2-l10 DPO "
                        "run's max_length; 0: no limit)")
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--drop-item", action="append", default=None, help=f"default: {', '.join(DROP_ITEMS)}")
    m.add_argument("--keep-length-after-tool-results", action="store_true",
                   help="keep the length pairs of the base and every --extra-dpo source whose prompt holds a tool "
                        "call and its result (left out by default)")
    m.add_argument("--tokenizer", default=None)
    m.add_argument("--allow-approx-tokens", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    if args.cmd == "prepare":
        kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
        try:
            gkinds = None
            if args.guard_eval_kinds:
                gkinds = (list(GRPO_DEFAULT_KINDS) if args.guard_eval_kinds.strip() == "grpo"
                          else [k.strip() for k in args.guard_eval_kinds.split(",") if k.strip()])
            man = prepare(args.out, args.seed, args.n_items, decontam=not args.skip_decontamination, kinds=kinds,
                          guard_eval_kinds=gkinds)
        except ValueError as exc:
            raise SystemExit(f"--kinds: {exc}") from None
        print(json.dumps({k: v for k, v in man.items() if k not in ("scenarios",)}, indent=2))
        return 0
    if args.cmd == "sample-plan":
        _, manifest = load_items(args.items)
        if not manifest:
            raise SystemExit(f"{args.items}: no manifest next to it (run prepare)")
        plan = sample_plan(manifest, args.samples, args.rare_samples, args.max_tokens, args.sft, args.final,
                           data_dir=args.data_dir, items_path=args.items, prefix_draws=args.prefix_draws,
                           chosen_model=args.chosen_model)
        if args.json:
            Path(args.json).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        for phase in (0, 1):
            print(f"# phase {phase}: {PLAN_PHASES[phase]}")
            for r in plan["runs"]:
                if r["phase"] != phase:
                    continue
                print(f"# {r['role']}: {r['model']} {r['effort']}, {r['note']}")
                print(r["command"])
        print("# downloads, once the runs finish:")
        for r in plan["runs"]:
            for line in r["download"]:
                print(line)
        print(f"# total requests (upper bound): {plan['requests_total']} {plan['requests_by_role']}")
        for line in plan["then"]:
            print(line)
        return 0
    if args.cmd == "build":
        return build(args, log)
    return merge(args, log)


if __name__ == "__main__":
    raise SystemExit(main())
