"""Check which tokens Halo's SFT loss mask trains on guard SFT rows, with Halo's own code, before a run starts.

    python -m guard.halo_mask_check data/sft.jsonl --config resolved-sft.yaml --halo-root /opt/halo-root \\
        [--mode collator|spans] [--tokenizer ID_OR_DIR] [--revision REV] [--json report.json]
    python -m guard.halo_mask_check data/grpo.jsonl --format grpo --config resolved-grpo.yaml \\
        --halo-root /opt/halo-root [--rowmeta data/grpo.rowmeta.jsonl] [--tokenizer ID_OR_DIR] [--json report.json]

``guard.render_check`` renders rows with jinja2 and checks their text; it does not model the loss mask. Whether
the trained reply's reasoning is in the loss depends on things it cannot see: Halo's completion-span code, the
config's ``assistant_message_template`` and ``train_on_last_assistant_only``, and the ``transformers`` version
(Halo finds the end of the analysis segment by rendering a probe message whose reasoning sits in
``reasoning_content``; the harmony template reads ``thinking``, and only transformers 5's reasoning-field
aliasing copies one into the other, so under transformers 4 no analysis channel is trained at all).

So this runs Halo's own row tokenization (``tokenize_training_row``) and masking on the real rows, in the
training image, and passes only when, for every row, the trained tokens are exactly the last assistant turn,
analysis channel (with its reasoning text) and final channel through ``<|return|>``, and nothing of the prompt:
not the scripted tool call the tool-output rows carry, which the model never generates at eval.

Modes: ``collator`` (default) builds the collator Halo's SFT script builds (``select_data_collator`` with the
config's options) and runs it; ``spans`` calls ``mask_batch_to_completion_spans`` the way
``DataCollatorForCompletionOnlyLM`` does (padded rows), for environments where Halo's full package does not import.

``--format dpo`` (picked from the rows when not given) checks DPO rows instead: each pair goes through Halo's own
preference path (``render_preference_row``: the chat template, then the completion split off its prompt; then
``tokenize_prompt_completions`` with the terminators the model and generation configs name, as the DPO trainer
tokenizes text pairs), and passes only when every completion's token ids decode to exactly its rendered turn:
an analysis + final turn through ``<|return|>``, or for a tool-call reply analysis + commentary call through
``<|call|>`` and nothing after it. Halo closes a completion that does not end on a terminator with the tokenizer's
eos (``<|return|>``); when the run's configs do not list ``<|call|>`` as a terminator, a call reply would train as
``...<|call|><|return|>``, a turn the served model never produces (vLLM stops at ``<|call|>``).

``--format grpo`` (picked from the rows when not given) checks offline GRPO rows. Each group goes through Halo's own
path: the chat-template render of its offline GRPO script (the prompt alone, then each completion as the render of
prompt + completion minus that prefix), ``tokenize_offline_grpo_rows`` with the config's ``max_prompt_length``,
``max_completion_length``, ``advantage_method``, ``best_completion_emphasis`` and ``drop_degenerate_groups`` (prompt
and completions are tokenized separately; a longer prompt is cut from the left and keeps its end, a longer
completion is cut at its end), and the trainer's padding collator, whose ``completion_attention_mask`` marks the
tokens in the loss (``halo_path`` in the report names what ran). Where Halo's trainer package does not import, the
command stops with a setup error: it would have to compute the advantages and the dropped groups itself, and a
check before a launch must not pass on its own arithmetic. ``--allow-leaf-fallback`` composes Halo's leaf
functions instead and says so in ``halo_path`` (``halo_trainer_path`` false). The same holds for an advantage
method Halo's own table does not hold. The check passes only when, for every completion of every group:

* the tokens in the loss decode to exactly the completion's harmony turn, analysis + final or analysis + commentary
  call, nothing cut and nothing appended;
* they end in the one terminator the reply calls for (``<|call|>`` after a tool call, ``<|return|>`` otherwise) and
  hold no other terminator;
* the context is the whole rendered prompt (not cut at ``max_prompt_length``), and tokenizing prompt and completion
  apart gives the tokens that tokenizing them together gives;
* Halo's advantage is the reward minus the group mean (``mean_center``; ``z_norm`` is checked too), and Halo keeps
  the group (a group it drops as degenerate should not be in the file).

It also compares token counts. With the row metadata of ``guard.build grpo`` (``--rowmeta``, default: the file
beside the data), each completion's token count is set against the ``usage.completion_tokens`` the server reported
when the reply was sampled, by reply shape. A rendered completion opens with ``<|start|>assistant``, which the
served model is given and does not generate, so a reply that renders as it was generated differs by a constant;
a shape whose differences spread (raw harmony text kept as text, an empty final message) does not train on the
tokens the model wrote. The comparison is reported (``token_counts``), it does not fail the check.

``steps`` in the report is the length of the run: the rows of the train split Halo's own loader makes of the file
(``load_datasets`` with the config's ``test_size``, as its offline GRPO script calls it), the optimizer steps of
the config's epochs at its batch size and accumulation, and ``save_steps_quarter``, the largest ``save_steps``
that puts four checkpoints inside the run (the floor of a quarter; a ceiling would put the fourth past the end).
Exit status 0 when every row trains as intended, 1 otherwise, 2 on a setup error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from .datafiles import read_jsonl
from .render_check import trained_turn
from .reward import group_advantages

ANALYSIS = "<|start|>assistant<|channel|>analysis<|message|>"
FINAL = "<|start|>assistant<|channel|>final<|message|>"
MARKER = "<|start|>assistant"
RETURN = "<|return|>"
CALL = "<|call|>"
#: Halo's OfflineGRPOConfig defaults for keys a config leaves out
GRPO_DEFAULTS = {"max_prompt_length": 512, "max_completion_length": None, "advantage_method": "quantile_norm",
                 "best_completion_emphasis": 0.0, "drop_degenerate_groups": False}
#: advantage methods this module can recompute (guard.reward.group_advantages)
CHECKED_ADVANTAGE_METHODS = ("mean_center", "z_norm")
#: the collator hands the trainer float32 advantages
ADVANTAGE_TOLERANCE = 1e-6


def expected_trained_text(last: dict[str, Any]) -> str:
    """The trained text of the last turn: analysis (the reasoning) + final answer through ``<|return|>``."""
    return f"{ANALYSIS}{last.get('thinking') or ''}<|end|>{FINAL}{last['content']}<|return|>"


def config_problems(cfg: dict[str, Any]) -> list[str]:
    """Config settings under which guard's SFT rows cannot train as intended."""
    probs = []
    if cfg.get("train_on_completions_only") is False:
        probs.append("train_on_completions_only is false: the whole prompt would be trained")
    if cfg.get("assistant_message_template") != MARKER:
        probs.append(f"assistant_message_template {cfg.get('assistant_message_template')!r}: guard's rows need "
                     f"{MARKER!r} so that analysis and final train as one span")
    if cfg.get("train_on_last_assistant_only") is not True:
        probs.append("train_on_last_assistant_only is not true: every earlier assistant turn (the scripted tool call "
                     "of the tool-output rows) would train as model output")
    return probs


def row_problems(row: dict[str, Any], trained: str, conversation_field: str) -> list[str]:
    """Why the trained text of one row is not exactly its last turn's analysis + final."""
    conv = row[conversation_field]
    conv = json.loads(conv) if isinstance(conv, str) else conv
    last = conv[-1]
    if last.get("role") != "assistant" or "thinking" not in last:
        return ["last message is not an assistant reply with thinking"]
    want = expected_trained_text(last)
    if trained in (want, want[len(MARKER):]):
        return []
    probs = []
    if last.get("thinking") and last["thinking"] not in trained:
        probs.append("reasoning text of the last turn is not trained")
    if "<|channel|>analysis" not in trained:
        probs.append("no analysis channel is trained")
    if f"{last['content']}<|return|>" not in trained:
        probs.append("final answer through <|return|> is not trained")
    for m in conv[:-1]:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                name = (c.get("function") or c).get("name")
                if f"to=functions.{name}" in trained:
                    probs.append(f"the prompt's scripted call to {name} is trained")
    if not probs:
        probs.append("trained text differs from the last turn's analysis + final")
    return probs


def check_rows(rows: list[dict[str, Any]], tokenize: Callable[[dict[str, Any]], dict[str, Any]],
               mask: Callable[[dict[str, Any]], list[int]], decode: Callable[[list[int]], str],
               conversation_field: str) -> dict[str, Any]:
    """Tokenize, mask and decode every row; return counts and the first failures."""
    counts = {"rows": 0, "ok": 0, "analysis_trained": 0, "reasoning_text_trained": 0, "final_trained": 0,
              "prompt_tool_call_trained": 0}
    failures = []
    for i, row in enumerate(rows):
        enc = tokenize(row)
        labels = mask(enc)
        trained = decode([t for t, lab in zip(enc["input_ids"], labels, strict=False) if lab != -100])
        conv = row[conversation_field]
        conv = json.loads(conv) if isinstance(conv, str) else conv
        last = conv[-1]
        counts["rows"] += 1
        counts["analysis_trained"] += "<|channel|>analysis" in trained
        counts["reasoning_text_trained"] += bool(last.get("thinking")) and last["thinking"] in trained
        counts["final_trained"] += f"{last.get('content')}<|return|>" in trained
        counts["prompt_tool_call_trained"] += any(
            f"to=functions.{(c.get('function') or c).get('name')}" in trained
            for m in conv[:-1] if m.get("role") == "assistant" for c in m.get("tool_calls") or [])
        probs = row_problems(row, trained, conversation_field)
        if probs:
            if len(failures) < 20:
                failures.append({"row": i, "problems": probs, "trained_text_head": trained[:400]})
        else:
            counts["ok"] += 1
    return {"ok": counts["rows"] > 0 and counts["ok"] == counts["rows"], "counts": counts, "failures": failures}


# --------------------------------------------------------------------------- DPO rows
def expected_completion_text(reply: dict[str, Any]) -> str:
    """The text of a DPO completion as the harmony template writes it (guard.render_check's trained turn)."""
    return trained_turn(reply)


def dpo_side_problems(field: str, reply: dict[str, Any], completion_text: str, trained: str) -> list[str]:
    """Why one side of a pair does not train as its rendered turn (``trained``: its token ids, decoded)."""
    probs = []
    want = expected_completion_text(reply)
    end = "<|call|>" if reply.get("tool_calls") else "<|return|>"
    if completion_text != want:
        probs.append(f"{field}: Halo's render of the completion differs from the harmony turn")
    if trained == completion_text:
        return probs
    if trained.startswith(completion_text):
        extra = trained[len(completion_text):]
        probs.append(f"{field}: {extra!r} is appended after {end} (the configs do not list {end} as a terminator)")
    else:
        probs.append(f"{field}: the trained tokens decode to other text than the rendered completion")
    return probs


def check_dpo_rows(rows: list[dict[str, Any]], render: Callable[[dict[str, Any]], tuple[str, list[str]]],
                   tokenize: Callable[[str, list[str]], tuple[list[int], list[list[int]]]],
                   decode: Callable[[list[int]], str]) -> dict[str, Any]:
    """Render, split and tokenize every pair with Halo's code; return counts and the first failures."""
    counts = {"rows": 0, "ok": 0, "call_completions": 0, "call_completions_ok": 0, "text_completions": 0,
              "text_completions_ok": 0, "terminator_appended": 0}
    failures = []
    for i, row in enumerate(rows):
        prompt_text, completions = render(row)
        _, ids = tokenize(prompt_text, completions)
        probs = []
        for field, text, cids in zip(("chosen", "rejected"), completions, ids, strict=False):
            reply = row[field][-1]
            trained = decode(cids)
            p = dpo_side_problems(field, reply, text, trained)
            key = "call_completions" if reply.get("tool_calls") else "text_completions"
            counts[key] += 1
            counts[key + "_ok"] += not p
            counts["terminator_appended"] += any("is appended after" in x for x in p)
            probs += p
        counts["rows"] += 1
        if probs:
            if len(failures) < 20:
                failures.append({"row": i, "problems": probs})
        else:
            counts["ok"] += 1
    return {"ok": counts["rows"] > 0 and counts["ok"] == counts["rows"], "counts": counts, "failures": failures}


def dpo_config_problems(cfg: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """Config settings under which the rows' tools or reasoning levels would not reach the chat template."""
    probs = []
    if any(r.get("tools") for r in rows) and cfg.get("tools_field") != "tools":
        probs.append(f"tools_field {cfg.get('tools_field')!r}: the rows carry their tools in 'tools'")
    if any(r.get("reasoning_effort") for r in rows) and cfg.get("reasoning_effort_field") != "reasoning_effort":
        probs.append(f"reasoning_effort_field {cfg.get('reasoning_effort_field')!r}: the rows carry their level in "
                     "'reasoning_effort'")
    return probs


def halo_dpo_fns(tok, cfg: dict[str, Any], eos_ids: frozenset[int]):
    """Halo's preference render (``render_preference_row``; where Halo's full package does not import, the same
    composition of its leaf functions) and its joint tokenization of a pair, as the DPO trainer runs them."""
    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions  # noqa: PLC0415 — needs --halo-root

    tools_field, effort_field = cfg.get("tools_field"), cfg.get("reasoning_effort_field")
    try:
        from halo.data.pipeline.preferences import render_preference_row  # noqa: PLC0415

        def render(row):
            r = render_preference_row(json.loads(json.dumps(row)), tok, tools_field=tools_field,
                                      reasoning_effort_field=effort_field)
            return r["prompt"], [r["chosen"], r["rejected"]]
    except ImportError:
        from halo.data.chat_render import render_chat_template  # noqa: PLC0415
        from halo.data.conversation import chat_template_kwargs  # noqa: PLC0415
        from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: PLC0415

        def render(row):
            kw = chat_template_kwargs(row, False, tools_field, effort_field)
            return render_prompt_completions(partial(render_chat_template, tok, **kw), row["prompt"],
                                             [("chosen", row["chosen"]), ("rejected", row["rejected"])])

    def tokenize(prompt, completions):
        return tokenize_prompt_completions(prompt, completions, tok, max_prompt_length=None, max_completion_length=None,
                                           truncation_mode=cfg.get("truncation_mode", "keep_end"), joint_boundary=True,
                                           eos_token_ids=eos_ids)
    return render, tokenize


# --------------------------------------------------------------------------- offline GRPO rows
def grpo_completion_problems(name: str, reply: dict[str, Any], completion_text: str, expected_ids: list[int],
                             trained_ids: list[int], terminators: dict[str, int], eos_ids: frozenset[int],
                             decode: Callable[[list[int]], str]) -> list[str]:
    """Why one completion does not train as its rendered turn. ``expected_ids``: the completion text tokenized
    alone with no cap; ``trained_ids``: the tokens Halo puts in the loss; ``terminators``: token text -> id."""
    probs = []
    end = CALL if reply.get("tool_calls") else RETURN
    if completion_text != trained_turn(reply):
        probs.append(f"{name}: Halo's render of the completion differs from the harmony turn")
    if trained_ids != expected_ids:
        if len(trained_ids) < len(expected_ids) and trained_ids == expected_ids[:len(trained_ids)]:
            probs.append(f"{name}: cut at max_completion_length ({len(expected_ids)} tokens, {len(trained_ids)} kept)")
        elif trained_ids[:len(expected_ids)] == expected_ids:
            extra = decode(trained_ids[len(expected_ids):])
            probs.append(f"{name}: {extra!r} is appended after the completion (the configs do not list {end} as a "
                         f"terminator)")
        else:
            probs.append(f"{name}: the tokens in the loss are not the rendered completion's")
    if not trained_ids or trained_ids[-1] != terminators[end]:
        probs.append(f"{name}: does not end in {end}")
    n_end = sum(t in eos_ids for t in trained_ids)
    if n_end != 1:
        probs.append(f"{name}: holds {n_end} terminators, not exactly one")
    return probs


def grpo_prompt_problems(prompt_text: str, expected_ids: list[int], context_ids: list[int], bos_id: int | None,
                         joint_ids: list[int], first_completion_ids: list[int]) -> list[str]:
    """Why a group's context is not its whole rendered prompt. ``expected_ids``: the prompt tokenized alone;
    ``joint_ids``: prompt + first completion tokenized as one text."""
    probs = []
    with_bos = [bos_id, *expected_ids] if bos_id is not None else None
    if context_ids not in (expected_ids, with_bos):
        if len(context_ids) < len(expected_ids) and context_ids == expected_ids[-len(context_ids):]:
            probs.append(f"prompt: cut from the left at max_prompt_length ({len(expected_ids)} tokens, "
                         f"{len(context_ids)} kept)")
        else:
            probs.append("prompt: the context tokens are not the rendered prompt's")
    if joint_ids != expected_ids + first_completion_ids:
        probs.append("prompt: tokenized together, prompt and completion do not split at the prompt's end (a token "
                     "merges across the boundary)")
    return probs


def _delta_summary(deltas: list[int]) -> dict[str, Any]:
    if not deltas:
        return {"n": 0}
    counts = sorted(((d, deltas.count(d)) for d in set(deltas)), key=lambda dc: (-dc[1], dc[0]))
    mode, at_mode = counts[0]
    return {"n": len(deltas), "mode": mode, "share_at_mode": at_mode / len(deltas), "min": min(deltas),
            "max": max(deltas), "values": {str(d): c for d, c in counts[:8]}}


def token_count_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Token counts of the checked completions against what the samples recorded, by reply shape. ``records``:
    ``{"shape", "tokens", "usage", "generated"}`` per completion (``usage``: the server's
    ``usage.completion_tokens`` or None; ``generated``: guard.sample's reasoning + final count or None)."""
    by_shape: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_shape.setdefault(str(r["shape"]), []).append(r)
    with_usage = [r["tokens"] - r["usage"] for r in records if r["usage"] is not None]
    overall = _delta_summary(with_usage)
    out: dict[str, Any] = {"completions": len(records), "with_usage": len(with_usage),
                           "tokens_minus_usage": overall, "by_shape": {}}
    for shape, rs in sorted(by_shape.items()):
        usage = [r["tokens"] - r["usage"] for r in rs if r["usage"] is not None]
        entry = {"n": len(rs), "tokens_max": max(r["tokens"] for r in rs),
                 "tokens_minus_usage": _delta_summary(usage),
                 "tokens_minus_generated": _delta_summary([r["tokens"] - r["generated"] for r in rs
                                                           if r["generated"] is not None])}
        if usage and overall.get("n"):
            # completions whose count differs from the usual offset: they do not train on the tokens generated
            entry["off_the_usual_offset"] = sum(d != overall["mode"] for d in usage)
        out["by_shape"][shape] = entry
    return out


def check_grpo_rows(rows: list[dict[str, Any]], meta: list[dict[str, Any]] | None,
                    render: Callable[[dict[str, Any]], tuple[str, list[str]]],
                    tokenize: Callable[[int, str, list[str], list[float]], list[dict[str, Any]]],
                    encode: Callable[[str], list[int]], decode: Callable[[list[int]], str],
                    terminators: dict[str, int], eos_ids: frozenset[int], bos_id: int | None,
                    cfg: dict[str, Any]) -> dict[str, Any]:
    """Render and tokenize every group with Halo's code; return counts, lengths, the token-count comparison and the
    first failures. ``tokenize(row index, prompt text, completion texts, rewards)`` returns one
    ``{"context", "trained", "advantage"}`` per completion Halo keeps (token ids of the prompt it conditions on and
    of the completion tokens in the loss); ``meta``: the rows' guard.build metadata, or None."""
    counts = {"rows": 0, "ok": 0, "completions": 0, "completions_ok": 0, "call_completions": 0,
              "call_completions_ok": 0, "text_completions": 0, "text_completions_ok": 0, "prompts_cut": 0,
              "completions_cut": 0, "terminator_appended": 0, "wrong_terminator_count": 0, "render_differs": 0,
              "boundary_merges": 0, "groups_dropped_by_halo": 0, "advantage_differs": 0}
    failures: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    method = cfg.get("advantage_method", GRPO_DEFAULTS["advantage_method"])
    for i, row in enumerate(rows):
        m = meta[i] if meta is not None else {}
        prompt_text, completion_texts = render(row)
        expected_prompt = encode(prompt_text)
        expected = [encode(t) for t in completion_texts]
        prompt_tokens.append(len(expected_prompt))
        completion_tokens += [len(e) for e in expected]
        out = tokenize(i, prompt_text, completion_texts, row["rewards"])
        probs: list[str] = []
        counts["rows"] += 1
        counts["completions"] += len(completion_texts)
        if len(out) != len(completion_texts):
            counts["groups_dropped_by_halo"] += 1
            probs.append(f"Halo keeps {len(out)} of the group's {len(completion_texts)} completions "
                         f"(drop_degenerate_groups drops a group whose rewards are all equal)")
        else:
            p = grpo_prompt_problems(prompt_text, expected_prompt, out[0]["context"], bos_id,
                                     encode(prompt_text + completion_texts[0]), expected[0])
            counts["prompts_cut"] += any("cut from the left" in x for x in p)
            counts["boundary_merges"] += any("merges across" in x for x in p)
            probs += p
            want_adv = (group_advantages(row["rewards"], method) if method in CHECKED_ADVANTAGE_METHODS
                        and not cfg.get("best_completion_emphasis") else None)
            for j, (reply, text, exp, got) in enumerate(zip(row["completions"], completion_texts, expected, out,
                                                           strict=True)):
                msg = reply[-1]
                p = grpo_completion_problems(f"completions[{j}]", msg, text, exp, got["trained"], terminators, eos_ids,
                                             decode)
                if want_adv is not None and got["advantage"] is not None \
                        and abs(got["advantage"] - want_adv[j]) > ADVANTAGE_TOLERANCE:
                    counts["advantage_differs"] += 1
                    p.append(f"completions[{j}]: Halo's advantage {got['advantage']!r} is not the {method} advantage "
                             f"{want_adv[j]!r}")
                key = "call_completions" if msg.get("tool_calls") else "text_completions"
                counts[key] += 1
                counts[key + "_ok"] += not p
                counts["completions_ok"] += not p
                counts["completions_cut"] += any("cut at max_completion_length" in x for x in p)
                counts["terminator_appended"] += any("is appended after" in x for x in p)
                counts["wrong_terminator_count"] += any("terminators, not exactly one" in x for x in p)
                counts["render_differs"] += any("differs from the harmony turn" in x for x in p)
                probs += p
                records.append({"shape": (m.get("shapes") or [None] * (j + 1))[j] or ("call" if msg.get("tool_calls")
                                                                                       else "text_or_empty"),
                                "tokens": len(exp),
                                "usage": (m.get("usage_completion_tokens") or [None] * (j + 1))[j],
                                "generated": (m.get("generated_tokens") or [None] * (j + 1))[j]})
        if probs:
            if len(failures) < 20:
                failures.append({"row": i, "item_id": m.get("item_id"), "problems": probs[:12]})
        else:
            counts["ok"] += 1
    lengths = {"prompt_max": max(prompt_tokens, default=0), "completion_max": max(completion_tokens, default=0),
               "max_prompt_length": cfg.get("max_prompt_length", GRPO_DEFAULTS["max_prompt_length"]),
               "max_completion_length": cfg.get("max_completion_length", GRPO_DEFAULTS["max_completion_length"])}
    return {"ok": counts["rows"] > 0 and counts["ok"] == counts["rows"], "counts": counts, "failures": failures,
            "lengths": lengths, "token_counts": token_count_report(records)}


def grpo_config_problems(cfg: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """Config settings under which offline GRPO rows cannot train as built."""
    probs = dpo_config_problems(cfg, rows)
    method = cfg.get("advantage_method", GRPO_DEFAULTS["advantage_method"])
    if method not in CHECKED_ADVANTAGE_METHODS:
        probs.append(f"advantage_method {method!r}: the rewards are built for mean_center (reward minus the group "
                     f"mean); this check recomputes only {', '.join(CHECKED_ADVANTAGE_METHODS)}")
    if cfg.get("best_completion_emphasis"):
        probs.append(f"best_completion_emphasis {cfg['best_completion_emphasis']!r}: the best completion's advantage "
                     "would be scaled; the builds assume 0.0")
    return probs


#: ``halo_path`` of the two ways the rows are tokenized
TRAINER_PATH = "tokenize_offline_grpo_rows + OfflineGRPODataCollatorWithPadding"
LEAF_PATH = "leaf functions (tokenize_prompt_completions; guard's advantages)"


def degenerate(rewards: list[float]) -> bool:
    """A group the leaf-function path drops under ``drop_degenerate_groups``: fewer than two completions, or
    rewards that are all equal."""
    return len(rewards) < 2 or max(rewards) == min(rewards)


def halo_grpo_fns(tok, cfg: dict[str, Any], eos_ids: frozenset[int], allow_fallback: bool = False):
    """Halo's offline GRPO row path as its script and trainer run it: ``(render, tokenize, path)``. ``render`` is
    the script's chat-template step; ``tokenize`` is ``tokenize_offline_grpo_rows`` followed by the trainer's padding
    collator, whose attention masks say which tokens are context and which are in the loss. Where Halo's trainer
    package does not import: SystemExit, or with ``allow_fallback`` the same composition of its leaf functions
    (``path`` says so). SystemExit too when Halo's own table lacks the config's advantage method."""
    from halo.data.chat_render import render_chat_template  # noqa: PLC0415 — needs --halo-root
    from halo.data.conversation import chat_template_kwargs  # noqa: PLC0415
    from halo.data.pipeline.prompt_completion import (  # noqa: PLC0415
        render_prompt_completions,
        tokenize_prompt_completions,
    )

    tools_field, effort_field = cfg.get("tools_field"), cfg.get("reasoning_effort_field")
    knobs = {k: cfg.get(k, default) for k, default in GRPO_DEFAULTS.items()}

    def render(row):
        # scripts/training/grpo/offline.py render_offline_grpo_row (the script itself imports the model stack)
        kw = chat_template_kwargs(row, False, tools_field, effort_field)
        return render_prompt_completions(partial(render_chat_template, tok, **kw), row["prompt"],
                                         [("completions", c) for c in row["completions"]])

    try:
        from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding  # noqa: PLC0415
        from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows  # noqa: PLC0415
    except ImportError as exc:
        if not allow_fallback:
            raise SystemExit(f"setup error: Halo's offline GRPO trainer code does not import here ({exc}); the check "
                             "runs in the training image. --allow-leaf-fallback composes Halo's leaf functions with "
                             "guard's own advantages instead, which is no check of Halo's") from None

        def tokenize(index, prompt, completions, rewards):
            if knobs["drop_degenerate_groups"] and degenerate(rewards):
                return []
            prompt_ids, completion_ids = tokenize_prompt_completions(
                prompt, completions, tok, max_prompt_length=knobs["max_prompt_length"],
                max_completion_length=knobs["max_completion_length"], truncation_mode="keep_end",
                joint_boundary=False, eos_token_ids=eos_ids)
            # an advantage this module cannot recompute is left unchecked (grpo_config_problems names the method)
            adv = (group_advantages(rewards, knobs["advantage_method"])
                   if knobs["advantage_method"] in CHECKED_ADVANTAGE_METHODS else [None] * len(rewards))
            return [{"context": prompt_ids, "trained": ids, "advantage": a}
                    for ids, a in zip(completion_ids, adv, strict=True)]
        return render, tokenize, LEAF_PATH

    from halo.trainers.grpo.objective.advantages import GROUP_ADVANTAGE_METHODS  # noqa: PLC0415

    if knobs["advantage_method"] not in GROUP_ADVANTAGE_METHODS:
        raise SystemExit(f"setup error: advantage_method {knobs['advantage_method']!r} is not an advantage method of "
                         f"this Halo checkout (it has {', '.join(sorted(GROUP_ADVANTAGE_METHODS))})")
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=tok.pad_token_id)

    def tokenize(index, prompt, completions, rewards):
        cols = tokenize_offline_grpo_rows(
            {"prompt": [prompt], "completions": [completions], "rewards": [rewards]}, [index], processing_class=tok,
            max_prompt_length=knobs["max_prompt_length"], max_completion_length=knobs["max_completion_length"],
            advantage_method=knobs["advantage_method"], best_completion_emphasis=knobs["best_completion_emphasis"],
            eos_token_ids=eos_ids, drop_degenerate_groups=knobs["drop_degenerate_groups"])
        out = []
        for j in range(len(cols["completion_input_ids"])):
            batch = collator([{k: v[j] for k, v in cols.items()}])
            keep = batch["completion_attention_mask"][0].bool()
            ctx = batch["prompt_attention_mask"][0].bool()
            out.append({"context": batch["prompt_input_ids"][0][ctx].tolist(),
                        "trained": batch["completion_input_ids"][0][keep].tolist(),
                        "advantage": float(batch["advantage"][0])})
        return out
    return render, tokenize, TRAINER_PATH


def run_steps(n_train_rows: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Optimizer steps of a run over ``n_train_rows`` completions with the config's batch size, accumulation and
    epochs (one device), and the largest ``save_steps`` that puts four checkpoints inside the run."""
    per_step = int(cfg.get("per_device_train_batch_size", 8)) * int(cfg.get("gradient_accumulation_steps", 1))
    steps = math.ceil(math.ceil(n_train_rows / per_step) * float(cfg.get("num_train_epochs", 3.0)))
    return {"train_completions": n_train_rows, "rows_per_optimizer_step": per_step, "optimizer_steps": steps,
            "save_steps_quarter": max(1, steps // 4)}


def halo_split_steps(data: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """The run's length (:func:`run_steps`) on the train split Halo's own loader makes of ``data``, loaded the way
    its offline GRPO script loads it (``load_script_datasets``: the config's ``test_size`` and ``dataset_ratio``,
    the default data seed). ``{"error": ...}`` when the loader cannot run here."""
    try:
        from halo.data.conversation import TEMPLATE_COLUMN_KNOBS  # noqa: PLC0415 — needs --halo-root
        from halo.data.sources.loading import load_datasets  # noqa: PLC0415

        ds = load_datasets(str(data), cfg.get("test_size"), cfg.get("dataset_ratio"), conversation_field="prompt",
                           template_columns={k: cfg.get(k) for k in TEMPLATE_COLUMN_KNOBS})
    except Exception as exc:    # noqa: BLE001 - reported: the step count is information, not the check
        return {"error": f"{type(exc).__name__}: {exc}"[:400]}
    train = ds["train"]
    out = run_steps(sum(len(c) for c in train["completions"]), cfg)
    return {**out, "train_groups": len(train), "test_groups": len(ds["test"]) if "test" in ds else 0,
            "test_size": cfg.get("test_size"), "source": "halo.data.sources.loading.load_datasets"}


def load_rowmeta(data: str | Path, rowmeta: str | None, n_rows: int) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The guard.build row metadata of ``data`` (``rowmeta``, else the file beside it when there is one), in row
    order; raises SystemExit when it does not describe the rows."""
    p = Path(data)
    path = Path(rowmeta) if rowmeta else p.with_name(p.name[:-len(".jsonl")] + ".rowmeta.jsonl" if p.name.endswith(
        ".jsonl") else p.name + ".rowmeta.jsonl")
    if not path.is_file():
        if rowmeta:
            raise SystemExit(f"--rowmeta {path}: no such file")
        return None, None
    meta = read_jsonl(path)
    if len(meta) < n_rows or any(m.get("row") != i for i, m in enumerate(meta[:n_rows])):
        raise SystemExit(f"{path} does not describe the rows of {data} (rows {n_rows}, metadata {len(meta)})")
    return meta[:n_rows], str(path)


# --------------------------------------------------------------------------- Halo wiring
def halo_tokenize_fn(tok, cfg: dict[str, Any], eos_ids: frozenset[int]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Halo's SFT row tokenization with the config's render knobs (halo/data/pipeline/text_rows.py)."""
    from halo.data.pipeline.text_rows import tokenize_training_row  # noqa: PLC0415

    knobs = {"system_prompt": cfg.get("system_prompt"),
             "model_supports_system_role": cfg.get("model_supports_system_role", True),
             "interleaved_thinking": cfg.get("interleaved_thinking", False),
             "tools_field": cfg.get("tools_field"), "reasoning_effort_field": cfg.get("reasoning_effort_field")}
    field = cfg.get("conversation_field", "messages")
    return lambda row: tokenize_training_row(row, tok, eos_ids, conversation_field=field, **knobs)


def spans_mask_fn(tok, cfg: dict[str, Any], eos_ids: frozenset[int]) -> Callable[[dict[str, Any]], list[int]]:
    """``mask_batch_to_completion_spans`` as ``DataCollatorForCompletionOnlyLM`` calls it (padded rows)."""
    import torch  # noqa: PLC0415 — only the training image has torch

    from halo.data.completion_spans import mask_batch_to_completion_spans, resolve_span_bounds  # noqa: PLC0415
    from halo.data.turn_markers import tokenize_response_template  # noqa: PLC0415

    if cfg.get("packing") or cfg.get("padding_free"):
        raise SystemExit("spans mode models padded rows only; the config packs or runs padding-free: use --mode collator")
    template = cfg.get("assistant_message_template")
    rt = tokenize_response_template(template, tok)
    bounds = resolve_span_bounds(tok, rt, eos_ids)
    last_only = bool(cfg.get("train_on_last_assistant_only", False))

    def mask(enc):
        ids = torch.tensor([enc["input_ids"]])
        batch = mask_batch_to_completion_spans({"input_ids": ids, "labels": ids.clone()}, rt, eos_ids, last_only,
                                               template, tokenizer=tok, span_bounds=bounds)
        return batch["labels"][0].tolist()
    return mask


def collator_mask_fn(tok, cfg: dict[str, Any], model_config, generation_config) -> Callable[[dict[str, Any]], list[int]]:
    """The collator Halo's SFT script builds for flat text rows (scripts/training/sft.py ``_flat_text_collator``)."""
    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415

    collator = select_data_collator(
        tokenizer=tok, padding_free=bool(cfg.get("padding_free", False)), packing=bool(cfg.get("packing", False)),
        train_on_completions_only=bool(cfg.get("train_on_completions_only", True)),
        assistant_message_template=cfg.get("assistant_message_template"),
        pad_to_multiple_of=cfg.get("pad_to_multiple_of"), use_context_parallel=False,
        train_on_last_assistant_only=bool(cfg.get("train_on_last_assistant_only", False)),
        model_config=model_config, generation_config=generation_config,
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", 1)), emit_varlen_one_document=True)
    if collator is None:
        raise SystemExit("Halo selects TRL's own collator for this config: no completion-only mask to check")

    def mask(enc):
        batch = collator([{"input_ids": enc["input_ids"], "attention_mask": enc.get("attention_mask",
                                                                                     [1] * len(enc["input_ids"]))}])
        labels = batch["labels"][0].tolist()
        return labels[:len(enc["input_ids"])]
    return mask


def load_tokenizer(cfg: dict[str, Any], halo_root: Path, tokenizer: str | None, revision: str | None):
    """The model's tokenizer with the config's chat template forced, as Halo sets it up for the run."""
    from transformers import AutoTokenizer  # noqa: PLC0415 — only the training image has transformers

    from halo.model_loading.tokenizer_setup import load_chat_template  # noqa: PLC0415

    name = tokenizer or cfg["model_name_or_path"]
    rev = revision if revision is not None else (cfg.get("model_revision") if not tokenizer else None)
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    template = cfg.get("chat_template")
    if template:
        path = Path(template) if Path(template).is_absolute() else halo_root / template
        tok.chat_template = load_chat_template(str(path))
    return tok, name, rev


def run(args: argparse.Namespace) -> int:
    import yaml  # noqa: PLC0415 — pyyaml is the optional `check` extra

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fmt = args.format or detect_format(args.data)
    report: dict[str, Any] = {"dataset": str(args.data), "config": str(args.config), "mode": args.mode,
                              "format": fmt, "halo_root": str(args.halo_root)}
    probs = config_problems(cfg) if fmt == "sft" else []
    report["config_problems"] = probs
    sys.path.insert(0, str(Path(args.halo_root).resolve()))
    import transformers  # noqa: PLC0415 — only the training image has transformers
    from transformers import AutoConfig, GenerationConfig  # noqa: PLC0415

    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415 — needs --halo-root

    report["transformers_version"] = transformers.__version__
    tok, name, rev = load_tokenizer(cfg, Path(args.halo_root), args.tokenizer, args.revision)
    try:
        model_config = AutoConfig.from_pretrained(name, revision=rev)
    except Exception:       # noqa: BLE001 - a tokenizer-only directory: the eos set falls back to the tokenizer's
        model_config = None
    try:
        generation_config = GenerationConfig.from_pretrained(name, revision=rev)
    except Exception:       # noqa: BLE001
        generation_config = None
    eos_ids = resolve_eos_token_ids(tok, model_config, generation_config)
    report["eos_tokens"] = sorted(tok.convert_ids_to_tokens(sorted(eos_ids)))
    rows = list(read_jsonl(args.data))
    if args.limit:
        rows = rows[:args.limit]
    if fmt == "dpo":
        probs = dpo_config_problems(cfg, rows)
        report["config_problems"] = probs
        render, tokenize = halo_dpo_fns(tok, cfg, eos_ids)
        result = check_dpo_rows(rows, render, tokenize, lambda ids: tok.decode(ids))
    elif fmt == "grpo":
        probs = grpo_config_problems(cfg, rows)
        report["config_problems"] = probs
        meta, report["rowmeta"] = load_rowmeta(args.data, args.rowmeta, len(rows))
        try:
            render, tokenize, report["halo_path"] = halo_grpo_fns(tok, cfg, eos_ids, getattr(args, "allow_leaf_fallback", False))
        except SystemExit as exc:
            print(f"{exc} [Halo checkout: {args.halo_root}]", file=sys.stderr)
            return 2
        report["halo_trainer_path"] = report["halo_path"] == TRAINER_PATH
        terminators = {t: tok.convert_tokens_to_ids(t) for t in (RETURN, CALL)}
        result = check_grpo_rows(rows, meta, render, tokenize,
                                 lambda text: tok(text, add_special_tokens=False)["input_ids"],
                                 lambda ids: tok.decode(ids), terminators, eos_ids,
                                 tok.bos_token_id, cfg)
        if not args.limit:
            report["steps"] = halo_split_steps(args.data, cfg)
    else:
        mask = (collator_mask_fn(tok, cfg, model_config, generation_config) if args.mode == "collator"
                else spans_mask_fn(tok, cfg, eos_ids))
        result = check_rows(rows, halo_tokenize_fn(tok, cfg, eos_ids), mask, lambda ids: tok.decode(ids),
                            cfg.get("conversation_field", "messages"))
    report.update(result)
    report["ok"] = result["ok"] and not probs
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("ok", "format", "mode", "transformers_version", "eos_tokens", "counts",
                                             "config_problems", "halo_path", "halo_trainer_path", "lengths",
                                             "steps", "token_counts")
                      if k in report}))
    for f in report["failures"][:5]:
        print(f"row {f['row']}: {'; '.join(f['problems'])}\n  trained: {f.get('trained_text_head', '')[:200]!r}")
    return 0 if report["ok"] else 1


def detect_format(path: str | Path) -> str:
    """``dpo`` when the first row is a preference pair, ``grpo`` when it is a scored group, else ``sft``."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if "completions" in row and "rewards" in row:
                    return "grpo"
                return "dpo" if "chosen" in row and "rejected" in row else "sft"
    return "sft"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check Halo's SFT loss mask (or DPO pair / offline GRPO group "
                                             "tokenization) on guard rows")
    ap.add_argument("data", help="guard.build sft output, a DPO file or an offline GRPO file (JSONL)")
    ap.add_argument("--format", choices=["sft", "dpo", "grpo"], default=None, help="default: from the first row")
    ap.add_argument("--config", required=True, help="the resolved Halo config the run launches")
    ap.add_argument("--rowmeta", default=None,
                    help="grpo: guard.build's row metadata, for the token-count comparison by reply shape (default: "
                         "<data stem>.rowmeta.jsonl when it exists)")
    ap.add_argument("--halo-root", required=True, help="the Halo checkout `halo launch --root` runs")
    ap.add_argument("--mode", choices=["collator", "spans"], default="collator")
    ap.add_argument("--tokenizer", default=None, help="tokenizer id or directory (default: the config's model)")
    ap.add_argument("--revision", default=None, help="tokenizer revision (default: the config's model_revision)")
    ap.add_argument("--limit", type=int, default=0, help="check only the first N rows (default: all)")
    ap.add_argument("--allow-leaf-fallback", action="store_true",
                    help="grpo: where Halo's trainer package does not import, compose its leaf functions with guard's "
                         "own advantages instead of stopping (not a check of Halo's advantages or dropped groups)")
    ap.add_argument("--json", default=None, help="write the full report here")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
