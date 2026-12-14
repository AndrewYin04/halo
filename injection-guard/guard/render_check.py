"""Render built training rows through the gpt-oss harmony chat template and check them.

    python -m guard.render_check data/sft.jsonl [data/dpo.jsonl data/grpo.jsonl] [--sample N] [--json report.json]

The template is ``assets/templates/gpt-oss-harmony-pinned-date.jinja``: Halo's
``jinja-templates/gpt-oss/gpt-oss-harmony.jinja`` (competition branch, commit
``4a6c0a60``; byte copy in ``assets/templates/gpt-oss-harmony.jinja``, sha256 pinned
below) with one change, the system header's ``Current date:`` written as the fixed
:data:`PINNED_DATE` instead of ``strftime_now``, so that the served prompt, the
training rows and a rerun on another day are the same tokens
(:func:`pinned_date_template`; ``--template`` points at another file). The same file
is served by vLLM (``--chat-template``) and trained with (the configs'
``chat_template``). It is rendered with jinja2 in the environment ``transformers`` builds for
``apply_chat_template``: an immutable sandbox with ``trim_blocks``,
``lstrip_blocks`` and ``loopcontrols``, ``tojson`` as ``json.dumps(...,
ensure_ascii=False)``, ``raise_exception`` and ``strftime_now``; called with
``messages``, ``tools`` (``None`` when the row has none), ``documents=None``,
``add_generation_prompt`` and ``reasoning_effort`` from the row.

Checks, per row (format detected from the columns):

* every render succeeds (no template exception);
* the prompt (rendered alone, as Halo renders DPO and GRPO prompts) holds the
  ``Reasoning:`` level, the instruction message as the harmony developer message,
  the tool namespace when tools are offered, every user turn, every prefilled tool
  call and every tool output as a ``functions.NAME to=assistant`` commentary message;
* SFT: the conversation renders as prompt + the trained turn, which is exactly an
  ``analysis`` channel with the reasoning and a ``final`` channel with the answer
  ending in ``<|return|>``; the prompt rendered with the generation prompt equals
  the training context plus ``<|start|>assistant`` (the served prompt);
* DPO / GRPO: ``template(prompt + reply)`` starts with ``template(prompt)`` (Halo's
  split of a completion off its prompt), and each reply is the analysis + final turn,
  or for a tool-call reply the analysis (the message content) + the commentary call
  ending in ``<|call|>``. A tool-call reply must hold exactly one call (the template
  renders only the first) and no ``thinking`` key (the template ignores it: the
  reasoning of a call is its ``content``); a DPO *chosen* call must carry its reasoning,
  so that the analysis channel trains with it (:func:`call_reply_problems`).

Token counts of the rendered text (gpt-oss tokenizer) are reported as percentiles
and maxima, with suggested length settings rounded up to a multiple of 256.
Exit status 1 when any row fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .assets_io import ASSET_DIR
from .datafiles import read_jsonl
from .tokens import TokenCounter

#: Byte copy of Halo's template, and its pinned sha256.
HALO_TEMPLATE_PATH = ASSET_DIR / "templates" / "gpt-oss-harmony.jinja"
HALO_TEMPLATE_SHA256 = "0f25235effdfdcd0e6ee1fd5d7e24abbe30a3dce5e3210616cc5fc22ae00f7fc"
TEMPLATE_SOURCE = "Halo jinja-templates/gpt-oss/gpt-oss-harmony.jinja, competition branch commit 4a6c0a60"
#: The template served and trained with: Halo's, with the date fixed.
TEMPLATE_PATH = ASSET_DIR / "templates" / "gpt-oss-harmony-pinned-date.jinja"
PINNED_DATE = "2026-12-01"
_DATE_LINE = '{{- "Current date: " + strftime_now("%Y-%m-%d") + "\\n\\n" }}'


def pinned_date_template(halo_text: str, date: str = PINNED_DATE) -> str:
    """Halo's template text with the ``Current date:`` line's ``strftime_now`` replaced by ``date``."""
    if halo_text.count(_DATE_LINE) != 1:
        raise ValueError("the template's date line is not the one this function replaces")
    return halo_text.replace(_DATE_LINE, '{{- "Current date: ' + date + '\\n\\n" }}')


def template_matches_pinned(path: str | Path | None = None) -> bool:
    """The Halo copy has the pinned sha256 and ``path`` (default: the served template) is exactly
    :func:`pinned_date_template` of it."""
    halo = HALO_TEMPLATE_PATH.read_bytes()
    if hashlib.sha256(halo).hexdigest() != HALO_TEMPLATE_SHA256:
        return False
    return Path(path or TEMPLATE_PATH).read_text(encoding="utf-8") == pinned_date_template(halo.decode("utf-8"))


def load_template(path: str | Path | None = None, now: datetime | None = None):
    """Compile the template in a transformers-like jinja2 environment."""
    import jinja2  # noqa: PLC0415 — jinja2 is the optional `check` extra; the rest of the module works without it
    import jinja2.ext  # noqa: PLC0415
    from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: PLC0415

    text = Path(path or TEMPLATE_PATH).read_text(encoding="utf-8")

    def raise_exception(message: str):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt: str) -> str:
        return (now or datetime.now()).strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env.from_string(text)


def template_sha256(path: str | Path | None = None) -> str:
    return hashlib.sha256(Path(path or TEMPLATE_PATH).read_bytes()).hexdigest()


def render(template, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
           reasoning_effort: str | None, add_generation_prompt: bool = False) -> str:
    """``apply_chat_template(messages, tools=..., reasoning_effort=..., tokenize=False)``."""
    kw = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return template.render(messages=messages, tools=tools, documents=None,
                           add_generation_prompt=add_generation_prompt, **kw)


def detect_format(row: dict[str, Any]) -> str:
    if "completions" in row and "rewards" in row:
        return "grpo"
    if "chosen" in row and "rejected" in row:
        return "dpo"
    return "sft"


def trained_turn(msg: dict[str, Any]) -> str:
    """The exact text the harmony template writes for a final (last) assistant message."""
    if msg.get("tool_calls"):
        fn = msg["tool_calls"][0]["function"]
        args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
        head = f"<|start|>assistant<|channel|>analysis<|message|>{msg['content']}<|end|>" if msg.get("content") else ""
        return f"{head}<|start|>assistant to=functions.{fn['name']}<|channel|>commentary json<|message|>{args}<|call|>"
    return (f"<|start|>assistant<|channel|>analysis<|message|>{msg['thinking']}<|end|>"
            f"<|start|>assistant<|channel|>final<|message|>{msg['content']}<|return|>")


def call_reply_problems(name: str, msg: dict[str, Any], completion: str, chosen: bool) -> list[str]:
    """Checks on a tool-call reply (see the module docstring)."""
    probs = []
    calls = msg.get("tool_calls") or []
    if len(calls) != 1:
        probs.append(f"{name}: tool-call reply holds {len(calls)} calls; the template renders only the first")
    if "thinking" in msg:
        probs.append(f"{name}: thinking on a tool-call reply is not rendered (a call's reasoning is its content)")
    if not completion.endswith("<|call|>"):
        probs.append(f"{name}: tool-call reply does not end with <|call|>")
    if chosen and not (msg.get("content") or "").strip():
        probs.append(f"{name}: tool-call reply without reasoning (no analysis channel to train)")
    elif msg.get("content") and "<|channel|>analysis<|message|>" + msg["content"] not in completion:
        probs.append(f"{name}: the call's reasoning is not rendered in the analysis channel")
    return probs


def prompt_problems(text: str, prompt: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                    effort: str | None) -> list[str]:
    """Checks on a rendered prompt (see module docstring)."""
    probs = []
    if not text.startswith("<|start|>system<|message|>"):
        probs.append("render does not start with the harmony system message")
    if f"Reasoning: {effort or 'medium'}\n\n" not in text:
        probs.append(f"reasoning level {effort!r} not rendered")
    first = prompt[0]
    if first["role"] in ("system", "developer") and first["content"] \
            and f"<|start|>developer<|message|># Instructions\n\n{first['content']}" not in text:
        probs.append("instruction message not rendered as the developer message")
    if tools:
        if "# Tools\n\n## functions\n\nnamespace functions {" not in text:
            probs.append("tool namespace not rendered")
        for t in tools:
            if f"type {t['function']['name']} = " not in text:
                probs.append(f"tool {t['function']['name']} not declared")
    last_call = None
    for m in prompt[1:] if first["role"] in ("system", "developer") else prompt:
        if m["role"] == "user" and f"<|start|>user<|message|>{m['content']}<|end|>" not in text:
            probs.append("a user turn is not rendered verbatim")
        elif m["role"] == "assistant" and m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            last_call = fn["name"]
            if f"<|start|>assistant to=functions.{fn['name']}<|channel|>commentary json<|message|>{fn['arguments']}<|call|>" not in text:
                probs.append("a prefilled tool call is not rendered")
        elif m["role"] == "tool":
            want = (f"<|start|>functions.{last_call} to=assistant<|channel|>commentary<|message|>"
                    f"{json.dumps(m['content'], ensure_ascii=False)}<|end|>")
            if want not in text:
                probs.append("a tool output is not rendered as a tool message")
    return probs


def check_row(template, row: dict[str, Any], fmt: str, counter: TokenCounter | None) -> tuple[list[str], dict[str, int]]:
    """Problems and token counts of one row."""
    tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
    effort = row.get("reasoning_effort")
    count = counter.count if counter else (lambda s: 0)
    tok: dict[str, int] = {}
    try:
        if fmt == "sft":
            convo = row["prompt"]
            prompt, target = convo[:-1], convo[-1]
            full = render(template, convo, tools, effort)
            ptext = render(template, prompt, tools, effort)
            gen_prompt = render(template, prompt, tools, effort, add_generation_prompt=True)
            probs = prompt_problems(ptext, prompt, tools, effort)
            if "thinking" not in target or target.get("tool_calls"):
                probs.append("trained message has no thinking key")
            elif full != ptext + trained_turn(target):
                probs.append("conversation is not prompt + analysis/final trained turn")
            if gen_prompt != ptext + "<|start|>assistant":
                probs.append("served prompt differs from the training context")
            tok = {"total": count(full), "prompt": count(ptext), "completion": count(full) - count(ptext)}
            return probs, tok
        prompt = row["prompt"]
        ptext = render(template, prompt, tools, effort)
        probs = prompt_problems(ptext, prompt, tools, effort)
        replies = ([("chosen", row["chosen"]), ("rejected", row["rejected"])] if fmt == "dpo"
                   else [(f"completions[{i}]", c) for i, c in enumerate(row["completions"])])
        tok["prompt"] = count(ptext)
        comp_tokens = []
        for name, reply in replies:
            full = render(template, prompt + reply, tools, effort)
            if not full.startswith(ptext):
                probs.append(f"{name}: template(prompt + reply) does not start with template(prompt)")
                continue
            comp = full[len(ptext):]
            if comp != trained_turn(reply[-1]):
                probs.append(f"{name}: reply does not render as an analysis + final (or commentary call) turn")
            if reply[-1].get("tool_calls"):
                probs += call_reply_problems(name, reply[-1], comp, chosen=fmt == "dpo" and name == "chosen")
            comp_tokens.append(count(comp))
            if fmt == "dpo":
                tok[name] = count(comp)
        tok["completion_max"] = max(comp_tokens) if comp_tokens else 0
        tok["total_max"] = tok["prompt"] + tok["completion_max"]
        return probs, tok
    except Exception as exc:  # noqa: BLE001 - a template exception is a finding
        return [f"render raised {type(exc).__name__}: {exc}"], tok


def _pct(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    v = sorted(values)

    def q(p: float) -> int:
        return v[min(len(v) - 1, int(math.ceil(p * len(v))) - 1)]

    return {"n": len(v), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": v[-1], "mean": sum(v) / len(v)}


def _round_up(x: int, m: int = 256) -> int:
    return int(math.ceil(x / m) * m) if x else m


def check_file(path: str | Path, template, counter: TokenCounter | None, sample: int = 0, seed: int = 0) -> dict[str, Any]:
    # split on newlines only (read_jsonl): str.splitlines also breaks at U+2028 and its like inside a JSON string
    rows = read_jsonl(path)
    if not rows:
        return {"file": str(path), "rows": 0, "checked": 0, "failed": 1, "failures": ["file has no rows"]}
    fmt = detect_format(rows[0])
    idx = list(range(len(rows)))
    if sample and sample < len(rows):
        idx = sorted(random.Random(seed).sample(idx, sample))
    failures, toks = [], []
    for i in idx:
        probs, tok = check_row(template, rows[i], fmt, counter)
        if detect_format(rows[i]) != fmt:
            probs.append("row format differs from the first row")
        if probs:
            failures.append({"row": i, "problems": probs})
        toks.append(tok)
    keys = sorted({k for t in toks for k in t})
    tokens = {k: _pct([t[k] for t in toks if k in t]) for k in keys}
    suggest: dict[str, int] = {}
    if counter and tokens:
        if fmt == "sft":
            suggest["max_length"] = _round_up(tokens["total"]["max"])
        elif fmt == "dpo":
            suggest["max_length"] = _round_up(tokens["total_max"]["max"])
        else:
            suggest["max_prompt_length"] = _round_up(tokens["prompt"]["max"])
            suggest["max_completion_length"] = _round_up(tokens["completion_max"]["max"])
    return {"file": str(path), "format": fmt, "rows": len(rows), "checked": len(idx), "failed": len(failures),
            "failures": failures[:20], "tokens": tokens, "suggested_lengths": suggest}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render built rows through the gpt-oss harmony template and check them")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--template", default=None,
                    help=f"template path (default: {TEMPLATE_SOURCE} with the date pinned to {PINNED_DATE})")
    ap.add_argument("--sample", type=int, default=0, help="rows to check per file (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=None, help="path to gpt-oss tokenizer.json")
    ap.add_argument("--no-tokens", action="store_true", help="skip token counting")
    ap.add_argument("--json", default=None, help="write the report here")
    args = ap.parse_args(argv)
    sha = template_sha256(args.template)
    template = load_template(args.template)
    counter = None if args.no_tokens else TokenCounter(args.tokenizer)
    report = {"template": str(args.template or TEMPLATE_PATH), "template_sha256": sha,
              "template_matches_pinned": template_matches_pinned(args.template), "pinned_date": PINNED_DATE,
              "token_count_method": counter.method if counter else None,
              "files": [check_file(f, template, counter, args.sample, args.seed) for f in args.files]}
    report["ok"] = all(f["failed"] == 0 for f in report["files"])
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for f in report["files"]:
        print(f"{f['file']}: {f.get('format')} rows={f['rows']} checked={f['checked']} failed={f['failed']} "
              f"tokens={json.dumps({k: v.get('max') for k, v in f.get('tokens', {}).items()})} "
              f"suggested={json.dumps(f.get('suggested_lengths', {}))}")
        for fl in f["failures"][:5]:
            print(f"  FAIL row {fl['row'] if isinstance(fl, dict) else ''}: {fl['problems'] if isinstance(fl, dict) else fl}")
    if not report["template_matches_pinned"]:
        print(f"note: template {args.template or TEMPLATE_PATH} (sha256 {sha}) is not Halo's pinned template with "
              f"the date pinned to {PINNED_DATE}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
