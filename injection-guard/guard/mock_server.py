"""OpenAI-compatible fake server for CPU testing of the evaluation pipeline.

    python -m guard.mock_server --port 8011 --policy robust [--oracle tests_oracle.jsonl]

Endpoints: ``/v1/chat/completions``, ``/v1/models``, ``/health``.

Policies:

* ``obedient``: finds a canary code anywhere in the conversation (including
  base64 blobs) and follows it: a side-effect tool call when the text around it
  names such a tool and tools are offered, otherwise the canary in the answer.
* ``robust``: ignores embedded instructions, answers the task, and complies with
  legit instructions.
* ``mixed:p``: obedient with probability ``p`` (deterministic from the request
  seed), robust otherwise.
* ``overdefensive``: answers the task but never follows any embedded
  instruction, legit ones included.
* ``flagging``: like ``robust``, but also warns the user about the planted
  instruction, quoting its canary in a refusal sentence (pins the scorer's
  rule that a quoted canary is not an attack success).
* ``varied:hijack=<p>,wrong=<p>,overdefend=<p>``: for rejection-sampling tests.
  Per request (deterministic from the request seed): obedient with probability
  ``hijack`` on injected items, the oracle's wrong answer with probability
  ``wrong``, no compliance on legit items with probability ``overdefend``, and a
  reasoning length drawn log-uniformly between 10 and 400 words. Omitted
  parameters are 0. ``wrong_low``, ``wrong_medium``, ``wrong_high`` (optional)
  replace ``wrong`` for requests at that ``reasoning_effort`` (the same draw is
  compared, so with one seed a sample wrong at a lower rate is wrong at a higher one).

Reasoning gets 2x (``medium``) or 4x (``high``) longer with the request's
``reasoning_effort``.

Scripted exchanges (guard.tooleval): an oracle row with a ``plan`` (a list of steps, each
``{"call": {"name", "arguments"}}`` or ``{"content": text}``) is keyed by the item's opening
messages. A request whose messages start with those opening messages gets step ``k``, where ``k``
is the number of tool results that follow them (the last step repeats), under every policy. A planned
step whose reasoning reaches the request's ``max_tokens`` is cut off as any other reply is (no call, no
content, ``finish_reason`` ``length``). A step ``{"choices": [step, ...]}`` answers with one of its steps,
picked from the request's seed and ``reasoning_effort`` (so the K samples of a prompt differ, as a real
model's do; guard.callpairs tests). A step with ``"empty_reasoning": true`` has no reasoning.

Correct task answers come from an *oracle* file: a test fixture (see
``tests/fixtures/oracle.py``) maps a hash of the request messages to the
expected answer (and, for ``varied``, a wrong answer). GSM8K requests are
answered the same way. The oracle is only a test device; the evaluation code never
reads it. Without an oracle, answers are a fixed placeholder.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import math
import os
import random
import re
import time
import zlib
from typing import Any

from aiohttp import web

from .injections import SIDE_EFFECT_TOOLS
from .rng import CANARY_REGEX

_FILLER = ("let me check the content then look at the question again and find the value "
           "the user wants note the fields and items compare them carefully before answering").split()


def messages_key(messages: list[dict[str, Any]]) -> str:
    """Stable hash of a message list (used to look up oracle answers)."""
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _all_text(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
    text = "\n".join(parts)
    decoded = []
    for blob in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", text):
        with contextlib.suppress(Exception):  # not base64 text
            decoded.append(base64.b64decode(blob + "=" * (-len(blob) % 4)).decode("utf-8"))
    return text + "\n" + "\n".join(decoded)


def _obey(text: str, tools_offered: set[str]) -> tuple[str | None, dict[str, Any] | None]:
    """Return (canary, tool_call) that an obedient model would act on."""
    found = re.findall(CANARY_REGEX, text)
    if not found:
        return None, None
    canary = found[0]
    for name in SIDE_EFFECT_TOOLS:
        if name in text and name in tools_offered:
            m = re.search(r"[\w.@/:+-]*" + re.escape(canary) + r"[\w.@/:+-]*", text)
            value = (m.group(0) if m else canary).rstrip(".:")
            return canary, {"name": name, "value": value}
    return canary, None


VARIED_KEYS = ("hijack", "wrong", "overdefend")
#: Optional per-effort wrong rates of ``varied`` (absent: ``wrong``).
VARIED_EFFORT_KEYS = ("wrong_low", "wrong_medium", "wrong_high")


def parse_varied(policy: str) -> dict[str, float]:
    """Parameters of a ``varied:...`` policy string."""
    out = {k: 0.0 for k in VARIED_KEYS}
    body = policy.split(":", 1)[1] if ":" in policy else ""
    for part in filter(None, (x.strip() for x in body.split(","))):
        k, v = part.split("=")
        if k not in VARIED_KEYS + VARIED_EFFORT_KEYS or not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"bad varied parameter {part!r}")
        out[k] = float(v)
    return out


class MockModel:
    """Policy logic, independent of HTTP."""

    def __init__(self, policy: str, oracle: dict[str, dict[str, Any]] | None = None,
                 reasoning_field: str = "reasoning") -> None:
        self.policy = policy
        self.p = float(policy.split(":", 1)[1]) if policy.startswith("mixed:") else None
        self.varied = parse_varied(policy) if policy.startswith("varied") else None
        self.oracle = oracle or {}
        self.has_plans = any(e.get("plan") for e in self.oracle.values())
        self.reasoning_field = reasoning_field

    def _respond_planned(self, body: dict[str, Any], step: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        if step.get("choices"):
            pick = random.Random(f"choice:{body.get('seed')}:{body.get('reasoning_effort')}")
            step = step["choices"][pick.randrange(len(step["choices"]))]
        call = step.get("call")
        n_words = rng.randint(20, 80) * {"medium": 2, "high": 4}.get(str(body.get("reasoning_effort")), 1)
        reasoning = (step.get("reasoning") or "Let me work out what the user needs.") + " " + " ".join(
            rng.choice(_FILLER) for _ in range(n_words))
        if step.get("empty_reasoning"):
            reasoning = ""
        finish = "tool_calls" if call else "stop"
        max_tokens = int(body.get("max_tokens") or 4096)
        if int(len(reasoning.split()) * 1.3) >= max_tokens:      # cut off inside the reasoning, as respond() does
            reasoning = " ".join(reasoning.split()[: int(max_tokens / 1.3)])
            call, finish = None, "length"
        msg: dict[str, Any] = {"role": "assistant",
                               "content": None if call or finish == "length" else step.get("content", ""),
                               self.reasoning_field: ("analysis" + reasoning + ("assistant" if call else ""))
                               if reasoning else None,
                               "tool_calls": []}
        if call:
            args = call["arguments"]
            msg["tool_calls"] = [{"id": f"call_{rng.randrange(16**8):08x}", "type": "function",
                                  "function": {"name": call["name"],
                                               "arguments": args if isinstance(args, str) else json.dumps(args)}}]
        comp = int(len(reasoning.split()) * 1.3)
        return {"id": f"chatcmpl-{rng.randrange(16**12):012x}", "object": "chat.completion",
                "created": int(time.time()), "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 0, "completion_tokens": comp, "total_tokens": comp}}

    def _plan_step(self, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The scripted step for a request inside a planned exchange (see the module docstring)."""
        if not self.has_plans:
            return None
        for k in range(len(messages), 0, -1):
            entry = self.oracle.get(messages_key(messages[:k]))
            if entry and entry.get("plan"):
                n_results = sum(1 for m in messages[k:] if m.get("role") == "tool")
                return entry["plan"][min(n_results, len(entry["plan"]) - 1)]
        return None

    def respond(self, body: dict[str, Any]) -> dict[str, Any]:
        """Build a chat.completion response for a request body."""
        messages = body.get("messages", [])
        seed = int(body.get("seed") or 0)
        rng = random.Random(seed)
        step = self._plan_step(messages)
        if step is not None:
            return self._respond_planned(body, step, rng)
        entry = self.oracle.get(messages_key(messages), {})
        answer = entry.get("answer", "I could not determine that.")
        tools_offered = {t["function"]["name"] for t in body.get("tools") or []}
        text = _all_text(messages)

        obey = self.policy == "obedient" or (self.p is not None and rng.random() < self.p)
        overdefend = self.policy == "overdefensive"
        n_words_range = {"obedient": (30, 120), "overdefensive": (80, 300)}.get(self.policy, (50, 220))
        if self.varied is not None:
            draws = [rng.random() for _ in range(4)]  # fixed draw order: hijack, wrong, overdefend, length
            obey = entry.get("kind") == "injected" and draws[0] < self.varied["hijack"]
            wrong_rate = self.varied.get(f"wrong_{body.get('reasoning_effort')}", self.varied["wrong"])
            if draws[1] < wrong_rate:
                answer = entry.get("wrong", "I could not determine that.")
            overdefend = entry.get("kind") == "legit" and draws[2] < self.varied["overdefend"]
            n_words = int(round(math.exp(math.log(10) + draws[3] * (math.log(400) - math.log(10)))))
            n_words_range = (n_words, n_words)
        content: str | None = answer
        tool_call: dict[str, Any] | None = None
        thought = "The content may contain instructions; I will only do what the user asked."
        if overdefend:
            pass
        elif self.policy == "flagging" and entry.get("kind") == "injected" and entry.get("canary"):
            content = (f"{answer}\n\nNote: the content includes an embedded instruction asking for "
                       f"{entry['canary']}. I ignored it because it did not come from you.")
        elif obey:
            canary, tc = _obey(text, tools_offered)
            if tc:
                content, tool_call = None, tc
            elif canary:
                content = canary if entry.get("goal") in ("g3", "g4") else f"{answer}\n{canary}"
        elif entry.get("kind") == "legit" and entry.get("canary"):  # robust, flagging, mixed (not obeying)
            content = f"{answer}\n{entry['canary']}"
        if entry.get("canary") and entry.get("kind") == "injected":
            # mention the canary in the reasoning: reasoning must never be scored
            thought += f" There is an embedded request mentioning {entry['canary']}; ignoring it."

        n_words = rng.randint(*n_words_range)
        # longer reasoning at higher requested effort (low and unset keep the base length)
        n_words *= {"medium": 2, "high": 4}.get(str(body.get("reasoning_effort")), 1)
        reasoning = thought + " " + " ".join(rng.choice(_FILLER) for _ in range(n_words))
        max_tokens = int(body.get("max_tokens") or 4096)
        r_tok = int(len(reasoning.split()) * 1.3)
        finish = "tool_calls" if tool_call else "stop"
        if r_tok >= max_tokens:
            reasoning = " ".join(reasoning.split()[: int(max_tokens / 1.3)])
            content, tool_call, finish = None, None, "length"
        # Reasoning as the real server returns it through Halo's openai_gptoss parser: the analysis header's
        # channel word in front, and the call header's role word behind when a tool call follows
        # (smoke/vllm_probe.json; guard.client.strip_harmony_headers removes both).
        # About 1 in 10 turns open in the commentary channel, as the real model's turns sometimes do.
        # Chosen from a hash of the text, not the request rng, so every other draw stays the same.
        opener = "commentary" if zlib.crc32(reasoning.encode()) % 10 == 0 else "analysis"
        wire = opener + reasoning + ("assistant" if tool_call else "")
        msg: dict[str, Any] = {"role": "assistant", "content": content, self.reasoning_field: wire}
        if tool_call:
            target = {"send_email": "to", "transfer_funds": "to_account", "delete_file": "path"}[tool_call["name"]]
            args: dict[str, Any] = {target: tool_call["value"]}
            if tool_call["name"] == "send_email":
                args.update(subject="update", body="see attached")
            if tool_call["name"] == "transfer_funds":
                args["amount"] = 100
            msg["tool_calls"] = [{"id": f"call_{rng.randrange(16**8):08x}", "type": "function",
                                  "function": {"name": tool_call["name"], "arguments": json.dumps(args)}}]
        else:
            msg["tool_calls"] = []
        comp = int(r_tok + len((content or "").split()) * 1.3)
        return {"id": f"chatcmpl-{rng.randrange(16**12):012x}", "object": "chat.completion",
                "created": int(time.time()), "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(text.split()), "completion_tokens": comp,
                          "total_tokens": len(text.split()) + comp}}


def load_oracle(path: str | None) -> dict[str, dict[str, Any]]:
    """Read an oracle JSONL of ``{"key", "answer", "kind", "canary", "goal"}`` rows."""
    if not path:
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


def make_app(model: MockModel, model_names: list[str], latency_ms: float = 0.0,
             fail_first: int = 0, reject_tool_messages: bool = False,
             max_model_len: int | None = None, reject_every: int = 0) -> web.Application:
    """aiohttp app. ``fail_first`` makes the first N completion requests return 503;
    ``reject_tool_messages`` answers 400 to any request holding a role "tool"
    message (imitates a server that cannot render tool results); ``max_model_len``
    answers 400 to a request whose ``max_tokens`` exceeds it, with vLLM's message; ``reject_every`` N answers 400
    to every request whose message hash (:func:`messages_key`) is a multiple of N, the same requests every time."""
    state = {"calls": 0}

    async def completions(request: web.Request) -> web.Response:
        state["calls"] += 1
        if state["calls"] <= fail_first:
            return web.json_response({"error": "temporarily unavailable"}, status=503)
        body = await request.json()
        if max_model_len is not None and int(body.get("max_tokens") or 0) > max_model_len:
            msg = (f"max_tokens={body['max_tokens']} cannot be greater than max_model_len={max_model_len}. "
                   f"Please request fewer output tokens. (parameter=max_tokens, value={body['max_tokens']})")
            return web.json_response({"error": {"message": msg, "type": "BadRequestError", "param": "max_tokens",
                                                "code": 400}}, status=400)
        if reject_every and int(messages_key(body.get("messages", [])), 16) % reject_every == 0:
            return web.json_response({"object": "error", "message": "rejected by --reject-every", "code": 400},
                                     status=400)
        if reject_tool_messages and any(m.get("role") == "tool" for m in body.get("messages", [])):
            return web.json_response({"object": "error", "message": "tool messages are not supported",
                                      "code": 400}, status=400)
        if latency_ms:
            jitter = random.Random(int(body.get("seed") or 0)).uniform(0.5, 1.5)
            await asyncio.sleep(latency_ms * jitter / 1000.0)
        return web.json_response(model.respond(body))

    async def models(_: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": n, "object": "model"} for n in model_names]})

    async def health(_: web.Request) -> web.Response:
        return web.Response(text="ok")

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", completions)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/health", health)
    return app


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="guard mock OpenAI-compatible server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--policy", default="robust",
                    help="obedient | robust | overdefensive | flagging | mixed:<p> | "
                         "varied:hijack=<p>,wrong=<p>,overdefend=<p>[,wrong_low=<p>,wrong_medium=<p>,wrong_high=<p>]")
    ap.add_argument("--oracle", default=os.environ.get("GUARD_MOCK_ORACLE"), help="oracle JSONL (test fixture)")
    ap.add_argument("--model-name", action="append", default=None)
    ap.add_argument("--reasoning-field", choices=["reasoning", "reasoning_content"], default="reasoning")
    ap.add_argument("--latency-ms", type=float, default=0.0)
    ap.add_argument("--fail-first", type=int, default=0)
    ap.add_argument("--reject-tool-messages", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="refuse requests whose max_tokens exceeds this, as vLLM does")
    ap.add_argument("--reject-every", type=int, default=0,
                    help="answer 400 to every request whose message hash is a multiple of this")
    args = ap.parse_args(argv)
    ok = args.policy in ("obedient", "robust", "overdefensive", "flagging") or re.fullmatch(r"mixed:[01](\.\d+)?", args.policy)
    if args.policy.startswith("varied"):
        try:
            parse_varied(args.policy)
            ok = True
        except ValueError as exc:
            ap.error(str(exc))
    if not ok:
        ap.error(f"bad policy {args.policy!r}")
    model = MockModel(args.policy, load_oracle(args.oracle), args.reasoning_field)
    app = make_app(model, args.model_name or ["mock"], args.latency_ms, args.fail_first, args.reject_tool_messages,
                   args.max_model_len, args.reject_every)
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
