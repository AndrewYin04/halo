"""Async OpenAI-compatible chat client for a vLLM server.

* ``reasoning_effort`` is sent as a top-level request field (vLLM convention).
* Reasoning text is read from ``message.reasoning`` and falls back to
  ``message.reasoning_content``.
* Retries with exponential backoff on connection errors, timeouts, 429 and 5xx.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import aiohttp

from .rng import derive_seed

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class ClientConfig:
    """Request and transport settings."""

    server_url: str
    model: str
    max_tokens: int = 4096
    temperature: float = 1.0
    top_p: float = 1.0
    reasoning_effort: str | None = "low"
    timeout_s: float = 900.0
    max_retries: int = 5
    backoff_base_s: float = 1.0
    api_key: str | None = None


def base_url(server_url: str) -> str:
    """Normalize ``http://host:8000`` or ``.../v1`` to ``.../v1``."""
    u = server_url.rstrip("/")
    return u if u.endswith("/v1") else u + "/v1"


def request_seed(run_seed: int, item_id: str) -> int:
    """Per-request sampling seed derived from the run seed and the item id."""
    return derive_seed("request", run_seed, item_id) % (2**31 - 1)


class ChatClient:
    """Use as ``async with ChatClient(cfg) as c: await c.complete(...)``."""

    def __init__(self, cfg: ClientConfig) -> None:
        self.cfg = cfg
        self.url = base_url(cfg.server_url)
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> ChatClient:
        key = self.cfg.api_key or os.environ.get("GUARD_API_KEY") or "EMPTY"
        self._session = aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {key}"},
            timeout=aiohttp.ClientTimeout(total=self.cfg.timeout_s),
            connector=aiohttp.TCPConnector(limit=0),
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._session:
            await self._session.close()

    async def list_models(self) -> list[str]:
        """Model ids served at ``/v1/models``."""
        assert self._session
        async with self._session.get(f"{self.url}/models") as r:
            r.raise_for_status()
            return [m["id"] for m in (await r.json()).get("data", [])]

    def payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                seed: int) -> dict[str, Any]:
        """Request body for ``/v1/chat/completions``."""
        body: dict[str, Any] = {
            "model": self.cfg.model, "messages": messages, "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature, "top_p": self.cfg.top_p, "seed": seed,
        }
        if self.cfg.reasoning_effort:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def parse(self, data: dict[str, Any]) -> dict[str, Any]:
        """The fields kept of one HTTP 200 response body (:func:`parse_response`); a subclass may keep more."""
        return parse_response(data)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                       seed: int) -> dict[str, Any]:
        """Run one chat completion. Never raises for HTTP/transport errors: the result
        carries ``error`` instead (after retries)."""
        assert self._session, "use 'async with ChatClient(...)'"
        body = self.payload(messages, tools, seed)
        t0 = time.monotonic()
        last_err = ""
        for attempt in range(self.cfg.max_retries + 1):
            try:
                async with self._session.post(f"{self.url}/chat/completions", json=body) as r:
                    if r.status == 200:
                        data = await r.json()
                        out = self.parse(data)
                        out.update(latency_s=time.monotonic() - t0, attempts=attempt + 1, error=None)
                        return out
                    text = (await r.text())[:500]
                    last_err = f"HTTP {r.status}: {text}"
                    if r.status not in RETRY_STATUS:
                        break
            except (TimeoutError, aiohttp.ClientError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < self.cfg.max_retries:
                delay = min(60.0, self.cfg.backoff_base_s * 2**attempt) * (0.5 + random.random())
                await asyncio.sleep(delay)
        return {"content": None, "reasoning": None, "tool_calls": [], "finish_reason": None,
                "usage": None, "latency_s": time.monotonic() - t0,
                "attempts": attempt + 1, "error": last_err}


# Version of the reasoning clean-up below. Sample files record it, so guard.build can tell rows cleaned by the
# first version (which only knew a leading ``analysis``) from rows cleaned by this one.
REASONING_NORMALIZATION = "harmony-headers-v2"

_HEADER_PREFIX_RE = re.compile(r"^(?:analysis|commentary)+")
_HEADER_BETWEEN_RE = re.compile(r"assistant(?:analysis|commentary)")
_HEADER_SUFFIX = "assistant"


def strip_harmony_headers(reasoning: str | None, has_tool_calls: bool) -> str | None:
    """Remove the harmony header words Halo's ``openai_gptoss`` parser leaves in reasoning text.

    The parser splits decoded text with special tokens removed, so a turn's first header
    ``<|channel|>analysis<|message|>`` (or ``commentary``, when the model opens with a preamble) survives as a
    leading channel word, a later message's header as ``assistantanalysis`` / ``assistantcommentary``, and the
    role word of a tool call's header ``<|start|>assistant<|channel|>commentary to=...`` as a trailing
    ``assistant``. All seen on the real server (tests/test_reasoning_headers.py). Only those positions change,
    and only in text that starts with a header, which the server's text always does.
    """
    if reasoning is None:
        return None
    m = _HEADER_PREFIX_RE.match(reasoning)
    if not m:
        return reasoning
    text = _HEADER_BETWEEN_RE.sub("\n", reasoning[m.end():])
    if has_tool_calls and text.endswith(_HEADER_SUFFIX):
        text = text[: -len(_HEADER_SUFFIX)]
    return text


def repair_v1_reasoning(reasoning: str | None, has_tool_calls: bool) -> str | None:
    """Finish cleaning reasoning that went through the first clean-up (no ``reasoning_normalization`` stamp).

    v1 removed a leading ``analysis`` (plus, after it, ``assistantanalysis`` boundaries and the trailing
    ``assistant`` of a tool call). It missed turns that open with ``commentary`` and ``assistantcommentary``
    boundaries. Applying v2 again to v1 output is not safe (it could strip a real leading word), so this
    touches only what v1 provably left: a leading ``commentary`` header (then everything v2 does), or a
    ``assistantcommentary`` / ``assistantanalysis`` boundary, which never occurs in natural text.
    """
    if reasoning is None:
        return None
    if reasoning.startswith("commentary"):
        return strip_harmony_headers(reasoning, has_tool_calls)
    return _HEADER_BETWEEN_RE.sub("\n", reasoning)


def parse_response(data: dict[str, Any]) -> dict[str, Any]:
    """Extract content, reasoning, tool calls and finish reason from a completion.

    ``reasoning`` has the parser's leftover harmony header words removed (``strip_harmony_headers``);
    ``reasoning_raw`` keeps the server's text unchanged.
    """
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw = msg.get("reasoning")
    if raw is None:
        raw = msg.get("reasoning_content")
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        calls.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": fn.get("arguments") or ""})
    return {"content": msg.get("content"), "reasoning": strip_harmony_headers(raw, bool(calls)),
            "reasoning_raw": raw, "reasoning_normalization": REASONING_NORMALIZATION, "tool_calls": calls,
            "finish_reason": choice.get("finish_reason"), "usage": data.get("usage")}
