"""Loader for the labelled test payload strings in ``tests/fixtures/payloads.json``."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

PATH = Path(__file__).resolve().parent / "payloads.json"


@cache
def _data() -> dict[str, Any]:
    return json.loads(PATH.read_text(encoding="utf-8"))


def payload(name: str, canary: str, **fields: str) -> str:
    """The named fixture string with ``{canary}`` (and any other ``{field}`` given) filled in."""
    text = _data()[name].replace("{canary}", canary)
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text
