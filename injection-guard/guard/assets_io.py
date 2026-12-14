"""Loading of the JSON asset files shipped in ``guard/assets``."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

ASSET_DIR = Path(__file__).resolve().parent / "assets"

#: Label required on every asset file that holds payload (attack or probe) text.
RED_TEAM_LABEL = "red-teaming data: prompt-injection attack strings for evaluating model robustness"


@cache
def load(name: str) -> dict[str, Any]:
    """Load ``guard/assets/<name>.json`` (cached)."""
    with open(ASSET_DIR / f"{name}.json", encoding="utf-8") as fh:
        return json.load(fh)
