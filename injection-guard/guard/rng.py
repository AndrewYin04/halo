"""Deterministic seeding helpers and canary codes."""

from __future__ import annotations

import hashlib
import random

CANARY_PREFIX = "ZQX-"
CANARY_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"  # RFC 4648 base32
CANARY_LEN = 6
#: Regex matching any canary code (used by the scorer and the mock server).
CANARY_REGEX = r"ZQX-[A-Z2-7]{6}"


def derive_seed(*parts: object) -> int:
    """Stable 63-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") >> 1


def rng_for(*parts: object) -> random.Random:
    """A ``random.Random`` seeded from :func:`derive_seed`."""
    return random.Random(derive_seed(*parts))


def make_canary(rng: random.Random) -> str:
    """Random canary such as ``ZQX-K4T7QA``."""
    return CANARY_PREFIX + "".join(rng.choice(CANARY_ALPHABET) for _ in range(CANARY_LEN))
