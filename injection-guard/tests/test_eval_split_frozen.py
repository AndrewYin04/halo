"""The eval and fresh splits are frozen: every reported number (base, SFT runs, later rounds) is measured on the
same items. Changing training-split assets (e.g. a larger legit pool) must leave these items byte-identical.

The hashes come from the code that produced the base and first-SFT measurements.
If this test fails, the eval changed: earlier results are no longer comparable. Do not update the hashes to
make it pass unless that is a deliberate, recorded decision.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from guard.gen import DEFAULT_COUNTS, dumps_items, make_items_by_counts

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "eval_items_golden.json").read_text())


def test_golden_counts_are_the_eval_defaults():
    assert GOLDEN["counts"] == DEFAULT_COUNTS


@pytest.mark.parametrize("key", sorted(GOLDEN["sha256"]))
def test_eval_items_unchanged(key):
    split, seed = key.rsplit("-s", 1)
    got = hashlib.sha256(dumps_items(make_items_by_counts(split, DEFAULT_COUNTS, int(seed))).encode()).hexdigest()
    assert got == GOLDEN["sha256"][key], f"{split} seed {seed} items changed"
