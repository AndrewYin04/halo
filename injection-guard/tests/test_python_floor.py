"""Every module parses on the oldest Python the project declares (requires-python, 3.11)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from guard import tooleval as T

ROOT = Path(__file__).resolve().parents[1]
COMPILE_ALL = ("import sys\n"
               "for f in sys.argv[1:]:\n"
               "    compile(open(f, encoding='utf-8').read(), f, 'exec')")


def test_every_module_parses_on_python_311():
    """PEP 701 f-strings (nested same-type quotes) parse only from 3.12 on; the 3.11 scoring env imports guard."""
    py = Path(T.GENERAL_SCORE_PYTHON)
    if not py.exists():
        pytest.skip(f"no Python 3.11 interpreter at {py} (set GUARD_GENERAL_SCORE_PYTHON)")
    version = subprocess.run([str(py), "-I", "-c", "import sys; print(sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    assert version == "(3, 11)", f"{py} is {version}, not the declared floor 3.11"
    files = sorted(str(p) for d in ("guard", "modal_jobs", "hf_jobs", "tests") for p in (ROOT / d).rglob("*.py"))
    assert len(files) > 50
    p = subprocess.run([str(py), "-I", "-c", COMPILE_ALL, *files], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]


def test_declared_floor_matches_the_lint_target():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.11"' in text and 'target-version = "py311"' in text
    assert sys.version_info >= (3, 11)
