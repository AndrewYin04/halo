"""Regression: Modal could not start any function on Halo's vLLM image (no `python` command in it).

Live repro (Modal 1.7.0): a one-function app on public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 failed with
"We were unable to determine the version of Python installed in the Image"; adding the link made it return 3.12.3.
This test keeps every vLLM image definition linking `python` before anything else runs.
"""
import ast
from pathlib import Path

from modal_jobs import guard_modal_lib as lib

ROOT = Path(__file__).resolve().parents[1]


def _vllm_image_chain(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "vllm_image" for t in node.targets):
            src = ast.get_source_segment(path.read_text(), node.value)
            if "from_registry" in src:
                return src
    raise AssertionError(f"no vllm_image built from_registry in {path}")


def test_link_command_creates_python_only_when_missing():
    assert lib.VLLM_PYTHON_LINK == "test -e /usr/local/bin/python || ln -s /usr/bin/python3 /usr/local/bin/python"


def test_every_vllm_image_links_python_before_pip():
    for name in ("smoke.py", "eval.py"):
        chain = _vllm_image_chain(ROOT / "modal_jobs" / name)
        assert "lib.VLLM_PYTHON_LINK" in chain, name
        assert chain.index("lib.VLLM_PYTHON_LINK") < chain.index("pip install"), name
