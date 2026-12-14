"""modal_jobs/guard_modal_lib.HALO_PATCHES: the unscaled ``mean_center`` advantage method added to the uploaded Halo
checkout for offline GRPO. The patch applies to the pinned Halo commit, is idempotent, refuses a checkout it does
not fit without writing anything, never touches the checkout it was copied from, and the patched Halo code computes
the same advantages that guard.build's statistics report."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from guard.reward import group_advantages

ROOT = Path(__file__).resolve().parents[1]
HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
pytestmark = pytest.mark.skipif(not (HALO / "halo" / "configs" / "parser.py").is_file(), reason="no Halo checkout")
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

ADV = "halo/trainers/grpo/objective/advantages.py"


@pytest.fixture()
def halo_copy(tmp_path) -> Path:
    for p in lib.HALO_PATCHES:
        (tmp_path / p.path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HALO / p.path, tmp_path / p.path)
    return tmp_path


def _advantage_namespace(root: Path) -> dict:
    """The advantage functions of a (patched) advantages.py, exec'd from its source with numpy only."""
    tree = ast.parse((root / ADV).read_text(encoding="utf-8"))
    ns: dict = {"np": np, "Callable": Callable}
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in {
        "_z_norm", "_minmax", "_quantile_uniform", "_robust", "_quantile_norm", "_mean_center",
        "compute_group_advantages"}) or (isinstance(n, (ast.Assign, ast.AnnAssign)) and any(
            getattr(t, "id", None) in ("STD_EPS", "GROUP_ADVANTAGE_METHODS")
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])))]
    exec(compile(ast.Module(keep, []), str(root / ADV), "exec"), ns)
    return ns


def test_patches_apply_to_the_pinned_checkout_and_are_idempotent(halo_copy):
    before = {p.path: (HALO / p.path).read_bytes() for p in lib.HALO_PATCHES}
    assert lib.check_halo_patches(halo_copy) == []
    first = lib.apply_halo_patches(halo_copy)
    assert [r["was"] for r in first] == ["pending"] * len(lib.HALO_PATCHES)
    second = lib.apply_halo_patches(halo_copy)
    assert [r["was"] for r in second] == ["applied"] * len(lib.HALO_PATCHES)
    assert [r["sha256"] for r in first] == [r["sha256"] for r in second]
    assert {p.path: (HALO / p.path).read_bytes() for p in lib.HALO_PATCHES} == before
    cfg = (halo_copy / "halo/configs/grpo_offline.py").read_text().splitlines()
    assert '"mean_center"' in cfg[52 - 1]        # the declaration stays on the line the config cites


def test_patch_refuses_another_checkout_without_writing(halo_copy):
    f = halo_copy / ADV
    f.write_text(f.read_text().replace('    "z_norm": _z_norm,\n', '    "z_norm": _z_norm,  # changed\n'))
    other = halo_copy / "halo/configs/grpo_offline.py"
    snapshot = other.read_bytes()
    assert lib.check_halo_patches(halo_copy)
    with pytest.raises(RuntimeError, match="do not apply"):
        lib.apply_halo_patches(halo_copy)
    assert other.read_bytes() == snapshot


@pytest.mark.parametrize("rewards", [[0.99707, 0.996338, 0.995605, 0.994873], [0.99707, 0.99707, -1.0, -1.0],
                                     [1.0, 1.0, 1.0], [0.4, -1.0, 0.9, 0.2, -1.0, 0.97]])
def test_patched_halo_computes_guards_advantages(halo_copy, rewards):
    lib.apply_halo_patches(halo_copy)
    ns = _advantage_namespace(halo_copy)
    assert "mean_center" in ns["GROUP_ADVANTAGE_METHODS"]
    got = ns["compute_group_advantages"](rewards, "mean_center", 0.0)
    assert got == pytest.approx(group_advantages(rewards, "mean_center"))
    assert ns["compute_group_advantages"](rewards, "z_norm", 0.0) == pytest.approx(group_advantages(rewards, "z_norm"))


def test_patched_module_imports_with_halos_dependencies(halo_copy, tmp_path):
    """Import the patched advantages module itself (torch, scipy, accelerate), when they are installed."""
    for mod in ("torch", "scipy", "accelerate"):
        pytest.importorskip(mod)
    lib.apply_halo_patches(halo_copy)
    for sub in ("halo",):
        for f in (HALO / sub).rglob("*.py"):
            dst = halo_copy / f.relative_to(HALO)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
    code = ("import sys, types; sys.path.insert(0, sys.argv[1]); m = types.ModuleType('halo'); "
            "m.__path__ = [sys.argv[1] + '/halo']; sys.modules['halo'] = m; "
            "from halo.trainers.grpo.objective.advantages import compute_group_advantages as c; "
            "print(c([0.99707, 0.99707, -1.0, -1.0], 'mean_center', 0.0))")
    p = subprocess.run([sys.executable, "-c", code, str(halo_copy)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert [float(x) for x in p.stdout.strip("[]\n").split(",")] == pytest.approx([0.998535, 0.998535, -0.998535,
                                                                                  -0.998535])
