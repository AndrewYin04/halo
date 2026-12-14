"""Stand-in for ``python -m guard.halo_mask_check --format grpo`` in tests/test_hf_jobs.py, whose CPU machines lack
the training image's transformers. Takes the same command line, applies the real config check and the real row
metadata check, and, like the real check, computes advantages with the Halo checkout's own table: it exits 2 when
the config's advantage method is not in that checkout. HF_MASK_MODE makes one refusal signal fire alone: ``rows``
(report not ok, exit 0), ``config`` (a config problem in an ok report, exit 0), ``rc`` (an ok report, exit 3).
Machinery only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from guard import halo_mask_check as M
from guard.datafiles import read_jsonl

ADVANTAGES = "halo/trainers/grpo/objective/advantages.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--config", required=True)
    ap.add_argument("--halo-root", required=True)
    ap.add_argument("--mode", choices=["collator", "spans"], required=True)
    ap.add_argument("--format", choices=["grpo"], required=True)
    ap.add_argument("--rowmeta", default=None)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    method = cfg.get("advantage_method")
    if f'"{method}"' not in Path(a.halo_root, ADVANTAGES).read_text(encoding="utf-8"):
        sys.stderr.write(f"setup error: advantage_method '{method}' is not an advantage method of the Halo checkout "
                         f"at {a.halo_root}\n")
        return 2
    rows = list(read_jsonl(a.data))
    _, rowmeta = M.load_rowmeta(a.data, a.rowmeta, len(rows))
    mode = os.environ.get("HF_MASK_MODE", "")
    probs = M.grpo_config_problems(cfg, rows) + (["stand-in config problem"] if mode == "config" else [])
    ok_rows = 0 if mode == "rows" else sum(1 for r in rows if len(r["completions"]) == len(r["rewards"]))
    completions = sum(len(r["completions"]) for r in rows)
    report = {"ok": ok_rows == len(rows) and (mode == "config" or not probs), "mode": a.mode, "format": "grpo",
              "fake": True, "config_problems": probs, "rowmeta": rowmeta, "eos_tokens": ["<|call|>", "<|return|>"],
              "counts": {"rows": len(rows), "ok": ok_rows, "completions": completions,
                         "completions_ok": 0 if mode == "rows" else completions}, "failures": []}
    Path(a.json).write_text(json.dumps(report), encoding="utf-8")
    if mode == "rc":
        return 3
    return 0 if (report["ok"] and not probs) or mode in ("rows", "config") else 1


if __name__ == "__main__":
    raise SystemExit(main())
