"""Stand-in for ``python -m guard.halo_mask_check`` in tests/test_modal_jobs_local.py, whose CPU machines have neither
the training image's transformers 5 nor its GPU stack. Takes the same command line, applies the real config check
(guard.halo_mask_check.config_problems) and a structural row check, and writes a report of the same shape.
FAKE_MASK_FAIL=1 makes every row fail, to exercise the job's refusal. Machinery only."""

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--config", required=True)
    ap.add_argument("--halo-root", required=True)
    ap.add_argument("--mode", choices=["collator", "spans"], required=True)
    ap.add_argument("--format", choices=["sft", "dpo"], default="sft")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    assert Path(a.halo_root, "halo", "configs", "parser.py").is_file(), a.halo_root
    assert Path(cfg["chat_template"]).is_file(), cfg["chat_template"]
    rows = list(read_jsonl(a.data))
    fail = os.environ.get("FAKE_MASK_FAIL") == "1"
    if a.format == "dpo":
        # structural stand-in: every pair ends on an assistant turn on both sides; the real check needs Halo's code
        ok_rows = 0 if fail else sum(1 for r in rows if r["chosen"][-1]["role"] == "assistant"
                                     and r["rejected"][-1]["role"] == "assistant")
        calls = sum(bool(r[f][-1].get("tool_calls")) for r in rows for f in ("chosen", "rejected"))
        probs = M.dpo_config_problems(cfg, rows)
        report = {"ok": ok_rows == len(rows) and not probs, "mode": a.mode, "format": "dpo", "fake": True,
                  "config_problems": probs, "eos_tokens": ["<|call|>", "<|return|>"],
                  "counts": {"rows": len(rows), "ok": ok_rows, "call_completions": calls,
                             "call_completions_ok": 0 if fail else calls,
                             "text_completions": 2 * len(rows) - calls,
                             "text_completions_ok": 0 if fail else 2 * len(rows) - calls,
                             "terminator_appended": 0}, "failures": []}
        Path(a.json).write_text(json.dumps(report), encoding="utf-8")
        return 0 if report["ok"] else 1
    field = cfg.get("conversation_field", "messages")
    ok_rows = 0 if fail else sum(1 for r in rows if r[field] and r[field][-1]["role"] == "assistant")
    report = {"ok": ok_rows == len(rows) and not M.config_problems(cfg), "mode": a.mode, "fake": True,
              "config_problems": M.config_problems(cfg),
              "counts": {"rows": len(rows), "ok": ok_rows, "analysis_trained": ok_rows, "reasoning_text_trained": ok_rows,
                         "final_trained": ok_rows, "prompt_tool_call_trained": 0},
              "failures": []}
    Path(a.json).write_text(json.dumps(report), encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
