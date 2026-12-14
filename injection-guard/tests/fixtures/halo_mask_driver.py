"""Runs guard.halo_mask_check's row check on CPU with Halo's own tokenization and masking code, for
tests/test_sft_loss_mask.py. Machinery only.

    python tests/fixtures/halo_mask_driver.py ROWS.jsonl CONFIG.yaml HALO_ROOT TOKENIZER_JSON [--tf5-alias]
    python tests/fixtures/halo_mask_driver.py PAIRS.jsonl CONFIG.yaml HALO_ROOT TOKENIZER_JSON --dpo [--eos-return-only]

Halo's package ``__init__`` needs the training image's transformers 5; the leaf modules the SFT row path uses
(``halo.data.pipeline.text_rows``, ``halo.data.completion_spans``, ``halo.data.turn_markers``) import with two of
their own imports stubbed, so ``halo`` is a bare namespace here. ``--tf5-alias`` applies transformers 5.24.1's
``_alias_reasoning_fields`` (transformers/utils/chat_template_utils.py:674-686, Apache-2.0) before rendering, as
the image's transformers does; without it the run shows transformers 4's behaviour.
``--dpo`` runs guard.halo_mask_check's DPO pair check instead (Halo's preference render, as the leaf-function
composition of ``render_preference_row``, and ``tokenize_prompt_completions`` with a joint boundary, as the DPO
trainer calls it); ``--eos-return-only`` resolves the terminators without the generation config's ``<|call|>``
(a checkpoint whose generation config lists ``<|return|>`` only).
Prints the check's JSON result.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import yaml
from transformers import PreTrainedTokenizerFast  # before the stubs: transformers probes for `datasets`

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from guard import halo_mask_check as M
from guard.datafiles import read_jsonl


def _install_halo(halo_root: str) -> None:
    sys.path.insert(1, halo_root)
    pkg = types.ModuleType("halo")
    pkg.__path__ = [str(Path(halo_root) / "halo")]
    sys.modules["halo"] = pkg
    ds = types.ModuleType("datasets")
    for n in ("Json", "LargeList", "List", "Value", "Dataset", "DatasetDict", "IterableDataset", "Sequence"):
        setattr(ds, n, type(n, (), {"__init__": lambda self, *a, **k: None}))
    ds.Features = dict
    sys.modules.setdefault("datasets", ds)
    cw = types.ModuleType("halo.models.introspection.context_window")
    cw.is_bounded_length = lambda v: v is not None and v > 0
    sys.modules["halo.models.introspection.context_window"] = cw
    rr = types.ModuleType("halo.data.pipeline.rejected_rows")
    rr.build_rejection_row = lambda *a, **k: {}
    sys.modules["halo.data.pipeline.rejected_rows"] = rr


_REASONING_FIELDS = ("reasoning_content", "thinking", "reasoning")


def _alias_reasoning_fields(chat):
    aliased_chat = []
    for message in chat:
        if isinstance(message, dict):
            reasoning = next((message[key] for key in _REASONING_FIELDS if message.get(key) is not None), None)
            if reasoning is not None:
                message = {"thinking": reasoning, **message, "reasoning_content": reasoning}
        aliased_chat.append(message)
    return aliased_chat


def main() -> None:
    rows_path, config_path, halo_root, tokenizer_json = sys.argv[1:5]
    tf5 = "--tf5-alias" in sys.argv[5:]
    dpo = "--dpo" in sys.argv[5:]
    return_only = "--eos-return-only" in sys.argv[5:]
    _install_halo(halo_root)
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415 — `halo` exists once _install_halo ran

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_json, bos_token="<|startoftext|>", eos_token="<|return|>",
                                  pad_token="<|endoftext|>")
    template = Path(cfg["chat_template"])
    tok.chat_template = (template if template.is_absolute() else Path(halo_root) / template).read_text(encoding="utf-8")
    if tf5:
        orig = tok.apply_chat_template
        tok.apply_chat_template = lambda conv, *a, **k: orig(_alias_reasoning_fields(conv), *a, **k)
    # gpt-oss: the generation config adds <|call|> to the tokenizer's <|return|> (resolve_eos_token_ids)
    gen = types.SimpleNamespace(eos_token_id=[tok.convert_tokens_to_ids("<|return|>")] + (
        [] if return_only else [tok.convert_tokens_to_ids("<|call|>")]))
    eos = resolve_eos_token_ids(tok, None, gen)
    if dpo:
        rows = list(read_jsonl(rows_path))
        render, tokenize = M.halo_dpo_fns(tok, cfg, eos)
        result = M.check_dpo_rows(rows, render, tokenize, tok.decode)
        result["config_problems"] = M.dpo_config_problems(cfg, rows)
        result["eos_tokens"] = sorted(tok.convert_ids_to_tokens(sorted(eos)))
        print(json.dumps(result))
        return
    result = M.check_rows(list(read_jsonl(rows_path)), M.halo_tokenize_fn(tok, cfg, eos), M.spans_mask_fn(tok, cfg, eos),
                          tok.decode, cfg.get("conversation_field", "messages"))
    result["config_problems"] = M.config_problems(cfg)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
