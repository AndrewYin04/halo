"""Parses a Halo offline GRPO config with Halo's own parser, for tests/test_configs_grpo_wc.py. Machinery only.

    python tests/fixtures/halo_config_driver.py HALO_ROOT CONFIG.yaml [--key=value ...]

Builds the parser the offline GRPO script builds (``HaloArgumentParser`` over its four dataclasses, as
``parse_script_args`` does) and parses the YAML with its command-line overrides. No model, dataset or process group
is touched. Prints ``{"ok": true, "values": {...}}`` with every key of the file as Halo parsed it, or
``{"ok": false, "error": "..."}`` and exits 1 when Halo refuses the config. Needs an interpreter with Halo's
libraries; ``--use_cpu=true --bf16=false`` lets TrainingArguments build on a machine without a GPU.
"""

from __future__ import annotations

import json
import sys

import yaml


def main() -> int:
    halo_root, config = sys.argv[1:3]
    overrides = sys.argv[3:]
    sys.path.insert(0, halo_root)
    from halo.configs.grpo_offline import (  # noqa: PLC0415 — after the path
        OfflineGRPOConfig,
        OfflineGRPOScriptArguments,
    )
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415

    parser = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments))
    try:
        parsed = parser.parse_dict(parser.load_values([config, *overrides]))
    except (ValueError, TypeError, SystemExit) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    with open(config, encoding="utf-8") as fh:
        keys = list(yaml.safe_load(fh))
    keys += [o[2:].split("=", 1)[0] for o in overrides]
    values = {}
    for key in keys:
        owner = next(obj for obj in parsed if hasattr(obj, key))
        value = getattr(owner, key)
        values[key] = value if isinstance(value, (bool, int, float, str, list, dict, type(None))) else str(value)
    print(json.dumps({"ok": True, "values": values}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
