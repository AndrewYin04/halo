"""Write ``upstream_config_fields.json``: the config fields of the TRL and transformers classes Halo's
SFT, DPO and offline GRPO scripts parse, read with ``ast`` from the wheels Halo pins.

    python -m pip download --no-deps --only-binary=:all: trl==1.14.2 transformers==5.24.1 -d WHEELS
    PYTHONPATH=. python tests/fixtures/make_upstream_config_fields.py WHEELS/trl-*.whl WHEELS/transformers-*.whl

The wheels are only unzipped and parsed, never imported. Their sha256 must equal the hashes in Halo's
``uv.lock`` (competition branch, commit 4a6c0a60), recorded below; ``tests/test_configs.py`` checks the
recorded hashes against the Halo checkout's ``uv.lock`` again whenever the checkout is present.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from tests.config_fields import SourceTree, dump_fields

OUT = Path(__file__).with_name("upstream_config_fields.json")

WHEELS = {
    "trl-1.14.2-py3-none-any.whl": "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e",
    "transformers-5.24.1-py3-none-any.whl": "505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f",
}

# Where each package's lazy __init__ re-exports the classes from.
REEXPORTS = {
    "trl.SFTConfig": "trl.trainer.sft_config",
    "trl.DPOConfig": "trl.trainer.dpo_config",
    "trl.ModelConfig": "trl.trainer.model_config",
    "transformers.TrainingArguments": "transformers.training_args",
    "transformers.GptOssConfig": "transformers.models.gpt_oss.configuration_gpt_oss",
    "transformers.PreTrainedConfig": "transformers.configuration_utils",
    "transformers.PretrainedConfig": "transformers.configuration_utils",
}

CLASSES = [
    ("trl", "SFTConfig"),
    ("trl", "DPOConfig"),
    ("trl", "ModelConfig"),
    ("transformers", "TrainingArguments"),
    ("transformers", "GptOssConfig"),
]


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv]
    by_name = {p.name: p for p in paths}
    if set(by_name) != set(WHEELS):
        print(f"expected exactly {sorted(WHEELS)}, got {sorted(by_name)}", file=sys.stderr)
        return 2
    for name, want in WHEELS.items():
        got = hashlib.sha256(by_name[name].read_bytes()).hexdigest()
        if got != want:
            print(f"{name}: sha256 {got} != pinned {want}", file=sys.stderr)
            return 2
    with tempfile.TemporaryDirectory() as tmp:
        for p in paths:
            with zipfile.ZipFile(p) as z:
                z.extractall(tmp, [n for n in z.namelist() if n.endswith(".py")])
        tree = SourceTree({"trl": Path(tmp), "transformers": Path(tmp)}, reexports=REEXPORTS)
        classes = {}
        for pkg, cls in CLASSES:
            fields = tree.class_fields(REEXPORTS[f"{pkg}.{cls}"], cls)
            classes[f"{pkg}.{cls}"] = dump_fields(fields)
    out = {
        "_label": "upstream config field names read from pinned wheels; machinery data, no payload text",
        "wheels": WHEELS,
        "classes": classes,
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({', '.join(f'{k}: {len(v)}' for k, v in classes.items())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
