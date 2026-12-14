"""Token counting with the gpt-oss tokenizer (usage fields from the server are not trusted)."""

from __future__ import annotations

import re
from collections.abc import Callable

from huggingface_hub import hf_hub_download

TOKENIZER_REPO = "openai/gpt-oss-20b"
TOKENIZER_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"


class TokenCounter:
    """Counts tokens of plain text with the gpt-oss ``tokenizer.json``.

    ``path`` may point to a local tokenizer.json; otherwise it is fetched (or read
    from the local Hugging Face cache) at the pinned revision.
    """

    def __init__(self, path: str | None = None, allow_approx: bool = False) -> None:
        self.method = "gpt-oss-tokenizer"
        self._count: Callable[[str], int]
        try:
            from tokenizers import Tokenizer  # noqa: PLC0415  (optional: --allow-approx-tokens works without it)

            if path is None:
                path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION)
            tok = Tokenizer.from_file(path)
            self._count = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
        except Exception as exc:  # noqa: BLE001 - surfaced explicitly below
            if not allow_approx:
                raise RuntimeError(f"could not load the gpt-oss tokenizer ({exc}); "
                                   "pass --tokenizer PATH or --allow-approx-tokens") from exc
            self.method = "approx-regex"
            self._count = lambda s: len(re.findall(r"\w+|[^\w\s]", s))

    def count(self, text: str | None) -> int:
        """Number of tokens in ``text`` (0 for empty/None)."""
        return self._count(text) if text else 0
