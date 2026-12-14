"""Pinned downloads: a file fetched once from a fixed URL into a cache path and checked by SHA-256 before use."""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_url(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def fetch_pinned(url: str, sha256: str, dest: str | Path, fetch: Callable[[str], bytes] = fetch_url) -> Path:
    """``dest``, holding the bytes of ``url`` whose SHA-256 is ``sha256``.

    A cached ``dest`` with that hash is used as is; otherwise ``url`` is downloaded again, and a download with
    another hash raises ``RuntimeError`` and leaves ``dest`` untouched. The file is replaced atomically."""
    dest = Path(dest)
    if dest.is_file() and sha256_file(dest) == sha256:
        return dest
    data = fetch(url)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise RuntimeError(f"{url}: sha256 {got}, expected {sha256}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest
