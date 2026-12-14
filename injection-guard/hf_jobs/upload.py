"""Upload a folder from this machine to a PRIVATE Hugging Face repository, then check what the Hub holds.

    python hf_jobs/upload.py push --repo ORG/NAME --type model --folder ship/merged --card hub_cards/merged-v2.txt \
        --record records/merged-v2.json
    python hf_jobs/upload.py push --repo ORG/NAME --type dataset --folder ship/wc-stage --card hub_cards/wc-stage.txt \
        --data-file 'grpo/*/grpo.jsonl' --data-file 'grpo/*/grpo.rowmeta.jsonl' --forbid-text /private/prefix
    python hf_jobs/upload.py verify --repo ORG/NAME --type model --folder ship/merged --card hub_cards/merged-v2.txt
    python hf_jobs/upload.py strip --drop detail --out verdicts.jsonl run1.jsonl
    python hf_jobs/upload.py rewrite --prefix /abs/work/ --out stats.json grpo.stats.json

``push`` sends every regular file under ``--folder`` and nothing else; ``--card`` becomes ``README.md``. Nothing is
ever made public and no existing repository is written to unless ``--into-existing`` is given. In order:

1. The folder is read: a symbolic link, a file of trainer state, a log or a name with a glob character is refused.
   Text files are checked against the content rules of ``guard/content_rules.json``; a file named by
   ``--data-file`` must also carry its red-teaming label (``guard.datafiles.check_data_file``). A text given with
   ``--forbid-text``, and the token itself, must not occur in any file that is not a weights file.
2. The repository is created private. It is refused when it already exists (without ``--into-existing``), when
   the Hub does not report it private, or when a request without a token gets anything but 401 for it.
3. The files are uploaded, then the card.
4. The Hub's file list is read back: every file must be there with the same size, and with the same SHA-256
   (files the Hub keeps in large-file storage) or the same git blob id (all others). The repository must still
   be private and still answer 401 without a token. The record (commit, sizes, hashes) is printed and written
   to ``--record``.

``verify`` runs step 4 alone. ``strip`` copies a JSONL file without the named top-level fields and ``rewrite``
copies a text file with a path prefix replaced; both print what they changed, with the hashes of both files, so
a filtered copy is never passed off as the original.

The token comes from ``HF_TOKEN`` or ``hf auth login``. It is never printed, logged or written.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _d in (_HERE.parent,):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from guard.datafiles import check_data_file, text_problems  # noqa: E402

ENDPOINT = "https://huggingface.co"
REPO_TYPES = ("model", "dataset")
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_GLOB_CHARS = set("*?[]")

#: Files that never leave this machine: optimizer and trainer state, logs, environment files.
DENIED = ("optimizer.pt", "scheduler.pt", "scaler.pt", "trainer_state.json", "training_args.bin", "rng_state*.pth",
          "*.log", ".env", ".env.*", "*.lock", "*.superseded", "*.tmp")
#: Weights: hashed, never read as text.
BINARY_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".parquet", ".arrow")
#: Files the content rules are applied to. A tokenizer's vocabulary is not prose and is left out.
RULE_SUFFIXES = (".jsonl", ".json", ".md", ".txt", ".yaml", ".yml", ".csv")
RULE_EXEMPT = ("tokenizer.json",)
_TOKEN_SHAPE = re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")

Opener = Callable[[urllib.request.Request], Any]


class Refused(Exception):
    """The upload was refused before anything was sent, or the Hub's copy failed a check."""


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


# --- reading the folder ----------------------------------------------------------------------------------------
def plan_files(folder: str | Path, *, card: bool) -> list[str]:
    """Relative POSIX paths of the files to send, sorted. With a card, the folder's own README.md is not sent."""
    root = Path(folder)
    if not root.is_dir():
        raise Refused(f"{folder}: not a directory")
    if root.is_symlink():
        raise Refused(f"{folder}: is a symbolic link")
    rels: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise Refused(f"{rel}: is a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file():
            raise Refused(f"{rel}: not a regular file")
        if _GLOB_CHARS & set(rel):
            raise Refused(f"{rel}: the name holds a glob character")
        if any(part == ".git" for part in path.relative_to(root).parts):
            raise Refused(f"{rel}: inside a .git directory")
        if any(fnmatch.fnmatch(path.name, pat) for pat in DENIED):
            raise Refused(f"{rel}: trainer state, logs and environment files are not uploaded")
        if card and rel == "README.md":
            continue
        rels.append(rel)
    if not rels:
        raise Refused(f"{folder}: holds no file to upload")
    return rels


def file_hashes(path: str | Path) -> dict[str, Any]:
    """Size, SHA-256 and git blob id of a file, read once."""
    size = os.path.getsize(path)
    sha, blob = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            sha.update(chunk)
            blob.update(chunk)
    return {"bytes": size, "sha256": sha.hexdigest(), "git_blob": blob.hexdigest()}


def bytes_hashes(data: bytes) -> dict[str, Any]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()}


def content_problems(folder: str | Path, rels: Iterable[str], *, data_files: Iterable[str] = (),
                     forbid_text: Iterable[str] = (), secrets: Iterable[str] = (),
                     card_text: str | None = None) -> list[str]:
    """Why the files may not be uploaded: content-rule hits, a data file without its label, a forbidden text, a
    token. ``data_files`` are glob patterns over the relative paths; a pattern that matches nothing is a problem."""
    root = Path(folder)
    rels = list(rels)
    forbidden = [t for t in forbid_text if t]
    secret_values = [s for s in secrets if s]
    problems: list[str] = []
    data: set[str] = set()
    for pat in data_files:
        hit = [r for r in rels if fnmatch.fnmatch(r, pat)]
        if not hit:
            problems.append(f"--data-file {pat}: matches no file")
        data.update(hit)

    def scan(name: str, text: str, rules: bool) -> None:
        problems.extend(f"{name}: holds the forbidden text {t!r}" for t in forbidden if t in text)
        if any(s in text for s in secret_values) or _TOKEN_SHAPE.search(text):
            problems.append(f"{name}: holds a token")
        if rules:
            problems.extend(f"{name}: {p}" for p in sorted(set(text_problems(text))))

    for rel in rels:
        path = root / rel
        if rel in data:
            problems.extend(f"{rel}: {p}" for p in check_data_file(path)[:20])
        if path.name.endswith(BINARY_SUFFIXES):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"{rel}: not UTF-8 text and not a known weights format")
            continue
        scan(rel, text, rules=path.name.endswith(RULE_SUFFIXES) and path.name not in RULE_EXEMPT and rel not in data)
    if card_text is not None:
        scan("the card", card_text, rules=True)
    return problems


# --- the Hub -----------------------------------------------------------------------------------------------------
def _api_path(repo: str, repo_type: str) -> str:
    return f"/api/{repo_type}s/{repo}"


def _file_path(repo: str, repo_type: str, rel: str) -> str:
    return f"/{'datasets/' if repo_type == 'dataset' else ''}{repo}/resolve/main/{rel}"


def anonymous_status(url: str, opener: Opener | None = None) -> int:
    """HTTP status of a request for ``url`` that carries no token."""
    request = urllib.request.Request(url, headers={"User-Agent": "guard-upload-check"}, method="GET")
    try:
        with (opener or urllib.request.urlopen)(request) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def check_private(api: Any, repo: str, repo_type: str, *, opener: Opener | None = None,
                  file_rel: str | None = None, endpoint: str = ENDPOINT) -> dict[str, Any]:
    """Raise unless the Hub reports ``repo`` private and requests without a token get 401."""
    info = api.repo_info(repo_id=repo, repo_type=repo_type, files_metadata=True)
    if getattr(info, "private", None) is not True:
        raise Refused(f"{repo} is not private on the Hub")
    statuses = {"repo": anonymous_status(endpoint + _api_path(repo, repo_type), opener)}
    if file_rel is not None:
        statuses["file"] = anonymous_status(endpoint + _file_path(repo, repo_type, file_rel), opener)
    bad = {k: v for k, v in statuses.items() if v != 401}
    if bad:
        raise Refused(f"{repo}: a request without a token got {bad}, expected 401")
    return {"info": info, "anonymous_status": statuses}


def verify(api: Any, repo: str, repo_type: str, folder: str | Path, *, card_text: str | None = None,
           opener: Opener | None = None, endpoint: str = ENDPOINT) -> dict[str, Any]:
    """Compare the Hub's file list with the folder (and the card). Raises :class:`Refused` on any difference."""
    rels = plan_files(folder, card=card_text is not None)
    local = {rel: file_hashes(Path(folder) / rel) for rel in rels}
    if card_text is not None:
        local["README.md"] = bytes_hashes(card_text.encode("utf-8"))
    checked = check_private(api, repo, repo_type, opener=opener, file_rel="README.md" if "README.md" in local
                            else rels[0], endpoint=endpoint)
    info = checked["info"]
    remote = {s.rfilename: s for s in info.siblings or []}
    problems: list[str] = []
    files: dict[str, Any] = {}
    for rel, want in sorted(local.items()):
        got = remote.get(rel)
        if got is None:
            problems.append(f"{rel}: not on the Hub")
            continue
        lfs = getattr(got, "lfs", None)
        lfs_sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if getattr(got, "size", None) != want["bytes"]:
            problems.append(f"{rel}: {getattr(got, 'size', None)} bytes on the Hub, {want['bytes']} here")
        if lfs_sha is not None:
            how = "lfs_sha256"
            if lfs_sha != want["sha256"]:
                problems.append(f"{rel}: SHA-256 on the Hub is {lfs_sha}, here {want['sha256']}")
        else:
            how = "git_blob"
            if getattr(got, "blob_id", None) != want["git_blob"]:
                problems.append(f"{rel}: git blob on the Hub is {getattr(got, 'blob_id', None)}, "
                                f"here {want['git_blob']}")
        files[rel] = {"bytes": want["bytes"], "sha256": want["sha256"], "checked_by": how}
    extra = sorted(set(remote) - set(local) - {".gitattributes"})
    if extra:
        problems.append(f"on the Hub but not in the folder: {extra}")
    if problems:
        raise Refused(f"{repo}: " + "; ".join(problems))
    return {"repo_id": repo, "repo_type": repo_type, "private": True, "commit": getattr(info, "sha", None),
            "anonymous_status": checked["anonymous_status"], "n_files": len(files), "files": files}


def push(api: Any, repo: str, repo_type: str, folder: str | Path, *, card_text: str | None = None,
         message: str | None = None, data_files: Iterable[str] = (), forbid_text: Iterable[str] = (),
         secrets: Iterable[str] = (), into_existing: bool = False, opener: Opener | None = None,
         endpoint: str = ENDPOINT) -> dict[str, Any]:
    """Create ``repo`` private, upload ``folder`` and the card, verify. Returns the record of :func:`verify`."""
    if repo_type not in REPO_TYPES:
        raise Refused(f"repo type {repo_type!r} is not one of {REPO_TYPES}")
    if not _REPO_ID.match(repo):
        raise Refused(f"repo id {repo!r} is not org/name")
    rels = plan_files(folder, card=card_text is not None)
    problems = content_problems(folder, rels, data_files=data_files, forbid_text=forbid_text, secrets=secrets,
                                card_text=card_text)
    if problems:
        raise Refused(f"{len(problems)} content problems, nothing uploaded: " + "; ".join(problems[:20]))
    exists = bool(api.repo_exists(repo_id=repo, repo_type=repo_type))
    if exists and not into_existing:
        raise Refused(f"{repo} already exists; an existing repository is written to only with --into-existing")
    if not exists:
        api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=False)
    check_private(api, repo, repo_type, opener=opener, endpoint=endpoint)
    message = message or f"Upload {len(rels)} files"
    api.upload_folder(repo_id=repo, repo_type=repo_type, folder_path=str(folder), allow_patterns=rels,
                      commit_message=message)
    if card_text is not None:
        api.upload_file(repo_id=repo, repo_type=repo_type, path_or_fileobj=card_text.encode("utf-8"),
                        path_in_repo="README.md", commit_message=f"{message}: card")
    return verify(api, repo, repo_type, folder, card_text=card_text, opener=opener, endpoint=endpoint)


# --- filtered copies -------------------------------------------------------------------------------------------
def _has_key(obj: Any, names: set[str]) -> bool:
    if isinstance(obj, dict):
        return any(k in names or _has_key(v, names) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_key(v, names) for v in obj)
    return False


def strip_fields(src: str | Path, out: str | Path, drop: Iterable[str]) -> dict[str, Any]:
    """Copy JSONL ``src`` to ``out`` without the top-level fields ``drop``. Refuses to overwrite, a line that is not
    an object, and a row that still carries a dropped name deeper down. Returns the filter record."""
    names = set(drop)
    if not names:
        raise Refused("no field to drop")
    src, out = Path(src), Path(out)
    if out.exists():
        raise Refused(f"{out} exists")
    counts = dict.fromkeys(sorted(names), 0)
    rows = 0
    lines: list[str] = []
    with open(src, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise Refused(f"{src} line {n}: not an object")
            for name in names:
                if name in row:
                    counts[name] += row[name] is not None
                    del row[name]
            if _has_key(row, names):
                raise Refused(f"{src} line {n}: a dropped field name also occurs inside another field")
            lines.append(json.dumps(row, ensure_ascii=False))
            rows += 1
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return {"filter": "strip", "source": src.name, "out": out.name, "dropped_fields": sorted(names), "rows": rows,
            "rows_with_a_value": counts, "source_sha256": file_hashes(src)["sha256"],
            "out_sha256": file_hashes(out)["sha256"]}


def rewrite_prefix(src: str | Path, out: str | Path, prefix: str, replacement: str = "") -> dict[str, Any]:
    """Copy text file ``src`` to ``out`` with every ``prefix`` replaced. A ``.json`` file must still parse."""
    if not prefix:
        raise Refused("empty prefix")
    src, out = Path(src), Path(out)
    if out.exists():
        raise Refused(f"{out} exists")
    text = src.read_text(encoding="utf-8")
    new = text.replace(prefix, replacement)
    if src.name.endswith(".json"):
        json.loads(new)
    out.write_text(new, encoding="utf-8")
    return {"filter": "rewrite", "source": src.name, "out": out.name, "replaced": text.count(prefix),
            "replacement": replacement, "source_sha256": file_hashes(src)["sha256"],
            "out_sha256": file_hashes(out)["sha256"]}


# --- command line ------------------------------------------------------------------------------------------------
def read_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from huggingface_hub import get_token  # noqa: PLC0415 - optional: only an upload needs the hub client
        token = get_token()
    if not token:
        raise SystemExit("no Hugging Face token: set HF_TOKEN or run `hf auth login`")
    return token


def hub_api(token: str) -> Any:
    from huggingface_hub import HfApi  # noqa: PLC0415 - optional: only an upload needs the hub client
    return HfApi(token=token)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("push", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--repo", required=True, help="ORG/NAME")
        p.add_argument("--type", required=True, choices=REPO_TYPES)
        p.add_argument("--folder", required=True)
        p.add_argument("--card", default=None, help="text file uploaded as README.md")
        p.add_argument("--record", default=None, help="write the record here as JSON")
    p = sub.choices["push"]
    p.add_argument("--message", default=None)
    p.add_argument("--data-file", action="append", default=[], help="glob of data files that must carry a label")
    p.add_argument("--forbid-text", action="append", default=[], help="a text no uploaded file may hold")
    p.add_argument("--into-existing", action="store_true", help="add to a repository that already exists")
    p = sub.add_parser("strip")
    p.add_argument("--drop", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("src")
    p = sub.add_parser("rewrite")
    p.add_argument("--prefix", required=True)
    p.add_argument("--replacement", default="")
    p.add_argument("--out", required=True)
    p.add_argument("src")
    return ap


def main(argv: list[str] | None = None, *, api: Any = None, opener: Opener | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "strip":
            record = strip_fields(args.src, args.out, args.drop)
        elif args.command == "rewrite":
            record = rewrite_prefix(args.src, args.out, args.prefix, args.replacement)
        else:
            token = "" if api is not None else read_token()
            api = api if api is not None else hub_api(token)
            card_text = Path(args.card).read_text(encoding="utf-8") if args.card else None
            if args.command == "push":
                record = push(api, args.repo, args.type, args.folder, card_text=card_text, message=args.message,
                              data_files=args.data_file, forbid_text=args.forbid_text, secrets=[token],
                              into_existing=args.into_existing, opener=opener)
            else:
                record = verify(api, args.repo, args.type, args.folder, card_text=card_text, opener=opener)
            if args.record:
                Path(args.record).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except Refused as exc:
        sys.stderr.write(f"upload: {exc}\n")
        return 1
    say(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
