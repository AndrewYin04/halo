"""Plain-Python helpers behind ``hf_jobs/launch.py`` and ``hf_jobs/container.py``: the Hugging Face Jobs port of
the Modal jobs.

Nothing here imports ``huggingface_hub`` at module level, so every decision the launcher takes (the ``hf jobs run``
command line, the volumes it mounts, what a job can cost at worst, whether the credit allows it, which commands
the container runs) is tested on CPU by ``tests/test_hf_jobs.py``. The containers import this module too (it
travels with the repository export). Config resolution, the ``halo launch`` line, the ``vllm serve`` line and the
adapter checks are the ones of ``modal_jobs/guard_modal_lib.py``, imported unchanged.

How a job is laid out:

- **Code**: ``git archive`` of a pushed commit, kept as one ``code.tar`` in a local directory per commit that is
  mounted read-only at ``/code``; ``entry.sh`` unpacks it to ``/opt/halo-root`` and links ``/opt/guard``, the
  paths the configs name. The launcher resolves a training config from that export too, so a job
  never runs settings the commit does not hold.
- **Writes**: the container's own disk (``/mnt/halo``, ``HF_HOME=/scratch/hf``, ``TMPDIR=/scratch/tmp``).
  ``entry.sh`` copies the run's files to the private bucket mounted at ``/bucket``: every few minutes, when the
  container asks, before the timeout and when the job is stopped.
- **Reads**: folders of the bucket (and private Hub repositories) mounted read-only at the paths the Modal Volume
  had, ``/mnt/halo/checkpoints/<run>/...``, so an adapter's recorded base path still names its base.
- **No secret** enters a job: mounts are authorized when the job is created, the base model is public.

Measured on Hugging Face Jobs (December 2026, CPU jobs): a stopped job (``hf jobs cancel`` or its timeout) gets
SIGTERM and is killed 60 seconds later; it is billed by the minute until then; the timeout counts from the job's
creation, so time spent waiting for hardware uses it up; the job list of the API carries each job's ``timeout``
in seconds; a mount serves thousands of small files slowly (3,400 files took 3 min 49 s) and large files fast;
a file written to the read-write bucket mount keeps the modification time it was given for a few seconds only,
then shows its upload time, so ``entry.sh`` remembers what it copied instead of comparing the two sides.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _d in (_HERE.parent / "modal_jobs",):
    if (_d / "guard_modal_lib.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import guard_modal_lib as lib  # noqa: E402

REPO_ROOT = lib.REPO_ROOT

# --- account, bucket, hardware ---------------------------------------------------------------------------------
#: The private bucket every job mirrors its files to; it holds the Modal Volume's layout (``checkpoints/<run>/...``).
BUCKET = os.environ.get("GUARD_HF_BUCKET", "andrew-yin/halo-runs")
ENDPOINT = "https://huggingface.co"

#: Flavors the launcher submits, with the price per hour in USD (`hf jobs hardware`, read December 2026). A live
#: price is read before each submission and the higher of the two is used.
FLAVOR_USD_PER_HOUR = {"cpu-basic": 0.01, "cpu-upgrade": 0.03, "cpu-xl": 1.00, "h200": 5.00}
GPU_FLAVORS = frozenset({"h200"})
#: Halo image architecture per flavor (human-docs/huggingface-jobs.md:50-54): one H200 runs the hopper image.
FLAVOR_GPU = {"h200": "H200"}

#: Seconds a stopped job keeps running (and being billed) after SIGTERM, measured on a cancel and on a timeout.
KILL_GRACE_S = 60
#: Minutes the meter may add on top of the rounded run time (a 146 s job was billed 4 minutes).
BILLING_SLACK_MIN = 1

SCHEDULING_TIMEOUT = "30m"
ATTEMPTS = 1

#: The launcher refuses a job that would leave less than this of the credit, counting running jobs at their worst.
RESERVE_USD = 5.0
#: No submission once this much of the credit is spent.
STOP_SPENT_USD = 145.0
#: The credit granted to the account; ``spent`` is the larger of the meter and ``GRANTED_USD - balance``.
GRANTED_USD = 150.0

#: Job stages that no longer cost anything. Any other stage counts as running.
TERMINAL_STAGES = frozenset({"COMPLETED", "CANCELED", "ERROR", "DELETED"})

# --- container paths ---------------------------------------------------------------------------------------------
CODE_MOUNT = "/code"            # the repository export, read-only
JOB_MOUNT = "/job"              # this job's inputs (job.json, dataset, items files), read-only
MIRROR_MOUNT = "/bucket"        # the whole bucket, read-write: only entry.sh writes to it
SCRATCH = "/scratch"
ENTRY = f"{CODE_MOUNT}/entry.sh"           # beside code.tar: runs before the archive is unpacked

LORA_NAME = "guard-lora"
MERGED_NAME = "guard-merged"

SERVER_START_TIMEOUT_S = 1800
GUARD_MAX_MODEL_LEN = 16384
# guard.general's default completion budget plus room for the longest prompt (modal_jobs/eval.py GENERAL_*).
GENERAL_MAX_TOKENS = 32768
GENERAL_PROMPT_HEADROOM = 4096
GENERAL_MAX_MODEL_LEN = GENERAL_MAX_TOKENS + GENERAL_PROMPT_HEADROOM

#: Environment of every job: caches and temporary files on the container's disk, never on a mount.
BASE_ENV = {
    "HF_HOME": f"{SCRATCH}/hf",
    "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
    "TMPDIR": f"{SCRATCH}/tmp",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}
#: Training containers: lib.TRAIN_ENV with the caches moved off the mount.
TRAIN_ENV = {**{k: v for k, v in lib.TRAIN_ENV.items() if k not in ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR")},
             **BASE_ENV}
#: Serving containers (modal_jobs/eval.py: dev mode off on a server that only answers requests).
SERVE_ENV = {**BASE_ENV, "VLLM_SERVER_DEV_MODE": "0", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}

_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|API_?KEY|CREDENTIAL|WHITECIRCLE|NEBIUS|OPENROUTER|BASETEN", re.I)
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")


# --- durations and cost ------------------------------------------------------------------------------------------
_DURATION = re.compile(r"^(\d+)([smhd]?)$")
_UNIT_S = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str | int) -> int:
    """Seconds of an ``hf jobs`` duration: an integer with ``s`` (default), ``m``, ``h`` or ``d``."""
    m = _DURATION.match(str(text).strip())
    if not m or int(m.group(1)) <= 0:
        raise ValueError(f"duration {text!r}: a positive integer with s, m, h or d (e.g. 90m)")
    return int(m.group(1)) * _UNIT_S[m.group(2)]


def format_duration(seconds: int) -> str:
    """The shortest exact ``hf jobs`` spelling of ``seconds``."""
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def billed_minutes(timeout_s: int) -> int:
    """The most minutes a job with this timeout can be billed: the timeout, the kill grace, rounded up, plus the
    meter's slack."""
    return math.ceil((timeout_s + KILL_GRACE_S) / 60) + BILLING_SLACK_MIN


def worst_case_usd(flavor: str, timeout_s: int, prices: dict[str, float] | None = None) -> float:
    """What one job costs if it runs into its timeout: billed minutes x the flavor's price."""
    prices = FLAVOR_USD_PER_HOUR if prices is None else prices
    if flavor not in prices:
        raise ValueError(f"flavor {flavor!r} has no known price (known: {sorted(prices)})")
    return round(billed_minutes(timeout_s) * prices[flavor] / 60, 6)


def merge_prices(live: dict[str, float] | None) -> dict[str, float]:
    """The price table to budget with: for each flavor the higher of the recorded and the live price, and any
    further flavor the live list names (a job somebody started by hand may use one)."""
    out = dict(FLAVOR_USD_PER_HOUR)
    for name, usd in (live or {}).items():
        out[name] = max(out.get(name, 0.0), float(usd))
    return out


def parse_hardware(rows: list[dict[str, Any]]) -> dict[str, float]:
    """USD per hour by flavor from ``hf jobs hardware --format json``."""
    out = {}
    for row in rows:
        m = re.fullmatch(r"\$([0-9]+(?:\.[0-9]+)?)", str(row.get("cost/hour", "")).strip())
        if row.get("name") and m:
            out[str(row["name"])] = float(m.group(1))
    return out


# --- volumes -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Volume:
    """One ``-v`` of ``hf jobs run``: ``source`` is ``hf://...`` (a bucket folder or a repository) or a local
    directory, which the CLI first copies to the account's private artifacts bucket."""
    source: str
    mount: str
    read_only: bool = True

    def spec(self) -> str:
        if not self.mount.startswith("/") or ":" in self.mount:
            raise ValueError(f"mount path {self.mount!r}: absolute, without ':'")
        return f"{self.source}:{self.mount}:{'ro' if self.read_only else 'rw'}"


_BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REPO_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)(?:@([0-9a-f]{40}))?$")


def _clean_rel(path: str) -> str:
    rel = path.strip("/")
    if not rel or any(p in ("", ".", "..") for p in rel.split("/")) or ":" in rel:
        raise ValueError(f"path {path!r}: a relative path without '.', '..' or ':'")
    return rel


def bucket_volume(rel: str, mount: str, *, read_only: bool = True, bucket: str = BUCKET) -> Volume:
    """A folder of the bucket; ``rel`` empty mounts the whole bucket."""
    if not _BUCKET_RE.match(bucket):
        raise ValueError(f"bucket {bucket!r} is not namespace/name")
    sub = f"/{_clean_rel(rel)}" if rel.strip("/") else ""
    return Volume(f"hf://buckets/{bucket}{sub}", mount, read_only)


def repo_volume(repo: str, mount: str) -> Volume:
    """A Hub model repository (``org/name`` or ``org/name@<40-hex commit>``), always read-only."""
    if not _REPO_RE.match(repo):
        raise ValueError(f"repository {repo!r}: org/name or org/name@<40-hex commit>")
    return Volume(f"hf://{repo}", mount, True)


def local_volume(directory: Path | str, mount: str) -> Volume:
    return Volume(str(Path(directory)), mount, True)


def parse_repo_mount(text: str) -> tuple[str, str]:
    """``org/name[@commit]=/mnt/halo/...`` -> (repository, mount path under the local root)."""
    repo, sep, mount = text.partition("=")
    if not sep or not _REPO_RE.match(repo):
        raise ValueError(f"--mount-repo {text!r}: org/name[@<40-hex commit>]=/absolute/path")
    mount = mount.rstrip("/")
    if not mount.startswith(f"{lib.VOL}/"):
        raise ValueError(f"--mount-repo {text!r}: the path must be under {lib.VOL}/")
    _clean_rel(mount)
    return repo, mount


def vol_path(spec: str) -> str:
    """``vol:/checkpoints/x/merged`` -> ``/checkpoints/x/merged``: a path of the bucket, which keeps the Modal
    Volume's layout. Anything else is refused."""
    p = lib.parse_volume_path(spec)
    if p is None:
        raise ValueError(f"{spec!r}: give vol:/path (a path of the bucket, as on the Modal Volume)")
    return "/" + _clean_rel(p)


def read_mounts(vol_paths: Iterable[str], repo_mounts: Iterable[tuple[str, str]] = (), *,
                bucket: str = BUCKET) -> list[Volume]:
    """Read-only volumes that put each bucket path (``/checkpoints/x/merged``) at the same path under the local
    root. A path at or under a repository mount comes from that repository instead. Nested or repeated mount
    points are refused: one mount hiding another would serve the wrong files without an error."""
    repo_mounts = list(repo_mounts)
    volumes = [repo_volume(repo, mount) for repo, mount in repo_mounts]
    covered = [mount for _, mount in repo_mounts]
    for p in dict.fromkeys(vol_paths):
        target = f"{lib.VOL}{p}"
        if any(target == c or target.startswith(c + "/") for c in covered):
            continue
        volumes.append(bucket_volume(p, target, bucket=bucket))
    mounts = sorted(v.mount for v in volumes)
    for a, b in zip(mounts, mounts[1:], strict=False):
        if a == b or b.startswith(a + "/"):
            raise ValueError(f"mount {b} lies at or under mount {a}: give each directory once, the outermost")
    return volumes


def bucket_paths_needed(volumes: Iterable[Volume], bucket: str = BUCKET) -> list[str]:
    """Bucket folders the read-only volumes expect to exist (the launcher lists them before paying for a job)."""
    prefix = f"hf://buckets/{bucket}/"
    return [v.source[len(prefix):] for v in volumes if v.read_only and v.source.startswith(prefix)]


# --- the `hf jobs run` command line ---------------------------------------------------------------------------------
def check_env(env: dict[str, str]) -> dict[str, str]:
    """Refuse an environment that would carry a credential into a job."""
    for key, value in env.items():
        if not _ENV_NAME.match(key):
            raise ValueError(f"environment name {key!r}")
        if _SECRET_NAME.search(key):
            raise ValueError(f"environment variable {key}: no token or key enters a job (mounts need none)")
        if "\n" in str(value):
            raise ValueError(f"environment variable {key}: a value without line breaks")
    return env


def jobs_run_argv(*, name: str, image: str, flavor: str, timeout_s: int, kind: str, env: dict[str, str],
                  volumes: Sequence[Volume], labels: dict[str, str] | None = None, hf: str = "hf",
                  job_file: str = f"{JOB_MOUNT}/job.json", dry_run: bool = False) -> list[str]:
    """``hf jobs run`` for one job. Always detached, with a flavor, a timeout, a 30-minute scheduling timeout and
    one attempt; never a secret; the command is ``bash entry.sh <kind> <job.json>``."""
    if flavor not in FLAVOR_USD_PER_HOUR:
        raise ValueError(f"flavor {flavor!r}: one of {sorted(FLAVOR_USD_PER_HOUR)}")
    if not isinstance(timeout_s, int) or timeout_s <= 0:
        raise ValueError("every job needs a timeout")
    lib.check_run_name(name)
    labels = {"project": "halo-guard", "kind": kind, **(labels or {})}
    for key, value in labels.items():
        if not _LABEL.match(key) or not _LABEL.match(str(value)):
            raise ValueError(f"label {key}={value}: letters, digits, '.', '_', '-'")
    argv = [hf, "jobs", "run", "--dry-run"] if dry_run else [hf, "jobs", "run", "--detach", "--format", "json"]
    argv += ["--name", name, "--flavor", flavor, "--timeout", format_duration(timeout_s),
             "--scheduling-timeout", SCHEDULING_TIMEOUT, "--attempts", str(ATTEMPTS)]
    for key, value in labels.items():
        argv += ["-l", f"{key}={value}"]
    for key, value in check_env(dict(env)).items():
        argv += ["-e", f"{key}={value}"]
    mounts = [v.mount for v in volumes]
    if len(set(mounts)) != len(mounts):
        raise ValueError(f"a mount path is used twice: {sorted(mounts)}")
    for v in volumes:
        argv += ["-v", v.spec()]
    return [*argv, image, "--", "bash", ENTRY, kind, job_file]


def parse_submit_output(stdout: str) -> dict[str, str]:
    """``{"id", "url"}`` from the JSON line ``hf jobs run --detach --format json`` prints."""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, dict) and data.get("id"):
                return {"id": str(data["id"]), "url": str(data.get("url") or "")}
    raise ValueError("hf jobs run printed no job id")


# --- budget ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    """The launcher's decision on one submission, with every number it used."""
    ok: bool
    reasons: tuple[str, ...]
    balance_usd: float
    spent_usd: float
    active_worst_usd: float
    job_worst_usd: float
    left_after_usd: float
    active_jobs: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reasons": list(self.reasons), "balance_usd": self.balance_usd,
                "spent_usd": self.spent_usd, "active_worst_usd": self.active_worst_usd,
                "job_worst_usd": self.job_worst_usd, "left_after_usd": self.left_after_usd,
                "reserve_usd": RESERVE_USD, "stop_spent_usd": STOP_SPENT_USD, "active_jobs": list(self.active_jobs)}


def job_stage(job: dict[str, Any]) -> str:
    status = job.get("status")
    return str((status.get("stage") if isinstance(status, dict) else status) or "UNKNOWN").upper()


def job_name(job: dict[str, Any]) -> str | None:
    """The ``--name`` a job was submitted with (the platform keeps it as the label ``name``)."""
    labels = job.get("labels")
    return labels.get("name") if isinstance(labels, dict) else None


def job_created_epoch(job: dict[str, Any]) -> float | None:
    """``createdAt`` of a job record (``2026-12-10T03:36:41.049Z``) as seconds since the epoch, UTC."""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z", str(job.get("createdAt") or ""))
    return float(calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))) if m else None


def jobs_of_run(jobs: Iterable[dict[str, Any]], run: str, since_epoch: float | None = None) -> list[dict[str, Any]]:
    """Jobs named ``run`` that still run, or (with ``since_epoch``) were created at or after that time: the jobs
    one submission of ``run`` can have left on the account."""
    out = []
    for j in jobs:
        if job_name(j) != run:
            continue
        created = job_created_epoch(j)
        if job_stage(j) not in TERMINAL_STAGES or (since_epoch is not None and created is not None
                                                   and created >= since_epoch):
            out.append(j)
    return out


def active_jobs(jobs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Jobs of the account that can still cost money: every stage that is not terminal (RUNNING, SCHEDULING and
    any stage this code has not seen)."""
    return [j for j in jobs if job_stage(j) not in TERMINAL_STAGES]


def spent_usd(balance_usd: float, usage: dict[str, Any], granted_usd: float = GRANTED_USD) -> float:
    """Credit spent so far: the larger of the jobs meter and what is missing from the granted credit."""
    used = float((usage.get("usage") or usage).get("usedMicroUsd") or 0) / 1e6
    return round(max(used, granted_usd - balance_usd), 6)


def check_budget(*, balance_usd: float, usage: dict[str, Any], jobs: Iterable[dict[str, Any]], flavor: str,
                 timeout_s: int, prices: dict[str, float] | None = None, reserve_usd: float = RESERVE_USD,
                 stop_spent_usd: float = STOP_SPENT_USD, granted_usd: float = GRANTED_USD) -> Budget:
    """Allow a submission only if ``balance - sum(worst case of running jobs) - this job's worst case`` stays at
    or above the reserve, and less than the stop line is spent. A running job whose timeout or price is unknown
    cannot be bounded, so it refuses the submission."""
    prices = merge_prices(prices)
    reasons: list[str] = []
    running = []
    active_worst = 0.0
    for j in active_jobs(jobs):
        jid, jflavor, jtimeout = str(j.get("id")), j.get("flavor"), j.get("timeout")
        entry: dict[str, Any] = {"id": jid, "name": job_name(j), "flavor": jflavor, "timeout_s": jtimeout,
                                 "stage": job_stage(j)}
        if not isinstance(jtimeout, int) or jtimeout <= 0 or jflavor not in prices:
            reasons.append(f"job {jid} ({job_stage(j)}, flavor {jflavor}, timeout {jtimeout}) cannot be bounded: "
                           "wait for it or cancel it")
        else:
            entry["worst_usd"] = worst_case_usd(jflavor, jtimeout, prices)
            active_worst += entry["worst_usd"]
        running.append(entry)
    job_worst = worst_case_usd(flavor, timeout_s, prices)
    spent = spent_usd(balance_usd, usage, granted_usd)
    left = round(balance_usd - active_worst - job_worst, 6)
    if left < reserve_usd:
        reasons.append(f"balance ${balance_usd:.2f} - running jobs' worst case ${active_worst:.2f} - this job's "
                       f"worst case ${job_worst:.2f} = ${left:.2f}, under the ${reserve_usd:.2f} reserve")
    if spent >= stop_spent_usd:
        reasons.append(f"${spent:.2f} of the credit is spent: no submission at or past ${stop_spent_usd:.2f}")
    return Budget(ok=not reasons, reasons=tuple(reasons), balance_usd=round(balance_usd, 6), spent_usd=spent,
                  active_worst_usd=round(active_worst, 6), job_worst_usd=job_worst, left_after_usd=left,
                  active_jobs=tuple(running))


@dataclass
class Readers:
    """How the launcher reads the account: the credit balance, the jobs meter, the job list and live prices.
    Tests pass stand-ins; :func:`hub_readers` builds the real ones."""
    balance: Callable[[], dict[str, Any]]
    usage: Callable[[], dict[str, Any]]
    jobs: Callable[[], list[dict[str, Any]]]
    prices: Callable[[], dict[str, float]]
    job: Callable[[str], dict[str, Any]] | None = None    # one job's record, by id
    bucket_files: Callable[[str], int] | None = None      # files under a bucket folder (None: not checked)


def _retry(fn: Callable[[], Any], what: str, tries: int = 4, sleep: Callable[[float], None] = time.sleep) -> Any:
    last: Exception | None = None
    for i in range(tries):
        try:
            return fn()
        except (OSError, ValueError, subprocess.SubprocessError, urllib.error.URLError) as exc:
            last = exc
            if i + 1 < tries:
                sleep(2.0 * (i + 1))
    raise RuntimeError(f"could not read {what}: {type(last).__name__}: {last}")


def next_page(link_header: str | None, endpoint: str = ENDPOINT) -> str | None:
    """The ``rel="next"`` URL of a ``Link`` response header, as the Hub's list endpoints page; None on the last
    page. A link that leaves the endpoint is refused: the token goes only to the Hub."""
    m = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', link_header or "")
    if not m:
        return None
    if not m.group(1).startswith(f"{endpoint}/"):
        raise ValueError(f"next page {m.group(1)!r} is not on {endpoint}")
    return m.group(1)


def namespace_of(bucket: str = BUCKET) -> str:
    return bucket.split("/", 1)[0]


def hub_readers(hf: str, token: str, *, bucket: str = BUCKET, endpoint: str = ENDPOINT) -> Readers:
    """Readers over the ``hf`` command and the Hub API. ``token`` is sent only in the Authorization header."""
    env = {**os.environ, "HF_TOKEN": token}

    def run_json(args: list[str]) -> Any:
        p = subprocess.run([hf, *args], capture_output=True, text=True, timeout=120, env=env)
        if p.returncode != 0:
            raise OSError(f"hf {' '.join(args[:3])} exited {p.returncode}")
        return json.loads(p.stdout)

    def get_json(path: str) -> Any:
        req = urllib.request.Request(f"{endpoint}{path}", headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))

    def get_list(path: str) -> list[Any]:
        """Every page of a list endpoint (a job missing from the list would not be budgeted)."""
        out: list[Any] = []
        url: str | None = f"{endpoint}{path}"
        while url:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                page = json.loads(r.read().decode("utf-8"))
                url = next_page(r.headers.get("Link"), endpoint)
            if not isinstance(page, list):
                raise ValueError(f"{path} did not return a list")
            out += page
        return out

    def bucket_files(rel: str) -> int:
        p = subprocess.run([hf, "buckets", "list", f"{bucket}/{_clean_rel(rel)}", "-R", "--format", "json"],
                           capture_output=True, text=True, timeout=120, env=env)
        if p.returncode != 0:
            raise OSError(f"hf buckets list exited {p.returncode}")
        rows = json.loads(p.stdout) if p.stdout.strip() else []      # nothing under the prefix prints nothing
        return sum(1 for r in rows if isinstance(r, dict) and r.get("type", "file") != "directory")

    return Readers(
        balance=lambda: _retry(lambda: run_json(["billing", "credits", "info", "--format", "json"]), "the credit"),
        usage=lambda: _retry(lambda: get_json("/api/settings/billing/usage/jobs"), "the jobs meter"),
        jobs=lambda: _retry(lambda: get_list(f"/api/jobs/{namespace_of(bucket)}"), "the job list"),
        job=lambda job_id: _retry(lambda: get_json(f"/api/jobs/{namespace_of(bucket)}/{job_id}"), "the job"),
        prices=lambda: parse_hardware(_retry(lambda: run_json(["jobs", "hardware", "--format", "json"]),
                                             "the hardware list")),
        bucket_files=lambda rel: _retry(lambda: bucket_files(rel), f"bucket folder {rel}"),
    )


def read_budget(readers: Readers, *, flavor: str, timeout_s: int) -> tuple[Budget, dict[str, Any]]:
    """Read the account and decide. Returns the decision and the raw readings (for the spend log). A failed read
    raises: without a reading nothing is submitted."""
    balance = readers.balance()
    usage = readers.usage()
    jobs = readers.jobs()
    prices = readers.prices()
    if not isinstance(balance, dict) or not isinstance(balance.get("balance_usd"), (int, float)):
        raise RuntimeError("the credit reading has no balance_usd")
    budget = check_budget(balance_usd=float(balance["balance_usd"]), usage=usage, jobs=jobs, flavor=flavor,
                          timeout_s=timeout_s, prices=prices)
    return budget, {"balance": balance, "usage": usage, "active_jobs": list(budget.active_jobs)}


def spend_row(phase: str, run: str, readings: dict[str, Any], *, job_id: str | None = None,
              budget: Budget | None = None, now: float | None = None, **extra: Any) -> dict[str, Any]:
    """One line of the spend log."""
    usage = readings.get("usage") or {}
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now if now is not None else time.time())),
            "phase": phase, "run": run, "job_id": job_id,
            "balance_usd": (readings.get("balance") or {}).get("balance_usd"),
            "used_micro_usd": (usage.get("usage") or usage).get("usedMicroUsd"),
            "total_minutes": (usage.get("usage") or usage).get("totalMinutes"),
            "budget": budget.as_dict() if budget else None, "readings": readings, **extra}


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


# --- code export -------------------------------------------------------------------------------------------------
def _git(repo: Path, *args: str, binary: bool = False) -> Any:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=300, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {p.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return p.stdout if binary else p.stdout.decode("utf-8", "replace").strip()


def halo_checkout(repo_root: Path = REPO_ROOT) -> Path:
    """The git checkout that holds this package: the Halo fork ``halo launch --root`` runs."""
    top = Path(_git(repo_root, "rev-parse", "--show-toplevel"))
    if not lib.looks_like_halo(top):
        raise RuntimeError(f"{top} is not a Halo checkout: the jobs run the fork this package is committed in")
    return top


def commit_is_pushed(repo: Path, commit: str) -> bool:
    """True when a remote-tracking branch contains ``commit`` (as of the last fetch or push)."""
    return bool(_git(repo, "branch", "-r", "--contains", commit))


CODE_TAR = "code.tar"
ENTRY_REL = "injection-guard/hf_jobs/entry.sh"


def _export_complete(dest: Path) -> bool:
    return (dest / "GUARD_EXPORT.json").is_file() and (dest / CODE_TAR).is_file()


def _finish_export(tmp: Path, dest: Path, entry: bytes, meta: dict[str, Any]) -> Path:
    """Publish a built export under its name. Another launcher may have published the same one meanwhile:
    then that one is used and this one is dropped."""
    (tmp / "entry.sh").write_bytes(entry)
    (tmp / "GUARD_EXPORT.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    try:
        tmp.rename(dest)
    except OSError:
        shutil.rmtree(tmp)
        if not _export_complete(dest):
            raise
    return dest


def _export_slot(dest: Path) -> Path | None:
    """None when ``dest`` holds a complete export; else a temporary directory of this process to build it in."""
    if _export_complete(dest):
        return None
    if dest.exists():
        raise RuntimeError(f"{dest} exists without a complete export: remove it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{dest.name}.", dir=dest.parent))


def export_commit(repo: Path, commit: str, state_dir: Path) -> Path:
    """``git archive`` of ``commit`` as ``<state>/code-<commit[:12]>/code.tar``, with ``entry.sh`` beside it (kept:
    one directory per commit names the code a job ran). One archive, because a mount serves 3,400 small files
    in minutes and one file in a second. Returns the directory."""
    dest = Path(state_dir) / f"code-{commit[:12]}"
    tmp = _export_slot(dest)
    if tmp is None:
        return dest
    (tmp / CODE_TAR).write_bytes(_git(repo, "archive", "--format=tar", commit, binary=True))
    try:
        entry = _git(repo, "show", f"{commit}:{ENTRY_REL}", binary=True)
    except RuntimeError as exc:
        shutil.rmtree(tmp)
        raise RuntimeError(f"commit {commit[:12]} does not hold {ENTRY_REL}: commit and push the hf_jobs "
                           "directory first") from exc
    return _finish_export(tmp, dest, entry, {"commit": commit, "dirty": False})


def export_worktree(repo: Path, commit: str, state_dir: Path) -> tuple[Path, str]:
    """The work tree as it is (tracked and untracked files that git does not ignore), for smoke tests of code
    that is not committed yet. Returns the directory and the sha256 over its file list and contents."""
    names = sorted(n for n in _git(repo, "ls-files", "-co", "--exclude-standard", "-z").split("\0")
                   if n and (repo / n).is_file() and not (repo / n).is_symlink())
    digest = hashlib.sha256()
    for n in names:
        digest.update(n.encode("utf-8") + b"\0" + lib.sha256_file(repo / n).encode("ascii") + b"\n")
    tree = digest.hexdigest()
    dest = Path(state_dir) / f"code-{commit[:12]}-wt-{tree[:12]}"
    tmp = _export_slot(dest)
    if tmp is None:
        return dest, tree
    with tarfile.open(tmp / CODE_TAR, "w") as tar:
        for n in names:
            tar.add(repo / n, arcname=n, recursive=False)
    return _finish_export(tmp, dest, (repo / ENTRY_REL).read_bytes(),
                          {"commit": commit, "dirty": True, "tree_sha256": tree}), tree


def code_file(code_dir: Path | str, rel: str) -> bytes:
    """One file of an export (``rel`` from the repository root), read from its ``code.tar``: what the job will
    run, whatever the work tree holds now."""
    try:
        with tarfile.open(Path(code_dir) / CODE_TAR) as tar:
            member = tar.extractfile(tar.getmember(rel))
            if member is None:
                raise KeyError(rel)
            return member.read()
    except (KeyError, OSError, tarfile.TarError) as exc:
        raise RuntimeError(f"the code this job runs ({Path(code_dir).name}) does not hold {rel}: commit and push "
                           "it first") from exc


def load_config_text(text: str, name: str) -> dict[str, Any]:
    """A config file's mapping (lib.load_config, for text read from an export)."""
    import yaml  # noqa: PLC0415 - pyyaml is the optional `check` extra, as in guard_modal_lib.load_config

    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{name}: not a mapping")
    return data


def config_rel(given: str | None, default: str, repo_root: Path = REPO_ROOT) -> str:
    """``configs/<name>.yaml`` for ``--config`` (default: the method's own config). Only files directly under the
    package's ``configs`` directory are accepted: they are the ones tests/test_configs*.py check key by key."""
    if not given:
        return default
    cand = Path(given).expanduser()
    path = (cand if cand.is_absolute() else next((b / cand for b in (Path.cwd(), repo_root) if (b / cand).is_file()),
                                                 repo_root / cand)).resolve()
    if path.parent != (repo_root / "configs").resolve() or path.suffix != ".yaml":
        raise ValueError(f"--config {given}: a .yaml file of {repo_root / 'configs'}")
    return f"configs/{path.name}"


def advantage_in_code(code_dir: Path | str) -> tuple[bool, list[str]]:
    """Whether the export itself carries the ``mean_center`` advantage method, and (when it does not) the
    reasons the launch-time patches of the Modal library would not apply to it."""
    with tempfile.TemporaryDirectory() as tmp:
        for patch in lib.HALO_PATCHES:
            target = Path(tmp, patch.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.write_bytes(code_file(code_dir, patch.path))
            except RuntimeError:
                continue                       # check_halo_patches names the missing file
        if mean_center_in_fork(Path(tmp)):
            return True, []
        return False, lib.check_halo_patches(Path(tmp))


def mean_center_in_fork(root: Path) -> bool:
    """True when the checkout itself carries the ``mean_center`` advantage method (committed in the fork), so the
    launch-time patches of the Modal library have nothing to add."""
    files = [Path(root, p.path) for p in lib.HALO_PATCHES]
    return all(f.is_file() and '"mean_center"' in f.read_text(encoding="utf-8") for f in files)


# --- training input ------------------------------------------------------------------------------------------------
#: Label kinds (``X.label.json`` beside a data file) a method trains on. Items files of the evals carry other
#: kinds (``tooleval-items``, ``callpairs-items``, ``webreal eval items``) and are refused as training input.
TRAIN_LABEL_KINDS = {
    "sft": ("halo-sft",),
    "dpo": ("halo-dpo", "halo-dpo-callpairs"),
    "grpo": ("halo-grpo",),
}


def training_label_problems(label: dict[str, Any], method: str, file_name: str | None = None) -> list[str]:
    """Reasons a data file must not train ``method``: its label names another kind of file, another file, or a
    split other than train."""
    fmt = lib.METHODS[method].data_format
    probs = []
    kind = label.get("kind")
    if kind not in TRAIN_LABEL_KINDS[fmt]:
        probs.append(f"label kind {kind!r}: {method} trains on files written by guard.build "
                     f"({', '.join(TRAIN_LABEL_KINDS[fmt])}), never on items files")
    split = label.get("split")
    if split not in (None, "train"):
        probs.append(f"label split {split!r}: only the train split trains")
    if file_name is not None and label.get("data_file") != file_name:
        probs.append(f"the label describes {label.get('data_file')!r}, not {file_name}")
    return probs


#: Eval and fresh seeds every training file must have been compared with (guard.build REWARD_BUILD_DEDUP_SEEDS:
#: the eval seeds and the held-out fresh seeds), and the items per split and seed of that comparison (the size of
#: an eval run).
REQUIRED_DEDUP_SEEDS = (0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18)
REQUIRED_DEDUP_ITEMS = 1200


def training_stats_problems(stats: dict[str, Any] | None, *, file_name: str, rows: int) -> list[str]:
    """Reasons the ``X.stats.json`` that guard.build wrote beside a data file does not show the file was compared
    with every eval and held-out item: no stats, stats of another file, or a comparison that left seeds out."""
    if not isinstance(stats, dict) or not isinstance(stats.get("dedup"), dict):
        return ["no guard.build stats with a dedup section beside the file: only files guard.build wrote, with "
                "their X.stats.json, train"]
    probs = []
    if Path(str(stats.get("out") or "")).name != file_name:
        probs.append(f"the stats describe {stats.get('out')!r}, not {file_name}")
    if stats.get("rows") != rows:
        probs.append(f"the stats count {stats.get('rows')} rows, the file holds {rows}")
    dedup = stats["dedup"]
    if dedup.get("hits") != 0:
        probs.append(f"the eval-item comparison found {dedup.get('hits')} shared n-grams")
    seeds = dedup.get("seeds") if isinstance(dedup.get("seeds"), list) else []
    lacking = sorted(set(REQUIRED_DEDUP_SEEDS) - set(seeds))
    if lacking:
        probs.append(f"the file was not compared with eval/fresh seeds {lacking}: rebuild with --dedup-seeds "
                     f"{','.join(map(str, REQUIRED_DEDUP_SEEDS))}")
    n = dedup.get("eval_fresh_items_per_split_seed")
    if not isinstance(n, int) or n < REQUIRED_DEDUP_ITEMS:
        probs.append(f"the comparison took {n} items per split and seed, under {REQUIRED_DEDUP_ITEMS} (an eval "
                     "run's size): rebuild without --dedup-n")
    return probs


# --- server plans and steps ---------------------------------------------------------------------------------------
def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def parse_adapter(text: str, default_name: str = LORA_NAME) -> tuple[str, str]:
    """``[NAME=]vol:/checkpoints/x/output/checkpoint-N`` -> (served name, bucket path)."""
    name, sep, spec = text.partition("=")
    if not sep:
        name, spec = default_name, text
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name) or name in (MERGED_NAME, lib.MODEL):
        raise ValueError(f"adapter name {name!r}: letters, digits, '.', '_', '-', and not a served model's name")
    return name, vol_path(spec)


def server(*, merged: str | None = None, adapters: dict[str, str] | None = None,
           max_model_len: int = GUARD_MAX_MODEL_LEN, label: str = "") -> dict[str, Any]:
    """One ``vllm serve`` of a job: the base (``merged`` None) or a merged checkpoint, with adapters by served
    name. ``merged`` and the adapter values are bucket paths (``/checkpoints/...``)."""
    adapters = dict(adapters or {})
    models = [MERGED_NAME if merged else lib.MODEL, *adapters]
    return {"label": label, "merged": f"{lib.VOL}{merged}" if merged else None,
            "adapters": {n: f"{lib.VOL}{p}" for n, p in adapters.items()}, "max_model_len": int(max_model_len),
            "served_models": models, "steps": []}


def server_vol_paths(srv: dict[str, Any]) -> list[str]:
    """Bucket paths a server reads."""
    paths = ([srv["merged"]] if srv["merged"] else []) + list(srv["adapters"].values())
    return [p[len(lib.VOL):] for p in paths]


def parse_arm(text: str) -> tuple[str, dict[str, Any], str]:
    """One ``--arm``: ``[LABEL=]base``, ``[LABEL=]vol:/.../merged`` or ``[LABEL=]vol:/.../merged+vol:/.../adapter``
    (a merged checkpoint with an adapter trained on it; the adapter is the model under test). Returns the label,
    the server and the served model that is scored."""
    label, sep, spec = text.partition("=")
    if not sep:
        label, spec = "", text
    base, plus, adapter = spec.partition("+")
    if base == "base":
        if plus:
            raise ValueError(f"--arm {text!r}: an adapter over the base goes through its merged base")
        srv, model = server(), lib.MODEL
        label = label or "base"
    elif plus:
        srv, model = server(merged=vol_path(base), adapters={LORA_NAME: vol_path(adapter)}), LORA_NAME
        label = label or slug(vol_path(adapter).strip("/").split("/")[1])
    else:
        srv, model = server(merged=vol_path(base)), MERGED_NAME
        label = label or slug(vol_path(base).strip("/").split("/")[1]) + "-merged"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", label):
        raise ValueError(f"--arm label {label!r}: letters, digits, '.', '_', '-'")
    srv["label"] = label
    return label, srv, model


#: guard.eval flags the jobs set themselves: never through ``--extra``.
EVAL_OWN_FLAGS = ("--model", "--seed", "--server-url", "--out", "--split", "--reasoning-effort", "--gsm8k-efforts",
                  "--concurrency")
#: guard.general / guard.tooleval ``run`` flags the jobs set themselves.
GENERAL_OWN_FLAGS = ("--items", "--model", "--seed", "--server-url", "--out", "--concurrency")
EFFORTS = ("low", "medium", "high")


def extra_args(extra: str, own: Sequence[str]) -> list[str]:
    """Further flags from ``--extra``, split as a shell would; refuses the flags the job sets itself, also as
    ``--flag=value`` or abbreviated (argparse expands prefixes)."""
    args = shlex.split(extra or "")
    bad = [a for a in args if a.startswith("--") and len(name := a.split("=", 1)[0]) > 2
           and any(flag.startswith(name) for flag in own)]
    if bad:
        raise ValueError(f"{', '.join(bad)} set by the job, not --extra")
    return args


def parse_efforts(text: str) -> list[str]:
    out = [e.strip() for e in text.split(",") if e.strip()]
    if not out or len(set(out)) != len(out) or any(e not in EFFORTS for e in out):
        raise ValueError(f"efforts {text!r}: distinct values from {', '.join(EFFORTS)}")
    return out


def parse_seeds(text: str) -> list[int]:
    out = [int(s) for s in text.split(",") if s.strip()]
    if not out or len(set(out)) != len(out) or any(s < 0 for s in out):
        raise ValueError(f"seeds {text!r}: distinct non-negative integers")
    return out


def eval_steps(*, run: str, model: str, seeds: Sequence[int], efforts: Sequence[str], split: str = "eval",
               gsm8k_n: int = 500, max_tokens: int = 12288, extra: Sequence[str] = (),
               concurrency: int = 64) -> list[dict[str, Any]]:
    """``guard.eval`` for each effort and seed, with the flags every stored arm record was made with
    (``--suite all --gsm8k-n N --max-tokens 12288``). Files go to ``evals/<run>-<effort>/<model>-s<seed>.json``,
    the layout the Modal runs left."""
    if split not in ("eval", "fresh"):
        raise ValueError(f"split {split!r}: eval or fresh (the train split is for training)")
    steps = []
    for effort in efforts:
        sub = f"{lib.check_run_name(run)}-{effort}"
        for seed in seeds:
            out = f"evals/{sub}/{slug(model)}-s{seed}.json"
            steps.append({"tool": "eval", "model": model, "seed": int(seed), "out": out,
                          "log": out[:-len(".json")] + ".log", "concurrency": concurrency,
                          "extra": ["--split", split, "--reasoning-effort", effort, "--max-tokens", str(max_tokens),
                                    "--suite", "all", "--gsm8k-n", str(gsm8k_n), "--gsm8k-efforts", effort,
                                    *extra]})
    return steps


def general_steps(*, run: str, module: str, items: str, model: str, seeds: Sequence[int],
                  extra: Sequence[str] = (), concurrency: int = 64) -> list[dict[str, Any]]:
    """``guard.<module> run`` per seed (``general`` or ``tooleval``); files go to
    ``evals/<run>/<model>-s<seed>.<module>.jsonl``."""
    lib.check_general_module(module)
    steps = []
    for seed in seeds:
        out = f"evals/{lib.check_run_name(run)}/{slug(model)}-s{seed}.{module}.jsonl"
        steps.append({"tool": module, "model": model, "seed": int(seed), "items": items, "out": out,
                      "log": out[:-len(".jsonl")] + ".log", "concurrency": concurrency, "extra": list(extra)})
    return steps


def general_max_tokens(extra: Sequence[str]) -> int:
    """The ``--max-tokens`` that ``guard.general run`` will use with these extra flags."""
    for i, a in enumerate(extra):
        if a == "--max-tokens" and i + 1 < len(extra):
            return int(extra[i + 1])
        if a.startswith("--max-tokens="):
            return int(a.split("=", 1)[1])
    return GENERAL_MAX_TOKENS


#: Keys of one entry of a sample plan (a JSON list).
SAMPLE_PLAN_KEYS = {"out": str, "seed": int, "n_items": int, "samples": int, "reasoning_effort": str,
                    "max_tokens": int, "source": str, "extra": str}
SAMPLE_PLAN_DEFAULTS = {"reasoning_effort": "low", "max_tokens": 4096, "source": "guard", "extra": ""}


def check_sample_plan(plan: Any) -> list[dict[str, Any]]:
    """A sample plan: a list of ``{"out", "seed", "n_items", "samples"[, "reasoning_effort", "max_tokens",
    "source", "extra"]}``. ``guard.sample`` draws from the train split only; a plan cannot name another."""
    if not isinstance(plan, list) or not plan:
        raise ValueError("a sample plan is a non-empty JSON list")
    out, names = [], set()
    for i, raw in enumerate(plan):
        if not isinstance(raw, dict):
            raise ValueError(f"plan entry {i}: not an object")
        entry = {**SAMPLE_PLAN_DEFAULTS, **raw}
        unknown = sorted(set(entry) - set(SAMPLE_PLAN_KEYS))
        missing = sorted(set(SAMPLE_PLAN_KEYS) - set(entry))
        if unknown or missing:
            raise ValueError(f"plan entry {i}: unknown keys {unknown}, missing keys {missing}")
        for key, typ in SAMPLE_PLAN_KEYS.items():
            if not isinstance(entry[key], typ) or isinstance(entry[key], bool):
                raise ValueError(f"plan entry {i}: {key} must be {typ.__name__}")
        name = entry["out"]
        if Path(name).name != name or not name.endswith(".jsonl") or name in names:
            raise ValueError(f"plan entry {i}: out {name!r} must be a distinct bare file name ending in .jsonl")
        names.add(name)
        if entry["reasoning_effort"] not in (*EFFORTS, "none"):
            raise ValueError(f"plan entry {i}: reasoning_effort {entry['reasoning_effort']!r}")
        if entry["source"] not in ("guard", "gsm8k", "callpairs"):
            raise ValueError(f"plan entry {i}: source {entry['source']!r}")
        extra = lib.sample_extra_args(entry["extra"])
        if any(a.split("=", 1)[0].startswith("--sp") for a in extra):
            raise ValueError(f"plan entry {i}: --split is not set here (guard.sample draws from the train split)")
        out.append(entry)
    return out


def sample_steps(plan: Sequence[dict[str, Any]], models: Sequence[str], *, folder: str = "",
                 concurrency: int = 64) -> list[dict[str, Any]]:
    """``guard.sample`` for each model and plan entry. One model writes to ``samples/[<folder>/]<out>``; several
    write to ``samples/<folder>/<model>/<out>``."""
    if len(models) > 1 and not folder:
        raise ValueError("several models need a folder for their sample files")
    steps = []
    for model in models:
        sub = "/".join(p for p in ("samples", folder, slug(model) if len(models) > 1 else "") if p)
        for e in plan:
            out = f"{sub}/{e['out']}"
            args = ["--source", e["source"], "--n-items", str(e["n_items"]), "--samples", str(e["samples"]),
                    "--reasoning-effort", e["reasoning_effort"], "--max-tokens", str(e["max_tokens"]),
                    *lib.sample_extra_args(e["extra"])]
            steps.append({"tool": "sample", "model": model, "seed": int(e["seed"]), "out": out,
                          "log": out[:-len(".jsonl")] + ".log", "concurrency": concurrency, "extra": args})
    return steps


def step_argv(step: dict[str, Any], *, python: str, server_url: str = "http://localhost:8000") -> list[str]:
    """The command of one step, built by the Modal library's builders; paths are under the local root."""
    out = f"{lib.VOL}/{step['out']}"
    common = {"model": step["model"], "seed": step["seed"], "out": out, "server_url": server_url, "python": python,
              "concurrency": step.get("concurrency", 64), "extra": step.get("extra") or []}
    if step["tool"] == "eval":
        return lib.eval_argv(**common)
    if step["tool"] == "sample":
        return lib.sample_argv(**common)
    if step["tool"] in lib.GENERAL_MODULES:
        return lib.general_argv(items=step["items"], module=step["tool"], **common)
    raise ValueError(f"step tool {step['tool']!r}")


def serve_argv(srv: dict[str, Any], *, chat_template: str, adapter_ranks: dict[str, int] | None = None,
               port: int = 8000) -> list[str]:
    """The ``vllm serve`` line of one server (lib.vllm_serve_argv): the base at its pinned commit, or a merged
    directory as ``guard-merged``; adapters by name, with the smallest ``--max-lora-rank`` that holds them all."""
    lora = dict(srv["adapters"])
    rank = None
    if lora:
        ranks = adapter_ranks or {}
        rank = lib.lora_rank_flag(max(ranks[n] for n in lora))
    if srv["merged"]:
        return lib.vllm_serve_argv(model=srv["merged"], revision=None, served_name=MERGED_NAME,
                                   chat_template=chat_template, lora=lora or None, max_lora_rank=rank,
                                   max_model_len=srv["max_model_len"], port=port)
    return lib.vllm_serve_argv(chat_template=chat_template, lora=lora or None, max_lora_rank=rank,
                               max_model_len=srv["max_model_len"], port=port)


def sync_paths_of(servers: Iterable[dict[str, Any]]) -> list[str]:
    """Folders (relative to the local root) the steps write to: what entry.sh mirrors to the bucket."""
    out: list[str] = []
    for srv in servers:
        for step in srv["steps"]:
            folder = str(Path(step["out"]).parent)
            if folder not in out:
                out.append(folder)
    return out


def check_sync_paths(paths: Iterable[str], volumes: Iterable[Volume]) -> list[str]:
    """Sync paths, refused when one lies at, under or over a read-only mount: the mirror must never copy a
    mounted checkpoint back, and a run must never write where a mount is."""
    out = []
    mounts = [v.mount for v in volumes if v.mount.startswith(f"{lib.VOL}/")]
    for rel in paths:
        rel = _clean_rel(rel)
        target = f"{lib.VOL}/{rel}"
        for m in mounts:
            if target == m or target.startswith(m + "/") or m.startswith(target + "/"):
                raise ValueError(f"the job writes {target}, which overlaps the read-only mount {m}: pick another "
                                 "--run")
        out.append(rel)
    return out
