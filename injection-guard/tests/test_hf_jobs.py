"""CPU tests of the Hugging Face Jobs port: the plain-Python decisions in ``hf_jobs/guard_hf_lib.py``, the launcher
``hf_jobs/launch.py`` with stand-ins for the account readers and the ``hf`` command, and the container side
(``hf_jobs/entry.sh`` and ``hf_jobs/container.py``) run for real with a directory as the bucket and the stand-ins
of tests/fixtures/fake_bin for ``halo``, ``vllm`` and ``nvidia-smi``. Nothing touches the network or the Hub.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from guard import build as guard_build
from guard.gen import make_items
from tests.fixtures.oracle import write_oracle
from tests.test_e2e import ENV, PY, ROOT, _free_port, mock_server
from tests.test_general import write_items_file

sys.path.insert(0, str(ROOT / "hf_jobs"))
sys.path.insert(0, str(ROOT / "modal_jobs"))
import container
import guard_hf_lib as hlib
import guard_modal_lib as lib
import launch

HALO = Path(os.environ.get("HALO_REF_DIR", Path(__file__).resolve().parents[2]))
ENTRY = ROOT / "hf_jobs" / "entry.sh"
CONTAINER = ROOT / "hf_jobs" / "container.py"
FIXTURES = ROOT / "tests" / "fixtures"
needs_halo = pytest.mark.skipif(not lib.looks_like_halo(HALO), reason="no Halo checkout")
# An interpreter that can import Halo, and the gpt-oss tokenizer files: for the one test that runs Halo's own
# GRPO tokenization inside the job body (as tests/test_halo_mask_check_grpo.py finds them).
CPU_PY = Path(os.environ.get("HALO_CPU_PYTHON", os.path.expanduser("~/.venvs/halo-cpu312/bin/python")))
TOKENIZER = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/*/tokenizer.json")))
PRICES = {"cpu-basic": 0.01, "cpu-upgrade": 0.03, "cpu-xl": 1.0, "h200": 5.0}


# --- durations and cost ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,seconds", [("90", 90), ("90s", 90), ("5m", 300), ("3h", 10800), ("1d", 86400)])
def test_parse_duration(text, seconds):
    assert hlib.parse_duration(text) == seconds
    assert hlib.parse_duration(hlib.format_duration(seconds)) == seconds


@pytest.mark.parametrize("bad", ["", "0", "1.5h", "h", "-5m", "5 m", "5w"])
def test_parse_duration_refuses(bad):
    with pytest.raises(ValueError):
        hlib.parse_duration(bad)


def test_format_duration_is_the_shortest_exact_spelling():
    assert [hlib.format_duration(s) for s in (90, 300, 5400, 7200, 86400)] == ["90s", "5m", "90m", "2h", "1d"]


def test_worst_case_is_timeout_plus_kill_grace_times_price():
    # A 90-second job that ran into its timeout was billed 4 minutes: 90 s + the 60 s kill grace, rounded up, + 1.
    assert hlib.billed_minutes(90) == 4
    assert hlib.billed_minutes(3600) == 62
    assert hlib.worst_case_usd("h200", 3 * 3600, PRICES) == pytest.approx(182 * 5 / 60)
    assert hlib.worst_case_usd("cpu-xl", 1200, PRICES) == pytest.approx(22 / 60, abs=1e-6)
    assert hlib.worst_case_usd("cpu-basic", 300, PRICES) == pytest.approx(7 * 0.01 / 60, abs=1e-6)
    with pytest.raises(ValueError, match="no known price"):
        hlib.worst_case_usd("a100-large", 60, PRICES)


def test_prices_take_the_higher_of_table_and_live():
    live = hlib.parse_hardware([{"name": "h200", "cost/hour": "$6.50"}, {"name": "cpu-xl", "cost/hour": "$0.50"},
                                {"name": "l4x1", "cost/hour": "$0.80"}, {"name": "odd", "cost/hour": "n/a"}])
    assert live == {"h200": 6.5, "cpu-xl": 0.5, "l4x1": 0.8}
    merged = hlib.merge_prices(live)
    assert merged["h200"] == 6.5 and merged["cpu-xl"] == 1.0 and merged["l4x1"] == 0.8
    assert hlib.merge_prices(None) == hlib.FLAVOR_USD_PER_HOUR


# --- volumes -----------------------------------------------------------------------------------------------------
def test_volume_specs():
    b = hlib.BUCKET
    assert hlib.bucket_volume("", "/bucket", read_only=False).spec() == f"hf://buckets/{b}:/bucket:rw"
    assert hlib.bucket_volume("/checkpoints/a/merged/", "/mnt/halo/checkpoints/a/merged").spec() == (
        f"hf://buckets/{b}/checkpoints/a/merged:/mnt/halo/checkpoints/a/merged:ro")
    rev = "a" * 40
    assert hlib.repo_volume(f"org/name@{rev}", "/m").spec() == f"hf://org/name@{rev}:/m:ro"
    assert hlib.local_volume("/tmp/code-1", "/code").spec() == "/tmp/code-1:/code:ro"
    for bad in ("../x", "a/../b", "a:b"):
        with pytest.raises(ValueError):
            hlib.bucket_volume(bad, "/m")
    with pytest.raises(ValueError):
        hlib.repo_volume("org/name@main", "/m")
    with pytest.raises(ValueError):
        hlib.Volume("hf://x/y", "relative").spec()


def test_read_mounts_keep_the_volume_paths_and_prefer_repositories():
    repo = ("org/adapter", f"{lib.VOL}/checkpoints/dcc/output/checkpoint-208")
    vols = hlib.read_mounts(["/checkpoints/sft/merged", "/checkpoints/dcc/output/checkpoint-208",
                             "/checkpoints/sft/merged"], [repo])
    assert [v.spec() for v in vols] == [
        f"hf://org/adapter:{lib.VOL}/checkpoints/dcc/output/checkpoint-208:ro",
        f"hf://buckets/{hlib.BUCKET}/checkpoints/sft/merged:{lib.VOL}/checkpoints/sft/merged:ro"]
    assert hlib.bucket_paths_needed(vols) == ["checkpoints/sft/merged"]


def test_read_mounts_refuse_a_mount_inside_another():
    with pytest.raises(ValueError, match="at or under"):
        hlib.read_mounts(["/checkpoints/a/output", "/checkpoints/a/output/checkpoint-5"])
    assert hlib.parse_repo_mount(f"org/n={lib.VOL}/checkpoints/x/") == ("org/n", f"{lib.VOL}/checkpoints/x")
    for bad in ("org/n", "org/n=/elsewhere/x", f"n={lib.VOL}/x", f"org/n={lib.VOL}/a/../b"):
        with pytest.raises(ValueError):
            hlib.parse_repo_mount(bad)


def test_sync_paths_may_not_overlap_a_mount():
    vols = hlib.read_mounts(["/checkpoints/a/output"])
    assert hlib.check_sync_paths(["checkpoints/a/merged", "checkpoints/a/merge.json"], vols) == [
        "checkpoints/a/merged", "checkpoints/a/merge.json"]
    for bad in ("checkpoints/a", "checkpoints/a/output", "checkpoints/a/output/checkpoint-1"):
        with pytest.raises(ValueError, match="overlaps the read-only mount"):
            hlib.check_sync_paths([bad], vols)


# --- the hf jobs run line ------------------------------------------------------------------------------------------
def _argv(**kw):
    args = {"name": "run-a", "image": lib.IMAGES["vllm"], "flavor": "h200", "timeout_s": 7200, "kind": "serve",
            "env": {"HF_HOME": "/scratch/hf"}, "volumes": [hlib.local_volume("/x/code", "/code"),
                                                           hlib.bucket_volume("", "/bucket", read_only=False)]}
    args.update(kw)
    return hlib.jobs_run_argv(**args)


def _flag_values(argv, flag):
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_jobs_run_argv_always_sets_flavor_timeouts_and_one_attempt():
    argv = _argv()
    assert argv[:6] == ["hf", "jobs", "run", "--detach", "--format", "json"]
    assert _flag_values(argv, "--flavor") == ["h200"] and _flag_values(argv, "--timeout") == ["2h"]
    assert _flag_values(argv, "--scheduling-timeout") == ["30m"] and _flag_values(argv, "--attempts") == ["1"]
    assert _flag_values(argv, "--name") == ["run-a"]
    assert _flag_values(argv, "-l") == ["project=halo-guard", "kind=serve"]
    assert _flag_values(argv, "-e") == ["HF_HOME=/scratch/hf"]
    assert _flag_values(argv, "-v") == ["/x/code:/code:ro", f"hf://buckets/{hlib.BUCKET}:/bucket:rw"]
    i = argv.index(lib.IMAGES["vllm"])
    assert argv[i:] == [lib.IMAGES["vllm"], "--", "bash", "/code/entry.sh", "serve",
                        "/job/job.json"]
    # no secret flag of `hf jobs run`, no exposed port, no ssh
    assert not {"-s", "--secrets", "--secrets-file", "--env-file", "--expose", "--expose-public", "--ssh"} & set(argv)
    assert _argv(dry_run=True)[:4] == ["hf", "jobs", "run", "--dry-run"]


@pytest.mark.parametrize("name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WHITECIRCLE_API_KEY", "whitecircle_region",
                                  "OPENROUTER_API_KEY", "MY_SECRET", "NEBIUS_KEY", "DB_PASSWORD"])
def test_jobs_run_argv_refuses_any_credential(name):
    with pytest.raises(ValueError, match="no token or key enters a job"):
        _argv(env={name: "x"})


def test_jobs_run_argv_refusals():
    with pytest.raises(ValueError, match="flavor"):
        _argv(flavor="a100-large")
    with pytest.raises(ValueError, match="timeout"):
        _argv(timeout_s=0)
    with pytest.raises(ValueError, match="timeout"):
        _argv(timeout_s=None)
    with pytest.raises(ValueError, match="used twice"):
        _argv(volumes=[hlib.local_volume("/a", "/code"), hlib.local_volume("/b", "/code")])
    with pytest.raises(ValueError):
        _argv(name="bad name")
    with pytest.raises(ValueError):
        _argv(env={"A": "x\ny"})


def test_parse_submit_output():
    out = 'Syncing...\n{"id": "abc123", "name": "n", "url": "https://huggingface.co/jobs/u/abc123"}\nHint: x\n'
    assert hlib.parse_submit_output(out) == {"id": "abc123", "url": "https://huggingface.co/jobs/u/abc123"}
    with pytest.raises(ValueError):
        hlib.parse_submit_output("Job configuration:\n  image x\n")


# --- budget ------------------------------------------------------------------------------------------------------
def _usage(micro=0, details=()):
    return {"usage": {"usedMicroUsd": micro, "totalMinutes": 0, "jobDetails": list(details)}, "hasAccess": True}


def _job(jid, stage, flavor="h200", timeout=3600, name=None, created=None):
    job = {"id": jid, "flavor": flavor, "timeout": timeout, "status": {"stage": stage}}
    if name:
        job["labels"] = {"project": "halo-guard", "name": name}
    if created is not None:
        job["createdAt"] = time.strftime("%Y-%m-%dT%H:%M:%S.123Z", time.gmtime(created))
    return job


def test_next_page_follows_only_links_on_the_hub():
    link = '<https://huggingface.co/api/jobs/u?cursor=abc>; rel="next", <https://huggingface.co/api/jobs/u>; rel="first"'
    assert hlib.next_page(link) == "https://huggingface.co/api/jobs/u?cursor=abc"
    assert hlib.next_page(None) is None and hlib.next_page('<https://huggingface.co/x>; rel="prev"') is None
    with pytest.raises(ValueError, match="is not on https://huggingface.co"):
        hlib.next_page('<https://elsewhere.example.com/api/jobs/u?cursor=abc>; rel="next"')


def test_jobs_of_run_are_the_running_ones_and_the_ones_just_created():
    t = 1_800_000_000
    jobs = [_job("a", "RUNNING", name="r1"), _job("b", "COMPLETED", name="r1", created=t - 500),
            _job("c", "ERROR", name="r1", created=t + 3), _job("d", "RUNNING", name="r2"), _job("e", "RUNNING")]
    assert hlib.job_created_epoch(jobs[2]) == t + 3 and hlib.job_created_epoch(jobs[0]) is None
    assert hlib.job_name(jobs[0]) == "r1" and hlib.job_name(jobs[4]) is None
    assert [j["id"] for j in hlib.jobs_of_run(jobs, "r1")] == ["a"]
    assert [j["id"] for j in hlib.jobs_of_run(jobs, "r1", since_epoch=t)] == ["a", "c"]
    assert hlib.jobs_of_run(jobs, "r3", since_epoch=0) == []


def test_budget_allows_when_the_reserve_stays():
    b = hlib.check_budget(balance_usd=150.0, usage=_usage(), jobs=[], flavor="h200", timeout_s=3 * 3600,
                          prices=PRICES)
    assert b.ok and b.reasons == ()
    assert b.job_worst_usd == pytest.approx(182 * 5 / 60) and b.left_after_usd == pytest.approx(150 - 182 * 5 / 60)
    assert b.spent_usd == 0 and b.active_worst_usd == 0


def test_budget_refuses_under_the_reserve_counting_running_jobs():
    # 30 left; a running 3h h200 job can still take 15.17; a new 2h h200 job 10.17: 4.67 < 5
    jobs = [_job("run1", "RUNNING", timeout=3 * 3600), _job("done", "COMPLETED"), _job("err", "ERROR"),
            _job("can", "CANCELED")]
    b = hlib.check_budget(balance_usd=30.0, usage=_usage(), jobs=jobs, flavor="h200", timeout_s=2 * 3600,
                          prices=PRICES, granted_usd=30.0)
    assert not b.ok and len(b.reasons) == 1 and "under the $5.00 reserve" in b.reasons[0]
    assert b.active_worst_usd == pytest.approx(182 * 5 / 60) and [j["id"] for j in b.active_jobs] == ["run1"]
    assert b.left_after_usd == pytest.approx(30 - 182 * 5 / 60 - 122 * 5 / 60)
    # the same job alone fits
    assert hlib.check_budget(balance_usd=30.0, usage=_usage(), jobs=jobs[1:], flavor="h200", timeout_s=2 * 3600,
                             prices=PRICES, granted_usd=30.0).ok
    # exactly the reserve left is allowed, a cent less is not
    worst = hlib.worst_case_usd("cpu-xl", 3600, PRICES)
    assert hlib.check_budget(balance_usd=5.0 + worst, usage=_usage(), jobs=[], flavor="cpu-xl", timeout_s=3600,
                             prices=PRICES, granted_usd=5.0 + worst).ok
    assert not hlib.check_budget(balance_usd=4.99 + worst, usage=_usage(), jobs=[], flavor="cpu-xl",
                                 timeout_s=3600, prices=PRICES, granted_usd=4.99 + worst).ok


@pytest.mark.parametrize("stage", ["SCHEDULING", "RUNNING", "UPDATING", "SOMETHING_NEW"])
def test_budget_counts_every_non_terminal_stage(stage):
    b = hlib.check_budget(balance_usd=150.0, usage=_usage(), jobs=[_job("j", stage, "cpu-xl", 3600)],
                          flavor="cpu-basic", timeout_s=60, prices=PRICES)
    assert b.ok and b.active_worst_usd == pytest.approx(62 / 60, abs=1e-6)


def test_budget_refuses_past_the_stop_line():
    # the meter says 145 spent although the balance still looks large
    b = hlib.check_budget(balance_usd=150.0, usage=_usage(145_000_000), jobs=[], flavor="cpu-basic", timeout_s=60,
                          prices=PRICES)
    assert not b.ok and "no submission at or past $145.00" in b.reasons[0] and b.spent_usd == 145.0
    # the balance says 146 is gone although the meter reads 0
    b = hlib.check_budget(balance_usd=4.0, usage=_usage(0), jobs=[], flavor="cpu-basic", timeout_s=60,
                          prices=PRICES)
    assert not b.ok and b.spent_usd == 146.0 and any("at or past $145.00" in r for r in b.reasons)
    assert hlib.check_budget(balance_usd=5.02, usage=_usage(144_990_000), jobs=[], flavor="cpu-basic",
                             timeout_s=60, prices=PRICES).ok


@pytest.mark.parametrize("job", [{"id": "x", "flavor": "h200", "status": {"stage": "RUNNING"}},
                                 {"id": "x", "flavor": "h200", "timeout": None, "status": {"stage": "RUNNING"}},
                                 {"id": "x", "flavor": "mystery-gpu", "timeout": 600, "status": {"stage": "RUNNING"}},
                                 {"id": "x", "flavor": "h200", "timeout": 600}])
def test_budget_refuses_when_a_running_job_cannot_be_bounded(job):
    b = hlib.check_budget(balance_usd=150.0, usage=_usage(), jobs=[job], flavor="cpu-basic", timeout_s=60,
                          prices=PRICES)
    if "timeout" in job and job["timeout"] and job["flavor"] in PRICES:
        assert b.ok and b.active_jobs[0]["stage"] == "UNKNOWN"      # no stage: counted as running, and bounded
    else:
        assert not b.ok and "cannot be bounded" in b.reasons[0]


def test_budget_uses_a_higher_live_price():
    b = hlib.check_budget(balance_usd=150.0, usage=_usage(), jobs=[], flavor="h200", timeout_s=3600,
                          prices={"h200": 10.0})
    assert b.job_worst_usd == pytest.approx(62 * 10 / 60)


def _readers(balance=150.0, used=0, jobs=(), prices=None, fail=None, bucket=None, job_info=None):
    calls = []

    def reader(name, value):
        def read(*args):
            calls.append(name)
            if fail == name:
                raise RuntimeError(f"could not read {name}")
            return value(*args) if callable(value) else value
        return read

    r = hlib.Readers(balance=reader("balance", {"balance_usd": balance, "billing_mode": "prepaid"}),
                     usage=reader("usage", _usage(used)), jobs=reader("jobs", list(jobs)),
                     prices=reader("prices", prices or PRICES),
                     job=reader("job", job_info or (lambda jid: {"id": jid, "status": {"stage": "COMPLETED"},
                                                                  "durations": {"runningSecs": 5}})),
                     bucket_files=reader("bucket", bucket or (lambda rel: 0)))
    return r, calls


@pytest.mark.parametrize("fail", ["balance", "usage", "jobs", "prices"])
def test_read_budget_raises_when_a_reading_fails(fail):
    readers, _ = _readers(fail=fail)
    with pytest.raises(RuntimeError, match=f"could not read {fail}"):
        hlib.read_budget(readers, flavor="cpu-basic", timeout_s=60)


def test_read_budget_refuses_a_reading_without_a_balance():
    readers, _ = _readers()
    readers.balance = lambda: {"billing_mode": "prepaid"}
    with pytest.raises(RuntimeError, match="no balance_usd"):
        hlib.read_budget(readers, flavor="cpu-basic", timeout_s=60)


def test_spend_row_and_log(tmp_path):
    readers, _ = _readers(balance=149.5, used=500_000)
    budget, readings = hlib.read_budget(readers, flavor="cpu-xl", timeout_s=1200)
    row = hlib.spend_row("before", "run-a", readings, budget=budget, now=0.0, flavor="cpu-xl")
    assert row["utc"] == "1970-01-01T00:00:00Z" and row["phase"] == "before" and row["run"] == "run-a"
    assert row["balance_usd"] == 149.5 and row["used_micro_usd"] == 500_000 and row["flavor"] == "cpu-xl"
    assert row["budget"]["ok"] and row["budget"]["job_worst_usd"] == pytest.approx(22 / 60, abs=1e-6)
    log = tmp_path / "sub" / "spend.jsonl"
    hlib.append_jsonl(log, row)
    hlib.append_jsonl(log, {**row, "phase": "after"})
    assert [json.loads(x)["phase"] for x in log.read_text().splitlines()] == ["before", "after"]


def test_retry_gives_up_with_the_cause():
    naps = []

    def boom():
        raise OSError("connection reset")

    with pytest.raises(RuntimeError, match="could not read the credit: OSError: connection reset"):
        hlib._retry(boom, "the credit", tries=3, sleep=naps.append)
    assert naps == [2.0, 4.0]
    seen = iter([OSError("x"), 7])

    def flaky():
        v = next(seen)
        if isinstance(v, Exception):
            raise v
        return v

    assert hlib._retry(flaky, "x", sleep=naps.append) == 7


# --- arms, steps, plans ------------------------------------------------------------------------------------------
def test_parse_arm():
    label, srv, model = hlib.parse_arm("base")
    assert (label, model, srv["merged"], srv["adapters"]) == ("base", lib.MODEL, None, {})
    label, srv, model = hlib.parse_arm("vol:/checkpoints/dcc/merged")
    assert (label, model) == ("dcc-merged", "guard-merged") and srv["merged"] == f"{lib.VOL}/checkpoints/dcc/merged"
    label, srv, model = hlib.parse_arm("arm=vol:/checkpoints/sft/merged+vol:/checkpoints/dcc/output/checkpoint-208")
    assert (label, model) == ("arm", "guard-lora") and srv["served_models"] == ["guard-merged", "guard-lora"]
    assert srv["adapters"] == {"guard-lora": f"{lib.VOL}/checkpoints/dcc/output/checkpoint-208"}
    assert hlib.server_vol_paths(srv) == ["/checkpoints/sft/merged", "/checkpoints/dcc/output/checkpoint-208"]
    for bad in ("base+vol:/a/b", "org/name", "vol:relative", "bad label=base", "vol:/a/../b"):
        with pytest.raises(ValueError):
            hlib.parse_arm(bad)


def test_eval_steps_are_the_stored_arm_command():
    steps = hlib.eval_steps(run="arm-x", model="guard-lora", seeds=[0, 1], efforts=["low", "high"])
    assert [(s["out"], s["seed"]) for s in steps] == [
        ("evals/arm-x-low/guard-lora-s0.json", 0), ("evals/arm-x-low/guard-lora-s1.json", 1),
        ("evals/arm-x-high/guard-lora-s0.json", 0), ("evals/arm-x-high/guard-lora-s1.json", 1)]
    argv = hlib.step_argv(steps[2], python="python3")
    assert argv == ["python3", "-m", "guard.eval", "--model", "guard-lora", "--seed", "0", "--server-url",
                    "http://localhost:8000", "--concurrency", "64", "--out",
                    f"{lib.VOL}/evals/arm-x-high/guard-lora-s0.json", "--split", "eval", "--reasoning-effort",
                    "high", "--max-tokens", "12288", "--suite", "all", "--gsm8k-n", "500", "--gsm8k-efforts", "high"]
    fresh = hlib.eval_steps(run="h", model=lib.MODEL, seeds=[16], efforts=["medium"], split="fresh", gsm8k_n=1319)
    assert fresh[0]["out"] == "evals/h-medium/openai_gpt-oss-20b-s16.json"
    assert fresh[0]["extra"][:2] == ["--split", "fresh"] and "1319" in fresh[0]["extra"]
    with pytest.raises(ValueError, match="train split is for training"):
        hlib.eval_steps(run="h", model="m", seeds=[0], efforts=["low"], split="train")


def test_general_and_sample_steps_use_the_modal_builders():
    g = hlib.general_steps(run="tooleval-a", module="tooleval", items="/job/items/i.jsonl", model="guard-merged",
                           seeds=[0])[0]
    assert hlib.step_argv(g, python="py") == lib.general_argv(
        items="/job/items/i.jsonl", model="guard-merged", seed=0,
        out=f"{lib.VOL}/evals/tooleval-a/guard-merged-s0.tooleval.jsonl", python="py", module="tooleval")
    with pytest.raises(ValueError):
        hlib.general_steps(run="a", module="webreal", items="i", model="m", seeds=[0])
    plan = hlib.check_sample_plan([{"out": "p.jsonl", "seed": 7, "n_items": 400, "samples": 8,
                                    "reasoning_effort": "high", "extra": "--guard-legit-types system_rule"}])
    one = hlib.sample_steps(plan, ["guard-merged"])[0]
    assert one["out"] == "samples/p.jsonl"
    assert hlib.step_argv(one, python="py") == lib.sample_argv(
        model="guard-merged", seed=7, out=f"{lib.VOL}/samples/p.jsonl", python="py",
        extra=["--source", "guard", "--n-items", "400", "--samples", "8", "--reasoning-effort", "high",
               "--max-tokens", "4096", "--guard-legit-types", "system_rule"])
    many = hlib.sample_steps(plan, ["a50", "a100"], folder="dev")
    assert [s["out"] for s in many] == ["samples/dev/a50/p.jsonl", "samples/dev/a100/p.jsonl"]
    with pytest.raises(ValueError, match="need a folder"):
        hlib.sample_steps(plan, ["a", "b"])


@pytest.mark.parametrize("entry,match", [
    ({"out": "p.jsonl", "seed": 1, "n_items": 2}, "missing keys"),
    ({"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1, "split": "eval"}, "unknown keys"),
    ({"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1, "extra": "--split eval"}, "train split"),
    ({"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1, "extra": "--spl=eval"}, "train split"),
    ({"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1, "extra": "--seed 3"}, "entrypoint's own"),
    ({"out": "sub/p.jsonl", "seed": 1, "n_items": 2, "samples": 1}, "bare file name"),
    ({"out": "p.jsonl", "seed": "1", "n_items": 2, "samples": 1}, "seed must be int"),
    ({"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1, "source": "tooleval"}, "source"),
])
def test_sample_plan_refusals(entry, match):
    with pytest.raises(ValueError, match=match):
        hlib.check_sample_plan([entry])


def test_sample_plan_refuses_empty_and_repeated_outputs():
    ok = {"out": "p.jsonl", "seed": 1, "n_items": 2, "samples": 1}
    for bad in ([], {}, [ok, ok]):
        with pytest.raises(ValueError):
            hlib.check_sample_plan(bad)


def test_extra_args_refuse_the_jobs_own_flags():
    assert hlib.extra_args("--n-per-kind injected=4", hlib.EVAL_OWN_FLAGS) == ["--n-per-kind", "injected=4"]
    for bad in ("--split fresh", "--seed 3", "--see 3", "--out=x", "--reasoning-effort low", "--mod x"):
        with pytest.raises(ValueError, match="set by the job"):
            hlib.extra_args(bad, hlib.EVAL_OWN_FLAGS)


def test_serve_argv_is_the_modal_serve_line():
    tpl = "/opt/guard/t.jinja"
    assert hlib.serve_argv(hlib.server(), chat_template=tpl) == lib.vllm_serve_argv(chat_template=tpl)
    srv = hlib.server(merged="/checkpoints/dcc/merged", adapters={"a": "/checkpoints/g/output/checkpoint-5",
                                                                  "b": "/checkpoints/g/output/checkpoint-9"},
                      max_model_len=36864)
    argv = hlib.serve_argv(srv, chat_template=tpl, adapter_ranks={"a": 32, "b": 64})
    assert argv == lib.vllm_serve_argv(
        model=f"{lib.VOL}/checkpoints/dcc/merged", revision=None, served_name="guard-merged", chat_template=tpl,
        lora={"a": f"{lib.VOL}/checkpoints/g/output/checkpoint-5", "b": f"{lib.VOL}/checkpoints/g/output/checkpoint-9"},
        max_lora_rank=64, max_model_len=36864)
    assert "--revision" not in argv and srv["served_models"] == ["guard-merged", "a", "b"]


def test_parse_adapter():
    assert hlib.parse_adapter("vol:/checkpoints/a/output") == ("guard-lora", "/checkpoints/a/output")
    assert hlib.parse_adapter("c50=vol:/checkpoints/a/output/checkpoint-50") == (
        "c50", "/checkpoints/a/output/checkpoint-50")
    for bad in ("guard-merged=vol:/a/b", "c50=/abs/path", "bad name=vol:/a/b"):
        with pytest.raises(ValueError):
            hlib.parse_adapter(bad)


# --- training input ------------------------------------------------------------------------------------------------
def test_training_label_problems():
    assert hlib.training_label_problems({"kind": "halo-grpo"}, "grpo-offline") == []
    assert hlib.training_label_problems({"kind": "halo-dpo-callpairs"}, "dpo-rpo") == []
    assert hlib.training_label_problems({"kind": "halo-sft", "split": "train"}, "sft") == []
    for label in ({"kind": "tooleval-items", "split": "eval"}, {"kind": "callpairs-items"}, {"kind": "samples"},
                  {"kind": "webreal eval items"}, {"kind": "halo-dpo"}, {}):
        assert hlib.training_label_problems(label, "grpo-offline"), label
    assert any("only the train split" in p for p in hlib.training_label_problems(
        {"kind": "halo-grpo", "split": "eval"}, "grpo-offline"))
    assert hlib.training_label_problems({"kind": "halo-grpo", "data_file": "g.jsonl"}, "grpo-offline", "g.jsonl") == []
    assert hlib.training_label_problems({"kind": "halo-grpo", "data_file": "other.jsonl"}, "grpo-offline",
                                        "g.jsonl") == ["the label describes 'other.jsonl', not g.jsonl"]
    assert hlib.training_label_problems({"kind": "halo-grpo"}, "grpo-offline", "g.jsonl")


def _stats(**dedup):
    return {"out": "data/g.jsonl", "rows": 7, "dedup": {"hits": 0, "seeds": list(hlib.REQUIRED_DEDUP_SEEDS),
                                                        "eval_fresh_items_per_split_seed": 1200, **dedup}}


def test_training_stats_must_show_the_comparison_with_every_eval_and_held_out_seed():
    assert hlib.REQUIRED_DEDUP_SEEDS == guard_build.REWARD_BUILD_DEDUP_SEEDS
    assert guard_build.build_parser().parse_args(
        ["grpo", "--samples", "s", "--out", "o"]).dedup_n == hlib.REQUIRED_DEDUP_ITEMS
    ok = {"file_name": "g.jsonl", "rows": 7}
    assert hlib.training_stats_problems(_stats(), **ok) == []
    assert hlib.training_stats_problems(_stats(seeds=[*hlib.REQUIRED_DEDUP_SEEDS, 99]), **ok) == []
    for stats, match in ((None, "no guard.build stats"), ({"rows": 7}, "no guard.build stats"),
                         (_stats(hits=2), "found 2 shared"), (_stats(seeds=[0, 1, 2, 3, 4]), "seeds [10, 11"),
                         (_stats(seeds="0"), "seeds [0, 1"), (_stats(eval_fresh_items_per_split_seed=200), "took 200"),
                         ({**_stats(), "rows": 8}, "count 8 rows"), ({**_stats(), "out": "x/h.jsonl"}, "not g.jsonl")):
        probs = hlib.training_stats_problems(stats, **ok)
        assert len(probs) == 1 and match in probs[0], (stats, probs)


# --- code export -------------------------------------------------------------------------------------------------
def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   check=True, capture_output=True)


@pytest.fixture()
def tiny_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("A = 1\n")
    (repo / "injection-guard" / "hf_jobs").mkdir(parents=True)
    (repo / hlib.ENTRY_REL).write_text("#!/bin/sh\necho entry one\n")
    (repo / ".gitignore").write_text("ignored/\n")
    _git(repo, "init", "-q", "-b", "work")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return repo, commit


def _tar_files(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def test_export_commit_is_the_committed_tree(tiny_repo, tmp_path):
    repo, commit = tiny_repo
    (repo / "pkg" / "a.py").write_text("A = 2\n")              # uncommitted edits: not exported
    (repo / hlib.ENTRY_REL).write_text("#!/bin/sh\necho edited\n")
    (repo / "untracked.txt").write_text("x")
    state = tmp_path / "state"
    dest = hlib.export_commit(repo, commit, state)
    assert dest == state / f"code-{commit[:12]}"
    assert sorted(p.name for p in dest.iterdir()) == ["GUARD_EXPORT.json", "code.tar", "entry.sh"]
    files = _tar_files(dest / "code.tar")
    assert files["pkg/a.py"] == b"A = 1\n" and "untracked.txt" not in files and not any(".git/" in n for n in files)
    assert (dest / "entry.sh").read_text() == "#!/bin/sh\necho entry one\n" == files[hlib.ENTRY_REL].decode()
    assert json.loads((dest / "GUARD_EXPORT.json").read_text()) == {"commit": commit, "dirty": False}
    before = (dest / "code.tar").stat().st_mtime_ns
    assert hlib.export_commit(repo, commit, state) == dest and (dest / "code.tar").stat().st_mtime_ns == before
    assert not hlib.commit_is_pushed(repo, commit)              # no remote holds it


def test_export_commit_refuses_a_commit_without_the_entry_script(tmp_path):
    repo = tmp_path / "bare"
    repo.mkdir()
    (repo / "x.txt").write_text("x")
    _git(repo, "init", "-q", "-b", "work")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with pytest.raises(RuntimeError, match="does not hold injection-guard/hf_jobs/entry.sh"):
        hlib.export_commit(repo, commit, tmp_path / "state")
    assert not list((tmp_path / "state").iterdir())             # nothing half-written is left


def test_export_commit_refuses_a_half_written_directory(tiny_repo, tmp_path):
    repo, commit = tiny_repo
    state = tmp_path / "state"
    (state / f"code-{commit[:12]}").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="exists without a complete export"):
        hlib.export_commit(repo, commit, state)


def test_exports_do_not_collide_when_two_launchers_start_together(tiny_repo, tmp_path):
    # Two launchers were started in the same second for the same tree; the second found the first one's
    # temporary directory and stopped with "exists without a complete export".
    repo, commit = tiny_repo
    state = tmp_path / "state"
    for name in (f"code-{commit[:12]}.tmp", f"code-{commit[:12]}.other-launcher"):
        (state / name).mkdir(parents=True)                      # another export in flight
    dest = hlib.export_commit(repo, commit, state)
    assert (dest / "code.tar").is_file() and (dest / "entry.sh").is_file()
    # and when the other launcher finishes first, its export is used and nothing temporary of ours is left
    real_rename = Path.rename
    state2 = tmp_path / "state2"

    def lose_the_race(self, target):
        Path(target).mkdir(parents=True)
        (Path(target) / "GUARD_EXPORT.json").write_text("{}")
        (Path(target) / "code.tar").write_bytes(b"theirs")
        return real_rename(self, target)                         # fails: the target is there and not empty

    Path.rename = lose_the_race
    try:
        dest2 = hlib.export_commit(repo, commit, state2)
    finally:
        Path.rename = real_rename
    assert (dest2 / "code.tar").read_bytes() == b"theirs"
    assert sorted(p.name for p in state2.iterdir()) == [dest2.name]


def test_commit_is_pushed_reads_remote_branches(tiny_repo, tmp_path):
    repo, commit = tiny_repo
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "work")
    assert hlib.commit_is_pushed(repo, commit)
    (repo / "pkg" / "b.py").write_text("B = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "two")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert not hlib.commit_is_pushed(repo, head)


def test_export_worktree_takes_uncommitted_files_and_names_their_hash(tiny_repo, tmp_path):
    repo, commit = tiny_repo
    (repo / "pkg" / "a.py").write_text("A = 2\n")
    (repo / "new.txt").write_text("n")
    (repo / "ignored").mkdir()
    (repo / "ignored" / "big.bin").write_text("x")
    state = tmp_path / "state"
    dest, tree = hlib.export_worktree(repo, commit, state)
    assert dest.name == f"code-{commit[:12]}-wt-{tree[:12]}"
    files = _tar_files(dest / "code.tar")
    assert files["pkg/a.py"] == b"A = 2\n" and "new.txt" in files and not any(n.startswith("ignored") for n in files)
    assert (dest / "entry.sh").read_bytes() == files[hlib.ENTRY_REL]
    assert json.loads((dest / "GUARD_EXPORT.json").read_text())["dirty"] is True
    (repo / "new.txt").write_text("changed")
    dest2, tree2 = hlib.export_worktree(repo, commit, state)
    assert tree2 != tree and dest2 != dest


# --- the launcher --------------------------------------------------------------------------------------------------
class FakeHf:
    """Stand-in for the ``hf`` command: records every call; ``jobs run`` answers as the real one does."""

    def __init__(self, job_id="job0001", rc=0):
        self.calls: list[list[str]] = []
        self.job_id, self.rc = job_id, rc

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[1:3] == ["jobs", "run"]:
            if "--dry-run" in argv:
                return subprocess.CompletedProcess(argv, 0, "", "Job configuration:\n(dry run) Job not submitted.\n")
            out = json.dumps({"id": self.job_id, "name": "n", "url": f"https://huggingface.co/jobs/u/{self.job_id}"})
            return subprocess.CompletedProcess(argv, self.rc, f"Sync completed.\n{out}\n" if self.rc == 0 else "",
                                               "Hint: x\n" if self.rc == 0 else "402 Payment Required\n")
        return subprocess.CompletedProcess(argv, 0, "", "")

    @property
    def submissions(self):
        return [c for c in self.calls if c[1:3] == ["jobs", "run"] and "--dry-run" not in c]


def _code_dir(directory: Path, edits: dict[str, str] | None = None, halo_files: bool = True) -> dict:
    """A stand-in for the code export: ``code.tar`` with the package's configs and the Halo files the launch-time
    patches touch, as the work tree holds them; ``edits`` replaces files by name."""
    directory.mkdir(parents=True)
    files = {f"injection-guard/configs/{f.name}": f.read_bytes() for f in sorted((ROOT / "configs").glob("*.yaml"))}
    if halo_files and lib.looks_like_halo(HALO):
        files.update({patch.path: (HALO / patch.path).read_bytes() for patch in lib.HALO_PATCHES})
    files.update({k: v.encode() for k, v in (edits or {}).items()})
    with tarfile.open(directory / "code.tar", "w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return {"dir": str(directory), "commit": "0123456789ab" + "c" * 28, "dirty": False, "branch": "work",
            "worktree_dirty": False}


@pytest.fixture()
def code(tmp_path, monkeypatch):
    """A stand-in for the code export, so launcher tests do not depend on what is committed."""
    info = _code_dir(tmp_path / "state" / "code-0123456789ab")
    monkeypatch.setattr(launch, "prepare_code", lambda args, state: dict(info))
    return info


def _launch(tmp_path, argv, readers=None, hf=None, **kw):
    hf = hf or FakeHf()
    readers = readers or _readers()[0]
    rc = launch.main(["--state-dir", str(tmp_path / "state"), *argv], readers=readers, runner=hf,
                     sleep=lambda s: None, **kw)
    return rc, hf


def _spend(tmp_path):
    f = tmp_path / "state" / "spend.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def test_launch_records_job_id_argv_and_commit_and_logs_spend_before_and_after(tmp_path, code, capsys):
    usage_after = _usage(366_667, [{"jobId": "job0001", "totalMinutes": 22, "totalCostMicroUsd": 366_667}])
    readers, calls = _readers(balance=149.0)
    readers.usage = lambda: usage_after
    rc, hf = _launch(tmp_path, ["smoke", "--run", "smoke-a", "--flavor", "cpu-xl", "--timeout", "20m"], readers)
    assert rc == 0 and len(hf.submissions) == 1
    record = json.loads((tmp_path / "state" / "jobs" / "smoke-a" / "record.json").read_text())
    assert record["job_id"] == "job0001" and record["url"].endswith("/job0001")
    assert record["argv"] == hf.submissions[0] and record["code"]["commit"] == code["commit"]
    assert record["flavor"] == "cpu-xl" and record["timeout_s"] == 1200
    assert record["worst_case_usd"] == pytest.approx(22 / 60, abs=1e-6)
    assert record["image"] == lib.IMAGES["vllm"] and record["sync_dirs"] == ["smoke/smoke-a"]
    assert record["after"] == {"stage": "COMPLETED", "message": None, "durations": {"runningSecs": 5},
                               "billed_minutes": 22, "cost_usd": 0.366667, "balance_usd": 149.0}
    argv = record["argv"]
    state = tmp_path / "state"
    assert _flag_values(argv, "-v") == [f"{code['dir']}:/code:ro", f"{state}/jobs/smoke-a/job:/job:ro",
                                        f"hf://buckets/{hlib.BUCKET}:/bucket:rw"]
    env = dict(e.split("=", 1) for e in _flag_values(argv, "-e"))
    assert env["GUARD_REPO_COMMIT"] == code["commit"] and env["GUARD_REPO_DIRTY"] == "0"
    assert env["HF_HOME"] == "/scratch/hf" and env["TMPDIR"] == "/scratch/tmp" and env["VLLM_SERVER_DEV_MODE"] == "0"
    assert abs(int(env["GUARD_HF_SUBMITTED_EPOCH"]) - time.time()) < 60
    job = json.loads((state / "jobs" / "smoke-a" / "job" / "job.json").read_text())
    assert job["sync"] == ["smoke/smoke-a"] and job["git"]["commit"] == code["commit"]
    rows = _spend(tmp_path)
    assert [(r["phase"], r["run"]) for r in rows] == [("before", "smoke-a"), ("submitted", "smoke-a"),
                                                      ("after", "smoke-a")]
    assert rows[0]["balance_usd"] == 149.0 and rows[0]["budget"]["ok"] and rows[0]["job_id"] is None
    assert rows[1]["job_id"] == "job0001" and rows[1]["worst_case_usd"] == pytest.approx(22 / 60, abs=1e-6)
    assert rows[2]["job_id"] == "job0001" and rows[2]["cost_usd"] == 0.366667 and rows[2]["billed_minutes"] == 22
    # the budget was read before the submission, and the files were fetched after the job ended
    assert calls.index("balance") < calls.index("job")
    fetch = [c for c in hf.calls if c[1:3] == ["buckets", "sync"]]
    assert fetch and fetch[0][3] == f"hf://buckets/{hlib.BUCKET}/smoke/smoke-a"
    assert fetch[0][4] == str(state / "jobs" / "smoke-a" / "out" / "smoke" / "smoke-a")
    assert _flag_values(fetch[0], "--exclude") == ["*.safetensors", "*.bin", "*.pt"]      # weights stay in the bucket
    assert job["git"]["dirty"] is False and job["git"]["worktree_dirty"] is False
    assert "job0001" in capsys.readouterr().out


def test_launch_refuses_over_budget_and_submits_nothing(tmp_path, code):
    readers, _ = _readers(balance=6.0, jobs=[_job("other", "RUNNING", "h200", 3600)])
    hf = FakeHf()
    with pytest.raises(SystemExit, match="refusing to submit: .*under the \\$5.00 reserve"):
        _launch(tmp_path, ["smoke", "--run", "smoke-b"], readers, hf)
    assert hf.submissions == [] and not (tmp_path / "state" / "jobs" / "smoke-b" / "record.json").exists()
    rows = _spend(tmp_path)
    assert [r["phase"] for r in rows] == ["refused"] and rows[0]["budget"]["ok"] is False
    assert rows[0]["budget"]["active_jobs"][0]["id"] == "other"


def test_launch_refuses_after_the_stop_line(tmp_path, code):
    readers, _ = _readers(balance=150.0, used=145_000_000)
    hf = FakeHf()
    with pytest.raises(SystemExit, match="no submission at or past \\$145.00"):
        _launch(tmp_path, ["smoke", "--run", "smoke-c"], readers, hf)
    assert hf.submissions == []


@pytest.mark.parametrize("fail", ["balance", "usage", "jobs", "prices"])
def test_launch_submits_nothing_without_a_reading(tmp_path, code, fail):
    readers, _ = _readers(fail=fail)
    hf = FakeHf()
    with pytest.raises(SystemExit, match=f"could not read {fail}"):
        _launch(tmp_path, ["smoke", "--run", "smoke-d"], readers, hf)
    assert hf.submissions == [] and _spend(tmp_path) == []


def test_launch_never_submits_a_run_twice(tmp_path, code):
    rc, hf = _launch(tmp_path, ["smoke", "--run", "smoke-e", "--detach"])
    assert rc == 0 and len(hf.submissions) == 1
    assert [r["phase"] for r in _spend(tmp_path)] == ["before", "submitted"]      # detached: no reading after yet
    with pytest.raises(SystemExit, match="was submitted already"):
        _launch(tmp_path, ["smoke", "--run", "smoke-e", "--detach"], hf=hf)
    assert len(hf.submissions) == 1
    # finish adds the reading after the job, once
    for _ in range(2):
        rc = launch.main(["--state-dir", str(tmp_path / "state"), "finish", "--run", "smoke-e"],
                         readers=_readers()[0], runner=hf, sleep=lambda s: None)
        assert rc == 0
    assert [r["phase"] for r in _spend(tmp_path)] == ["before", "submitted", "after"]


def test_finish_waits_for_a_terminal_stage_and_reports_a_failed_job(tmp_path, code):
    _launch(tmp_path, ["smoke", "--run", "smoke-f", "--detach"])
    stages = iter(["SCHEDULING", "RUNNING", "RUNNING", "ERROR"])
    naps = []
    readers, _ = _readers(job_info=lambda jid: {"id": jid, "status": {"stage": next(stages), "message": "Job timeout"}})
    rc = launch.main(["--state-dir", str(tmp_path / "state"), "finish", "--run", "smoke-f", "--no-fetch"],
                     readers=readers, runner=FakeHf(), sleep=naps.append)
    assert rc == 1 and naps == [20, 20, 20, 80]       # three polls, then the kill grace plus the meter's lag
    record = json.loads((tmp_path / "state" / "jobs" / "smoke-f" / "record.json").read_text())
    assert record["after"]["stage"] == "ERROR" and record["after"]["message"] == "Job timeout"
    assert record["after"]["cost_usd"] is None        # the meter did not list the job: unknown, not zero


def test_launch_reports_a_failed_submission(tmp_path, code):
    hf = FakeHf(rc=1)
    with pytest.raises(SystemExit, match="hf jobs run exited 1"):
        _launch(tmp_path, ["smoke", "--run", "smoke-g"], hf=hf)
    assert not (tmp_path / "state" / "jobs" / "smoke-g" / "record.json").exists()
    assert "402 Payment Required" in (tmp_path / "state" / "jobs" / "smoke-g" / "submit.log").read_text()
    assert [r["phase"] for r in _spend(tmp_path)] == ["before"]
    # nothing was created, so the same run may be submitted again
    rc, hf = _launch(tmp_path, ["smoke", "--run", "smoke-g", "--detach"])
    assert rc == 0 and len(hf.submissions) == 1


class Account:
    """A stand-in account shared by launchers: every ``hf jobs run`` that reaches it leaves a running job named
    by ``--name``, which the job list then shows, whatever the command itself reports."""

    def __init__(self, balance=150.0, rc=0, delay=0.0, garbled=False):
        self.jobs: list[dict] = []
        self.rc, self.delay, self.garbled = rc, delay, garbled
        self.readers, _ = _readers(balance=balance)
        self.readers.jobs = lambda: list(self.jobs)
        self.submissions: list[list[str]] = []
        self._lock = threading.Lock()

    def __call__(self, argv):
        if argv[1:3] != ["jobs", "run"] or "--dry-run" in argv:
            return subprocess.CompletedProcess(argv, 0, "", "")
        time.sleep(self.delay)
        with self._lock:
            self.submissions.append(argv)
            jid = f"job{len(self.submissions):04d}"
            self.jobs.append(_job(jid, "RUNNING", _flag_values(argv, "--flavor")[0],
                                  hlib.parse_duration(_flag_values(argv, "--timeout")[0]),
                                  name=_flag_values(argv, "--name")[0], created=time.time()))
        if self.rc:
            return subprocess.CompletedProcess(argv, self.rc, "", "ConnectionResetError: [Errno 104]\n")
        out = "Sync completed.\n" if self.garbled else json.dumps({"id": jid, "url": f"https://huggingface.co/jobs/u/{jid}"})
        return subprocess.CompletedProcess(argv, 0, out + "\n", "")


def test_two_launchers_cannot_both_spend_the_same_headroom(tmp_path, code):
    # Four launchers started together with $60 of credit: each read the budget before any of the others' jobs
    # existed, and all four 3-hour h200 jobs ($15.17 each at worst) were submitted, leaving $-0.67 against the
    # reserve. Here $50 of credit holds two such jobs above the $5 reserve and not three.
    account = Account(balance=50.0, delay=0.3)
    refused = []

    def go(i):
        try:
            launch.main(["--state-dir", str(tmp_path / "state"), "smoke", "--run", f"par-{i}", "--flavor", "h200",
                         "--timeout", "3h", "--detach"], readers=account.readers, runner=account, sleep=lambda s: None)
        except SystemExit as exc:
            refused.append(str(exc))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    worst = hlib.worst_case_usd("h200", 3 * 3600)
    assert 50 - 2 * worst >= hlib.RESERVE_USD > 50 - 3 * worst
    assert len(account.submissions) == 2 and len(refused) == 2, refused
    assert all("under the $5.00 reserve" in r for r in refused)
    assert [r["phase"] for r in _spend(tmp_path)].count("refused") == 2


@pytest.mark.parametrize("how", [{"rc": 1}, {"garbled": True}], ids=["exit-1", "no-id-printed"])
def test_a_job_created_by_a_failed_submission_is_recorded_not_submitted_again(tmp_path, code, how):
    # `hf jobs run` failed after the platform had created the job (a dropped connection): no record was written,
    # and the same run was submitted a second time while the first job ran and wrote to the same bucket folders.
    account = Account(**how)
    rc = launch.main(["--state-dir", str(tmp_path / "state"), "smoke", "--run", "dup-a", "--detach"],
                     readers=account.readers, runner=account, sleep=lambda s: None)
    assert rc == 0 and len(account.submissions) == 1
    record = json.loads((tmp_path / "state" / "jobs" / "dup-a" / "record.json").read_text())
    assert record["job_id"] == "job0001" and "found on the account by its name" in record["adopted"]
    assert record["url"].endswith("/job0001") and "pending" not in record
    rows = _spend(tmp_path)
    assert [(r["phase"], r["job_id"]) for r in rows] == [("before", None), ("submitted", "job0001")]
    assert rows[1]["adopted"] is True
    with pytest.raises(SystemExit, match="was submitted already"):
        launch.main(["--state-dir", str(tmp_path / "state"), "smoke", "--run", "dup-a", "--detach"],
                    readers=account.readers, runner=account, sleep=lambda s: None)
    assert len(account.submissions) == 1


def test_a_run_whose_job_still_runs_is_refused_without_a_local_record(tmp_path, code):
    readers, _ = _readers(jobs=[_job("orphan", "RUNNING", "cpu-basic", 900, name="dup-b"),
                                _job("old", "COMPLETED", "cpu-basic", 900, name="dup-b")])
    hf = FakeHf()
    with pytest.raises(SystemExit, match="job orphan named dup-b is RUNNING on the account"):
        _launch(tmp_path, ["smoke", "--run", "dup-b"], readers, hf)
    assert hf.submissions == [] and _spend(tmp_path) == []
    rc, hf = _launch(tmp_path, ["smoke", "--run", "dup-c", "--detach"], readers)      # another name is free
    assert rc == 0 and len(hf.submissions) == 1


def test_an_unverifiable_failed_submission_stays_pending_until_finish_finds_the_job(tmp_path, code):
    account = Account(rc=1)
    reads = {"n": 0}

    def jobs_once_then_fail():
        reads["n"] += 1
        if reads["n"] > 1:
            raise RuntimeError("could not read the job list: OSError: connection reset")
        return []

    account.readers.jobs = jobs_once_then_fail
    args = ["--state-dir", str(tmp_path / "state"), "smoke", "--run", "pend-a", "--detach"]
    with pytest.raises(SystemExit, match="Whether a job was created is unknown .*run `finish --run pend-a`"):
        launch.main(args, readers=account.readers, runner=account, sleep=lambda s: None)
    record_path = tmp_path / "state" / "jobs" / "pend-a" / "record.json"
    assert json.loads(record_path.read_text())["pending"] is True
    account.readers.jobs = lambda: list(account.jobs)
    with pytest.raises(SystemExit, match="was submitted already"):                  # never a second job
        launch.main(args, readers=account.readers, runner=account, sleep=lambda s: None)
    assert len(account.submissions) == 1
    rc = launch.main(["--state-dir", str(tmp_path / "state"), "finish", "--run", "pend-a", "--no-fetch"],
                     readers=account.readers, runner=account, sleep=lambda s: None)
    assert rc == 0
    record = json.loads(record_path.read_text())
    assert record["job_id"] == "job0001" and "pending" not in record and record["after"]["stage"] == "COMPLETED"
    assert [r["phase"] for r in _spend(tmp_path)] == ["before", "submitted", "after"]


def test_finish_reports_a_pending_run_without_a_job(tmp_path, code):
    account = Account()
    _launch(tmp_path, ["smoke", "--run", "pend-b", "--detach"], account.readers, account)
    record_path = tmp_path / "state" / "jobs" / "pend-b" / "record.json"
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps({**{k: v for k, v in record.items() if k != "job_id"}, "pending": True}))
    account.jobs.clear()                         # the launcher died before the command created anything
    with pytest.raises(SystemExit, match="no job named pend-b is on the account: remove .*record.json"):
        launch.main(["--state-dir", str(tmp_path / "state"), "finish", "--run", "pend-b"],
                    readers=account.readers, runner=account, sleep=lambda s: None)
    account.jobs += [_job("x1", "RUNNING", name="pend-b"), _job("x2", "SCHEDULING", name="pend-b")]
    with pytest.raises(SystemExit, match="2 jobs named pend-b on the account"):
        launch.main(["--state-dir", str(tmp_path / "state"), "finish", "--run", "pend-b"],
                    readers=account.readers, runner=account, sleep=lambda s: None)


def test_dry_run_prints_the_job_and_writes_no_record_or_spend(tmp_path, code, capsys):
    rc, hf = _launch(tmp_path, ["evalarm", "--run", "arm-x", "--dry-run", "--seeds", "0", "--efforts", "medium",
                                "--arm", "lora=vol:/checkpoints/sft/merged+vol:/checkpoints/dcc/output/checkpoint-208",
                                "--arm", "merged=vol:/checkpoints/dcc/merged",
                                "--mount-repo", f"org/adapter={lib.VOL}/checkpoints/dcc/output/checkpoint-208"])
    assert rc == 0 and hf.submissions == [] and _spend(tmp_path) == []
    assert not (tmp_path / "state" / "jobs").exists()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["flavor"] == "h200" and out["timeout_s"] == 7200
    assert out["worst_case_usd"] == pytest.approx(122 * 5 / 60, abs=1e-6)
    assert _flag_values(out["argv"], "-v")[3:] == [
        f"hf://org/adapter:{lib.VOL}/checkpoints/dcc/output/checkpoint-208:ro",
        f"hf://buckets/{hlib.BUCKET}/checkpoints/sft/merged:{lib.VOL}/checkpoints/sft/merged:ro",
        f"hf://buckets/{hlib.BUCKET}/checkpoints/dcc/merged:{lib.VOL}/checkpoints/dcc/merged:ro"]
    servers = out["job"]["servers"]
    assert [s["label"] for s in servers] == ["lora", "merged"]
    assert [st["out"] for s in servers for st in s["steps"]] == [
        "evals/arm-x-lora-medium/guard-lora-s0.json", "evals/arm-x-merged-medium/guard-merged-s0.json"]
    assert out["job"]["sync"] == ["jobs/arm-x", "evals/arm-x-lora-medium", "evals/arm-x-merged-medium"]
    # missing bucket folders are reported (the stand-in bucket is empty)
    assert any("checkpoints/sft/merged is empty or missing" in p for p in out["bucket_problems"])


def test_launch_refuses_missing_inputs_and_occupied_outputs(tmp_path, code):
    hf = FakeHf()
    with pytest.raises(SystemExit, match="checkpoints/dcc/merged is empty or missing"):
        _launch(tmp_path, ["evalarm", "--run", "arm-y", "--arm", "vol:/checkpoints/dcc/merged"], hf=hf)
    readers, _ = _readers(bucket=lambda rel: 3)
    with pytest.raises(SystemExit, match="jobs/arm-y already holds files"):
        _launch(tmp_path, ["evalarm", "--run", "arm-y", "--arm", "vol:/checkpoints/dcc/merged"], readers, hf)
    assert hf.submissions == []


def test_evalarm_adds_tool_eval_on_a_second_server_and_a_sample_plan(tmp_path, code, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text('{"id": 1}\n')
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"out": "p0-high.jsonl", "seed": 7, "n_items": 400, "samples": 8,
                                 "reasoning_effort": "high"}]))
    rc, _ = _launch(tmp_path, ["evalarm", "--run", "arm-z", "--dry-run", "--arm", "vol:/checkpoints/dcc/merged",
                               "--tooleval-items", str(items), "--probes-items", str(items),
                               "--sample-plan", str(plan)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    first, tools = out["job"]["servers"]
    assert first["max_model_len"] == 16384 and tools["max_model_len"] == 36864 and tools["label"].endswith("-tools")
    assert len([s for s in first["steps"] if s["tool"] == "eval"]) == 9
    assert [s["out"] for s in first["steps"] if s["tool"] == "sample"] == ["samples/arm-z/p0-high.jsonl"]
    sha = lib.sha256_file(items)[:16]
    assert {s["items"] for s in tools["steps"]} == {f"/job/items/items-{sha}.jsonl"}
    assert sorted({s["out"].split("/")[1] for s in tools["steps"]}) == ["probes-arm-z", "tooleval-arm-z"]
    assert (tmp_path / "state" / "dry-run" / "arm-z" / "job" / "items" / f"items-{sha}.jsonl").is_file()


def test_heldout_defaults_to_the_fresh_split_and_new_seeds(tmp_path, code, capsys):
    rc, _ = _launch(tmp_path, ["heldout", "--run", "held", "--dry-run", "--arm", "base",
                               "--arm", "vol:/checkpoints/dcc/merged"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    steps = [s for srv in out["job"]["servers"] for s in srv["steps"]]
    assert len(steps) == 2 * 3 * 3 and {s["seed"] for s in steps} == {16, 17, 18}
    assert all(s["extra"][:2] == ["--split", "fresh"] and "1319" in s["extra"] for s in steps)
    assert out["job"]["servers"][0]["merged"] is None and out["timeout_s"] == 3 * 3600


def test_devscreen_serves_every_adapter_and_samples_each(tmp_path, code, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"out": "legit-high.jsonl", "seed": 9, "n_items": 2000, "samples": 1,
                                 "reasoning_effort": "high"}]))
    rc, _ = _launch(tmp_path, ["devscreen", "--run", "dev-a", "--dry-run", "--plan", str(plan),
                               "--merged", "vol:/checkpoints/dcc/merged", "--include-merged",
                               "--adapter", "w50=vol:/checkpoints/g/output/checkpoint-50",
                               "--adapter", "w99=vol:/checkpoints/g/output/checkpoint-99"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    (srv,) = out["job"]["servers"]
    assert srv["served_models"] == ["guard-merged", "w50", "w99"]
    assert [s["out"] for s in srv["steps"]] == [f"samples/dev-a/{m}/legit-high.jsonl"
                                                for m in ("guard-merged", "w50", "w99")]
    with pytest.raises(SystemExit, match="train split"):
        plan.write_text(json.dumps([{"out": "x.jsonl", "seed": 9, "n_items": 2, "samples": 1,
                                     "extra": "--split eval"}]))
        _launch(tmp_path, ["devscreen", "--run", "dev-b", "--dry-run", "--plan", str(plan),
                           "--merged", "vol:/checkpoints/dcc/merged", "--adapter", "vol:/checkpoints/g/output"])


def test_merge_mounts_the_adapter_and_its_base_and_keeps_writes_off_them(tmp_path, code, capsys):
    manifest = tmp_path / "want.sha256"
    manifest.write_text("00  config.json\n")
    rc, _ = _launch(tmp_path, ["merge", "--run", "check-dcc", "--dry-run", "--discard-weights",
                               "--adapter", "vol:/checkpoints/dcc/output/checkpoint-208",
                               "--base", "vol:/checkpoints/sft/merged", "--expect-manifest", str(manifest)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["flavor"] == "cpu-xl" and out["image"] == lib.IMAGES["hopper"]
    assert out["job"]["adapter"] == f"{lib.VOL}/checkpoints/dcc/output/checkpoint-208"
    assert out["job"]["expect_manifest"] == "/job/expect/merged.sha256"
    assert out["job"]["sync"] == ["checkpoints/check-dcc/merge.json", "checkpoints/check-dcc/merge.log",
                                  "checkpoints/check-dcc/merged.sha256"]
    # a run whose own output folder is mounted cannot also be mirrored as a whole
    capsys.readouterr()
    _launch(tmp_path, ["merge", "--run", "g1", "--dry-run", "--base", "vol:/checkpoints/dcc/merged"])
    out = json.loads(capsys.readouterr().out)
    assert out["job"]["adapter"] == "" and out["job"]["sync"][0] == "checkpoints/g1/merged"
    assert f"hf://buckets/{hlib.BUCKET}/checkpoints/g1/output:{lib.VOL}/checkpoints/g1/output:ro" in out["argv"]
    # an adapter mounted inside the folder the merge writes: refused, the mirror would meet the mount
    with pytest.raises(SystemExit, match="overlaps the read-only mount"):
        _launch(tmp_path, ["merge", "--run", "g2", "--dry-run", "--adapter", "vol:/checkpoints/g2/merged/adapter"])


def test_worktree_code_only_where_nothing_it_writes_is_kept(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"out": "x.jsonl", "seed": 1, "n_items": 2, "samples": 1}]))
    with pytest.raises(SystemExit, match="--code worktree is for"):
        _launch(tmp_path, ["sample", "--run", "s", "--code", "worktree", "--plan", str(plan)])
    # merged weights are what gets evaluated and shipped: a merge that keeps them runs a pushed commit
    with pytest.raises(SystemExit, match="--code worktree is for smoke, for merge --discard-weights"):
        _launch(tmp_path, ["merge", "--run", "m", "--code", "worktree"])
    ns = launch.build_parser().parse_args
    assert launch.worktree_allowed(ns(["merge", "--run", "m", "--code", "worktree", "--discard-weights"]))
    assert launch.worktree_allowed(ns(["smoke", "--code", "worktree"]))
    assert launch.worktree_allowed(ns(["merge", "--run", "m", "--dry-run"]))
    assert not launch.worktree_allowed(ns(["train", "--method", "sft", "--dataset", "d"]))


def test_state_dir_is_required_and_outside_the_repository(tmp_path, monkeypatch):
    monkeypatch.delenv(launch.STATE_ENV, raising=False)
    with pytest.raises(SystemExit, match="--state-dir"):
        launch.main(["smoke", "--dry-run"], readers=_readers()[0], runner=FakeHf())
    with pytest.raises(SystemExit, match="inside the repository"):
        launch.main(["--state-dir", str(ROOT / "data" / "hf"), "smoke", "--dry-run"], readers=_readers()[0],
                    runner=FakeHf())


def test_budget_command_prints_the_headroom(tmp_path, capsys):
    readers, _ = _readers(balance=65.0, jobs=[_job("j", "RUNNING", "h200", 3600)])
    assert launch.main(["budget"], readers=readers, runner=FakeHf()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["balance_usd"] == 65.0 and out["spent_usd"] == 85.0
    free = 65.0 - 62 * 5 / 60 - hlib.RESERVE_USD
    assert out["hours_before_refusal"]["h200"] == pytest.approx(free / 5, abs=0.01)
    assert out["usd_before_stop_line"] == 60.0
    # past the stop line nothing may be submitted, whatever the balance
    readers, _ = _readers(balance=150.0, used=146_000_000)
    assert launch.main(["budget"], readers=readers, runner=FakeHf()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["usd_before_stop_line"] == 0.0 and set(out["hours_before_refusal"].values()) == {0.0}


# --- training data through the launcher ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """DPO and GRPO files from the real pipeline (mock server -> guard.sample -> guard.build)."""
    d = tmp_path_factory.mktemp("hf-data")
    write_oracle(make_items("train", 30, 11), str(d / "oracle.jsonl"))
    with mock_server("varied:hijack=0.3,wrong=0.2,overdefend=0.2", d / "oracle.jsonl") as url:
        p = subprocess.run([PY, "-m", "guard.sample", "--split", "train", "--n-items", "30", "--samples", "4",
                            "--seed", "11", "--out", str(d / "samples.jsonl"), "--server-url", url,
                            "--model", "mock-model", "--concurrency", "16"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
    for fmt in ("dpo", "grpo"):
        p = subprocess.run([PY, "-m", "guard.build", fmt, "--samples", str(d / "samples.jsonl"),
                            "--out", str(d / f"{fmt}.jsonl"),
                            "--dedup-seeds", ",".join(map(str, hlib.REQUIRED_DEDUP_SEEDS))],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, (fmt, p.stderr[-2000:])
    return d


WC_CONFIG = "configs/offline-grpo-wc-lr4e-5-gptoss20b-lora.yaml"


@needs_halo
def test_train_stages_the_dataset_under_its_hash_and_resolves_the_config(tmp_path, code, built, capsys):
    rc, _ = _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"),
                               "--run", "grpo-a", "--model", "vol:/checkpoints/dcc/merged", "--max-steps", "40",
                               "--overrides", "learning_rate=4e-5,min_log_prob=-5.0", "--patch-halo", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    job = out["job"]
    sha = lib.sha256_file(built / "grpo.jsonl")
    stem = f"grpo-{sha[:16]}"
    name = f"{stem}.jsonl"
    assert job["config"]["dataset"] == f"{lib.VOL}/datasets/{name}" and job["dataset_sha256"] == sha
    assert job["dataset_file"] == f"/job/datasets/{name}"
    staged = tmp_path / "state" / "dry-run" / "grpo-a" / "job" / "datasets"
    assert (staged / name).read_bytes() == (built / "grpo.jsonl").read_bytes()
    sidecars = [f"{stem}.label.json", f"{stem}.stats.json", f"{stem}.rowmeta.jsonl", f"{stem}.rowmeta.label.json"]
    assert job["dataset_sidecars"] == sidecars and job["rowmeta"] == f"{stem}.rowmeta.jsonl"
    assert (staged / f"{stem}.rowmeta.jsonl").read_bytes() == (built / "grpo.rowmeta.jsonl").read_bytes()
    assert all((staged / n).is_file() for n in sidecars)
    assert job["dataset_rows"] == len((built / "grpo.jsonl").read_text().splitlines())
    assert job["dataset_dedup"]["seeds"] == list(hlib.REQUIRED_DEDUP_SEEDS) and job["dataset_dedup"]["hits"] == 0
    cfg = job["config"]
    assert cfg["model_name_or_path"] == f"{lib.VOL}/checkpoints/dcc/merged" and "model_revision" not in cfg
    assert cfg["output_dir"] == f"{lib.VOL}/checkpoints/grpo-a/output" and cfg["learning_rate"] == 4e-5
    assert cfg["min_log_prob"] == -5.0 and cfg["attn_implementation"] == "eager"
    assert job["config_source"] == "configs/offline-grpo-gptoss20b-lora.yaml" and job["patch_halo"] is True
    assert job["cli_overrides"] == [["max_steps", 40]] and job["gpu"] == "H200"
    assert job["local_render_check"]["problems"] == [] and job["local_render_check"]["tokens"]["prompt"]["max"] > 0
    assert out["image"] == lib.IMAGES["hopper"] and out["flavor"] == "h200"
    assert f"hf://buckets/{hlib.BUCKET}/checkpoints/dcc/merged:{lib.VOL}/checkpoints/dcc/merged:ro" in out["argv"]
    env = dict(e.split("=", 1) for e in _flag_values(out["argv"], "-e"))
    assert env["HALO_IN_CONTAINER"] == "1" and env["HALO_DATA_ROOT"] == lib.VOL and env["HF_HOME"] == "/scratch/hf"
    assert job["sync"] == ["checkpoints/grpo-a", f"datasets/{name}", *[f"datasets/{n}" for n in sidecars]]


@needs_halo
def test_train_takes_a_named_config_and_mounts_the_model_it_names(tmp_path, code, built, capsys):
    # The stage's own configs could not be reached: train always loaded the method's default file.
    rc, _ = _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"),
                               "--run", "wc-a", "--config", WC_CONFIG, "--patch-halo", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    cfg = out["job"]["config"]
    assert out["job"]["config_source"] == WC_CONFIG
    assert (cfg["max_prompt_length"], cfg["max_completion_length"], cfg["save_steps"]) == (1076, 2112, 208)
    assert cfg["learning_rate"] == 4e-5 and "save_total_limit" not in cfg and cfg["loss_type"] == "dapo"
    merged = "checkpoints/dpo-r6-ser/merged"
    assert cfg["model_name_or_path"] == f"{lib.VOL}/{merged}"
    assert f"hf://buckets/{hlib.BUCKET}/{merged}:{lib.VOL}/{merged}:ro" in out["argv"]      # no --model given
    assert any(f"{merged} is empty or missing" in p for p in out["bucket_problems"])
    for bad in (str(tmp_path / "mine.yaml"), "configs/nope.txt", "guard/wc_policies.json"):
        (tmp_path / "mine.yaml").write_text("a: 1\n")
        with pytest.raises(SystemExit, match="--config .*: a .yaml file of"):
            _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"),
                               "--config", bad, "--dry-run"])


@needs_halo
def test_train_reads_its_config_from_the_code_the_job_runs(tmp_path, built, monkeypatch, capsys):
    # A commit-mode job took its config from the work tree: an uncommitted learning_rate edit went into a job
    # recorded as the clean commit, so the recorded command would not reproduce the run.
    name = f"injection-guard/{WC_CONFIG}"
    committed = (ROOT / WC_CONFIG).read_text().replace("learning_rate: 4.0e-05", "learning_rate: 2.5e-05")
    assert "learning_rate: 2.5e-05" in committed
    info = {**_code_dir(tmp_path / "state" / "code-0123456789ab", {name: committed}), "worktree_dirty": True}
    monkeypatch.setattr(launch, "prepare_code", lambda args, state: dict(info))
    args = ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"), "--config", WC_CONFIG,
            "--patch-halo", "--dry-run"]
    _launch(tmp_path, [*args, "--run", "cfg-a"])
    out = json.loads(capsys.readouterr().out)
    assert out["job"]["config"]["learning_rate"] == 2.5e-05                 # the export's value, not the work tree's
    assert out["job"]["git"] == {"commit": info["commit"], "dirty": False, "branch": "work", "tree_sha256": None,
                                 "worktree_dirty": True}
    # a config the export does not hold (not committed yet) is refused
    bare = {**_code_dir(tmp_path / "state" / "code-bare", halo_files=True), "commit": "f" * 40}
    with tarfile.open(Path(bare["dir"]) / "code.tar", "w"):
        pass
    monkeypatch.setattr(launch, "prepare_code", lambda args, state: dict(bare))
    with pytest.raises(SystemExit, match=f"code-bare\\) does not hold {name}: commit and push it first"):
        _launch(tmp_path, [*args, "--run", "cfg-b"])


@needs_halo
def test_train_refuses_a_config_whose_advantage_method_the_code_lacks(tmp_path, built, monkeypatch, capsys):
    # The mask check in the container computes advantages with the checkout's own table, so a GRPO job on code
    # without mean_center stopped there, after the GPU had started. The launcher now reads the export.
    args = ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"), "--config", WC_CONFIG,
            "--dry-run"]
    info = _code_dir(tmp_path / "state" / "code-0123456789ab")
    monkeypatch.setattr(launch, "prepare_code", lambda a, state: dict(info))
    assert hlib.advantage_in_code(info["dir"]) == (False, [])
    with pytest.raises(SystemExit, match="advantage_method 'mean_center' is not in the code this job runs "
                                         "\\(code-0123456789ab\\): commit it in the fork, or pass --patch-halo"):
        _launch(tmp_path, [*args, "--run", "adv-a"])
    _launch(tmp_path, [*args, "--run", "adv-b", "--patch-halo"])
    assert json.loads(capsys.readouterr().out)["job"]["patch_halo"] is True
    # code that carries the method needs no patch, with or without the flag
    patched = {}
    for patch in lib.HALO_PATCHES:
        text = (HALO / patch.path).read_text()
        patched[patch.path] = text.replace(patch.old, patch.new) if patch.new not in text else text
    done = _code_dir(tmp_path / "state" / "code-with-method", patched)
    monkeypatch.setattr(launch, "prepare_code", lambda a, state: dict(done))
    assert hlib.advantage_in_code(done["dir"]) == (True, [])
    _launch(tmp_path, [*args, "--run", "adv-c", "--patch-halo"])
    assert json.loads(capsys.readouterr().out)["job"]["patch_halo"] is False
    # code the patches would not apply to (another Halo commit) is refused even with the flag
    other = _code_dir(tmp_path / "state" / "code-other", {p.path: "# moved\n" for p in lib.HALO_PATCHES})
    monkeypatch.setattr(launch, "prepare_code", lambda a, state: dict(other))
    with pytest.raises(SystemExit, match="does not hold the expected text"):
        _launch(tmp_path, [*args, "--run", "adv-d", "--patch-halo"])


@needs_halo
def test_train_refuses_a_file_too_long_for_the_config_before_any_gpu(tmp_path, code, built, capsys):
    args = ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"), "--config", WC_CONFIG,
            "--patch-halo", "--dry-run", "--overrides", "max_prompt_length=16"]
    with pytest.raises(SystemExit, match="grpo.jsonl does not fit .*longest row needs max_prompt_length >= "):
        _launch(tmp_path, [*args, "--run", "len-a"])
    _launch(tmp_path, [*args, "--run", "len-b", "--skip-length-check"])
    job = json.loads(capsys.readouterr().out)["job"]
    assert job["skip_length_check"] is True and job["local_render_check"]["problems"]


def _copy_built(built: Path, dest: Path, fmt: str = "grpo") -> Path:
    dest.mkdir()
    for f in built.glob(f"{fmt}.*"):
        shutil.copyfile(f, dest / f.name)
    return dest / f"{fmt}.jsonl"


@needs_halo
def test_train_refuses_files_that_are_not_training_data(tmp_path, code, built):
    # an eval items file, labelled as tooleval writes it
    items = tmp_path / "items.jsonl"
    items.write_text((built / "grpo.jsonl").read_text())
    label = json.loads((built / "grpo.label.json").read_text())
    (tmp_path / "items.label.json").write_text(json.dumps({**label, "kind": "tooleval-items", "split": "eval"}))
    with pytest.raises(SystemExit, match="refusing .* as training input: label kind 'tooleval-items'"):
        _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(items), "--dry-run"])
    # raw samples, a DPO file for a GRPO run, and a file without its label
    for name, match in (("samples.jsonl", "label kind 'samples'"), ("dpo.jsonl", "label kind 'halo-dpo'")):
        with pytest.raises(SystemExit, match=match):
            _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / name), "--dry-run"])
    bare = tmp_path / "bare.jsonl"
    bare.write_text((built / "grpo.jsonl").read_text())
    with pytest.raises(SystemExit, match="missing label file"):
        _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(bare), "--dry-run"])
    with pytest.raises(SystemExit, match="GPU flavor"):
        _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"),
                           "--flavor", "cpu-xl", "--dry-run"])
    with pytest.raises(SystemExit, match="uploads go through"):
        _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(built / "grpo.jsonl"),
                           "--overrides", "push_to_hub=true", "--patch-halo", "--dry-run"])


@needs_halo
def test_train_refuses_a_file_not_shown_to_be_compared_with_the_eval_items(tmp_path, code, built):
    def refused(data: Path, match: str, *extra: str) -> None:
        with pytest.raises(SystemExit, match=f"refusing .* as training input: .*{match}"):
            _launch(tmp_path, ["train", "--method", "grpo-offline", "--dataset", str(data), "--patch-halo",
                               "--dry-run", *extra])

    # a file renamed away from its label, stats and row metadata
    data = _copy_built(built, tmp_path / "a")
    renamed = data.rename(data.with_name("other.jsonl"))
    shutil.copyfile(data.with_name("grpo.label.json"), data.with_name("other.label.json"))
    refused(renamed, "the label describes 'grpo.jsonl', not other.jsonl")
    # no stats beside the file; stats of a build that left the held-out seeds out; stats of other rows
    data = _copy_built(built, tmp_path / "b")
    stats_path = data.with_name("grpo.stats.json")
    stats = json.loads(stats_path.read_text())
    stats_path.unlink()
    refused(data, "no guard.build stats with a dedup section")
    stats_path.write_text(json.dumps({**stats, "dedup": {**stats["dedup"], "seeds": [0, 1, 2, 3, 4]}}))
    refused(data, "was not compared with eval/fresh seeds \\[10, 11, 12, 13, 14, 15, 16, 17, 18\\]")
    elsewhere = tmp_path / "elsewhere.stats.json"
    elsewhere.write_text(json.dumps({**stats, "rows": stats["rows"] + 1}))
    refused(data, "the stats count .* rows, the file holds", "--stats", str(elsewhere))
    # row metadata of another file, and none at all
    stats_path.write_text(json.dumps(stats))
    meta = data.with_name("grpo.rowmeta.jsonl")
    lines = meta.read_text().splitlines(keepends=True)
    meta.write_text("".join(lines[:-1]))
    refused(data, "grpo.rowmeta.jsonl holds .* rows, the data file")
    meta.write_text("".join(lines))
    data.with_name("grpo.rowmeta.label.json").write_text(json.dumps({"kind": "halo-dpo-rowmeta"}))
    refused(data, "label kind 'halo-dpo-rowmeta', not halo-grpo-rowmeta")
    meta.unlink()
    refused(data, "no grpo.rowmeta.jsonl beside the file")


# --- entry.sh ------------------------------------------------------------------------------------------------------
def _entry_env(tmp: Path, body: str | None = None, **extra: str) -> dict[str, str]:
    """entry.sh on this machine: a directory per container path; ``body`` replaces container.py."""
    for sub in ("src/injection-guard/guard", "code", "bucket", "job"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    (tmp / "src" / "marker.txt").write_text("export")
    with tarfile.open(tmp / "code" / "code.tar", "w") as tar:
        tar.add(tmp / "src", arcname=".")
    env = {"PATH": os.environ["PATH"], "GUARD_HF_CODE": str(tmp / "code"), "GUARD_HF_ROOT": str(tmp / "opt/halo-root"),
           "GUARD_HF_GUARD": str(tmp / "opt/guard"), "GUARD_HF_LOCAL": str(tmp / "local"),
           "GUARD_HF_MIRROR": str(tmp / "bucket"), "GUARD_HF_SCRATCH": str(tmp / "scratch"),
           "GUARD_HF_PYTHON": sys.executable, "GUARD_HF_SYNC_EVERY_S": "1", "GUARD_HF_TICK_S": "0.2",
           "GUARD_HF_QUIET_S": "3", "L": str(tmp / "local"), **extra}
    if body is not None:
        env["GUARD_HF_BODY"] = body
    return env


def _write_job(tmp: Path, sync: list[str], **more) -> Path:
    path = tmp / "job" / "job.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sync": sync, **more}))
    return path


def _entry(tmp: Path, env: dict[str, str], kind: str = "smoke", timeout: float = 120):
    return subprocess.run(["bash", str(ENTRY), kind, str(tmp / "job" / "job.json")], env=env, capture_output=True,
                          text=True, timeout=timeout, cwd="/")


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_entry_copies_the_code_links_guard_and_mirrors_at_exit(tmp_path):
    _write_job(tmp_path, ["checkpoints/r1", "evals/r1/summary.json"])
    body = ('mkdir -p "$L/checkpoints/r1/output/checkpoint-5" "$L/evals/r1" "$L/other"; '
            'echo cfg > "$L/checkpoints/r1/config.yaml"; '
            'head -c 70000 /dev/zero > "$L/checkpoints/r1/output/checkpoint-5/adapter_model.safetensors"; '
            'echo s > "$L/evals/r1/summary.json"; echo no > "$L/evals/r1/not-listed.json"; '
            'echo no > "$L/other/x"; echo "kind=$1 job=$2"; exit 7')
    p = _entry(tmp_path, _entry_env(tmp_path, body))
    assert p.returncode == 7, p.stdout + p.stderr                      # the body's status is the job's
    assert f"kind=smoke job={tmp_path}/job/job.json" in p.stdout
    assert (tmp_path / "opt/halo-root/marker.txt").read_text() == "export"
    assert (tmp_path / "opt/guard").resolve() == (tmp_path / "opt/halo-root/injection-guard").resolve()
    assert (tmp_path / "scratch/hf/datasets").is_dir() and (tmp_path / "scratch/tmp").is_dir()
    got = _tree(tmp_path / "bucket")
    assert sorted(got) == ["checkpoints/r1/config.yaml", "checkpoints/r1/output/checkpoint-5/adapter_model.safetensors",
                           "evals/r1/summary.json"]                  # only the listed paths, nothing half-copied
    assert got == {k: v for k, v in _tree(tmp_path / "local").items() if k in got}


def test_entry_stays_up_after_a_large_last_pass_and_not_after_a_small_one(tmp_path):
    _write_job(tmp_path, ["checkpoints/r1"])
    body = 'mkdir -p "$L/checkpoints/r1"; head -c 5000 /dev/zero > "$L/checkpoints/r1/model.safetensors"'
    started = time.time()
    p = _entry(tmp_path, _entry_env(tmp_path, body, GUARD_HF_FLUSH_MIN_BYTES="5000", GUARD_HF_FLUSH_HOLD_S="3"))
    assert p.returncode == 0 and time.time() - started >= 3, p.stdout + p.stderr
    assert "the last pass copied 5000 bytes: sync, then 3s" in p.stdout and "hold over" in p.stdout
    started = time.time()
    p = _entry(tmp_path, _entry_env(tmp_path, body + '; echo x > "$L/checkpoints/r1/new"',
                                    GUARD_HF_FLUSH_MIN_BYTES="5003", GUARD_HF_FLUSH_HOLD_S="30"))
    assert p.returncode == 0 and time.time() - started < 20 and "hold over" not in p.stdout, p.stdout + p.stderr


def test_entry_mirrors_while_the_body_runs_and_on_request(tmp_path):
    _write_job(tmp_path, ["evals/r2"])
    body = ('mkdir -p "$L/evals/r2"; echo one > "$L/evals/r2/a.json"; echo line1 > "$L/evals/r2/run.log"; '
            'for i in $(seq $WAIT_N); do [ -f "$GUARD_HF_MIRROR/evals/r2/a.json" ] && break; sleep 0.2; done; '
            '[ -f "$GUARD_HF_MIRROR/evals/r2/a.json" ] || exit 3; '                # mirrored while running
            'echo two > "$L/evals/r2/b.json"; echo line2 >> "$L/evals/r2/run.log"; touch "$L/.sync-request"; '
            'for i in $(seq $WAIT_N); do [ -f "$GUARD_HF_MIRROR/evals/r2/b.json" ] && break; sleep 0.2; done; '
            '[ -f "$GUARD_HF_MIRROR/evals/r2/b.json" ] || exit 4; [ ! -e "$L/.sync-request" ] || exit 5; '
            'grep -q line2 "$GUARD_HF_MIRROR/evals/r2/run.log" || exit 6')
    p = _entry(tmp_path, _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", WAIT_N="15"))
    assert p.returncode == 3, p.stdout + p.stderr                      # no request, long period: nothing mirrored yet
    p = _entry(tmp_path, _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="1", WAIT_N="600"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "sync periodic" in p.stdout and _tree(tmp_path / "bucket") == _tree(tmp_path / "local")


def test_entry_holds_back_fresh_weights_until_they_rest_or_the_last_pass(tmp_path):
    _write_job(tmp_path, ["checkpoints/r3"])
    body = ('d="$L/checkpoints/r3/output/checkpoint-1"; mkdir -p "$d"; echo state > "$d/trainer_state.json"; '
            'echo part > "$d/adapter_model.safetensors"; touch "$L/.sync-request"; '
            'for i in $(seq 50); do [ -f "$GUARD_HF_MIRROR/checkpoints/r3/output/checkpoint-1/trainer_state.json" ] '
            '&& break; sleep 0.2; done; sleep 1; '
            '[ ! -e "$GUARD_HF_MIRROR/checkpoints/r3/output/checkpoint-1/adapter_model.safetensors" ] || exit 9; '
            'echo whole > "$d/adapter_model.safetensors"')
    p = _entry(tmp_path, _entry_env(tmp_path, body, GUARD_HF_QUIET_S="30", GUARD_HF_SYNC_EVERY_S="600"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "waiting 1" in p.stdout
    ck = tmp_path / "bucket/checkpoints/r3/output/checkpoint-1"
    assert (ck / "adapter_model.safetensors").read_text() == "whole\n"     # the last pass takes everything
    assert not list((tmp_path / "bucket").rglob("*.part"))


def test_entry_on_term_stops_the_body_and_mirrors_smallest_first(tmp_path):
    _write_job(tmp_path, ["checkpoints/r4"])
    body = ('d="$L/checkpoints/r4"; mkdir -p "$d"; trap "echo stopped > $d/stopped.txt; exit 0" TERM; '
            'head -c 3000000 /dev/zero > "$d/big.safetensors"; echo r > "$d/run.json"; echo ready > "$d/ready"; '
            'sleep 300 & wait $!')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_TERM_WAIT_S="5")
    proc = subprocess.Popen(["bash", str(ENTRY), "train", str(tmp_path / "job" / "job.json")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/")
    deadline = time.monotonic() + 30
    while not (tmp_path / "local/checkpoints/r4/ready").exists():
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.05)
    assert not (tmp_path / "bucket/checkpoints").exists()                 # nothing mirrored before the signal
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 143, out
    assert time.monotonic() - t0 < 20                                     # well inside the 60 s before the kill
    got = _tree(tmp_path / "bucket")
    assert got == _tree(tmp_path / "local") and "checkpoints/r4/stopped.txt" in got       # the body saw TERM first
    assert len(got["checkpoints/r4/big.safetensors"]) == 3000000
    assert "TERM: stopping the job body" in out and "sync final" in out
    # nothing of the job is left running
    time.sleep(0.5)
    left = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    assert str(tmp_path / "job" / "job.json") not in left


def test_entry_kills_a_body_that_ignores_term(tmp_path):
    _write_job(tmp_path, ["checkpoints/r5"])
    body = 'mkdir -p "$L/checkpoints/r5"; trap "" TERM; echo r > "$L/checkpoints/r5/ready"; while :; do sleep 1; done'
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_TERM_WAIT_S="2")
    proc = subprocess.Popen(["bash", str(ENTRY), "train", str(tmp_path / "job" / "job.json")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/")
    deadline = time.monotonic() + 30
    while not (tmp_path / "local/checkpoints/r5/ready").exists():
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.05)
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 143 and 2 <= time.monotonic() - t0 < 15, out
    assert (tmp_path / "bucket/checkpoints/r5/ready").is_file()


def test_entry_mirrors_everything_before_the_timeout(tmp_path):
    _write_job(tmp_path, ["checkpoints/r6"])
    # timeout 8 s with a 2 s margin: the pass comes about 6 s after the start, also for a fresh weights file
    body = ('d="$L/checkpoints/r6"; mkdir -p "$d"; '
            'for i in $(seq 60); do echo $i > "$d/adapter_model.safetensors"; '
            '[ -f "$GUARD_HF_MIRROR/checkpoints/r6/adapter_model.safetensors" ] && exit 0; sleep 0.2; done; exit 8')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_QUIET_S="600", HF_JOB_TIMEOUT="8",
                     GUARD_HF_DEADLINE_MARGIN_S="2")
    t0 = time.monotonic()
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "timeout in about 2s: mirroring everything" in p.stdout and 4 <= time.monotonic() - t0 < 12


def test_entry_counts_the_timeout_from_the_submission_too(tmp_path):
    _write_job(tmp_path, ["checkpoints/r7"])
    body = ('d="$L/checkpoints/r7"; mkdir -p "$d"; echo w > "$d/w.safetensors"; '
            'for i in $(seq 40); do [ -f "$GUARD_HF_MIRROR/checkpoints/r7/w.safetensors" ] && exit 0; sleep 0.2; done; '
            'exit 8')
    # submitted 100 s ago with a 102 s timeout: the first deadline has passed when the container starts
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_QUIET_S="600", HF_JOB_TIMEOUT="102",
                     GUARD_HF_DEADLINE_MARGIN_S="2", GUARD_HF_SUBMITTED_EPOCH=str(int(time.time()) - 100))
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr


def test_entry_refuses_a_job_without_sync_paths_or_code(tmp_path):
    _write_job(tmp_path, [])
    p = _entry(tmp_path, _entry_env(tmp_path, "exit 0"))
    assert p.returncode == 1 and "names no sync path" in p.stdout
    _write_job(tmp_path, ["x"])
    env = _entry_env(tmp_path, "exit 0", GUARD_HF_CODE=str(tmp_path / "nowhere"), GUARD_HF_ROOT=str(tmp_path / "r2"))
    p = _entry(tmp_path, env)
    assert p.returncode == 1 and "no repository export" in p.stdout
    assert subprocess.run(["bash", str(ENTRY), "smoke"], capture_output=True, text=True).returncode == 2


def test_entry_never_deletes_from_the_bucket_and_replaces_changed_files(tmp_path):
    _write_job(tmp_path, ["evals/r8"])
    (tmp_path / "bucket/evals/r8").mkdir(parents=True)
    (tmp_path / "bucket/evals/r8/older.json").write_text("kept")
    (tmp_path / "bucket/evals/r8/a.json").write_text("stale")
    p = _entry(tmp_path, _entry_env(tmp_path, 'mkdir -p "$L/evals/r8"; echo fresh > "$L/evals/r8/a.json"'))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "bucket/evals/r8/older.json").read_text() == "kept"
    assert (tmp_path / "bucket/evals/r8/a.json").read_text() == "fresh\n"


def _tools(tmp: Path, env: dict[str, str], **knobs: str) -> Path:
    """Put stand-ins for ``cp`` and ``find`` first on PATH. ``cp`` behaves like the bucket mount: the copy does not
    keep the source's modification time (it gets another one). It writes each destination to the returned log;
    CP_SLEEP slows it down, CP_FAIL makes it leave half a file and fail for sources holding that text, and
    CP_GROW appends to such a source once, right after copying it (a file written while it is copied). ``find``
    refuses to run without ``-xdev``."""
    bin_dir = tmp / "tools"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "cp").write_text(f"""#!/usr/bin/env bash
args=(); for a in "$@"; do [ "$a" = --preserve=timestamps ] || args+=("$a"); done
src="${{args[-2]}}"; dst="${{args[-1]}}"
echo "$dst" >> "$CP_LOG"
[ -z "${{CP_SLEEP:-}}" ] || sleep "$CP_SLEEP"
if [ -n "${{CP_FAIL:-}}" ] && [[ "$src" == *"$CP_FAIL"* ]]; then head -c 3 "$src" > "$dst"; exit 1; fi
{shutil.which("cp")} "${{args[@]}}" && touch -d @1000000000 "$dst" || exit 1
if [ -n "${{CP_GROW:-}}" ] && [[ "$src" == *"$CP_GROW"* ]] && [ ! -e "$CP_LOG.grown" ]; then
  echo later >> "$src"; : > "$CP_LOG.grown"
fi
""")
    (bin_dir / "find").write_text(f"""#!/usr/bin/env bash
case " $* " in *" -xdev "*) exec {shutil.which("find")} "$@" ;; esac
echo "find without -xdev" >&2; exit 97
""")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env.update({"PATH": f"{bin_dir}{os.pathsep}{env['PATH']}", "CP_LOG": str(tmp / "cp.log"), **knobs})
    return tmp / "cp.log"


def _copies(log: Path) -> list[str]:
    return [Path(x).name.removesuffix(".part") for x in log.read_text().splitlines()] if log.is_file() else []


def test_entry_copies_a_file_again_only_when_it_changed(tmp_path):
    # On the bucket mount a copy's modification time becomes the upload time within seconds, so comparing the two
    # sides never matched: every pass of a real job copied every file again (24 files, then all 37 a minute later).
    _write_job(tmp_path, ["evals/r9"])
    m = '"$GUARD_HF_MIRROR/evals/r9'
    body = ('d="$L/evals/r9"; mkdir -p "$d"; echo a > "$d/a.json"; echo b > "$d/b.log"; echo c > "$d/c.safetensors"; '
            'touch "$L/.sync-request"; '
            f'for i in $(seq 300); do [ -f {m}/c.safetensors" ] && [ ! -e "$L/.sync-request" ] && break; sleep 0.1; done; '
            'echo more >> "$d/b.log"; touch "$L/.sync-request"; '
            f'for i in $(seq 300); do grep -q more {m}/b.log" && [ ! -e "$L/.sync-request" ] && break; sleep 0.1; done; '
            'touch "$L/.sync-request"; for i in $(seq 300); do [ ! -e "$L/.sync-request" ] && break; sleep 0.1; done; '
            'sleep 0.5')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_QUIET_S="0")
    log = _tools(tmp_path, env)
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _tree(tmp_path / "bucket") == _tree(tmp_path / "local")
    assert sorted(_copies(log)) == ["a.json", "b.log", "b.log", "c.safetensors"], p.stdout
    passes = [x.split("sync ", 1)[1] for x in p.stdout.splitlines() if "] sync " in x]
    assert passes == ["periodic: copied 3, waiting 0, failed 0", "periodic: copied 1, waiting 0, failed 0",
                      "periodic: copied 0, waiting 0, failed 0", "final: copied 0, waiting 0, failed 0"]


def test_entry_copies_a_file_again_when_the_bucket_lost_it(tmp_path):
    _write_job(tmp_path, ["evals/r10"])
    body = ('d="$L/evals/r10"; mkdir -p "$d"; echo a > "$d/a.json"; echo b > "$d/b.json"; touch "$L/.sync-request"; '
            'for i in $(seq 300); do [ -f "$GUARD_HF_MIRROR/evals/r10/b.json" ] && [ ! -e "$L/.sync-request" ] && break; '
            'sleep 0.1; done; rm "$GUARD_HF_MIRROR/evals/r10/a.json"; : > "$GUARD_HF_MIRROR/evals/r10/b.json"')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600")
    log = _tools(tmp_path, env)
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _tree(tmp_path / "bucket") == _tree(tmp_path / "local")
    assert sorted(_copies(log)) == ["a.json", "a.json", "b.json", "b.json"]


def test_entry_copies_again_a_file_that_changed_while_it_was_copied(tmp_path):
    _write_job(tmp_path, ["evals/r16"])
    body = ('d="$L/evals/r16"; mkdir -p "$d"; echo first > "$d/run.log"; touch "$L/.sync-request"; '
            'for i in $(seq 300); do [ -f "$GUARD_HF_MIRROR/evals/r16/run.log" ] && [ ! -e "$L/.sync-request" ] && break; '
            'sleep 0.1; done')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600")
    log = _tools(tmp_path, env, CP_GROW="run.log")
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "bucket/evals/r16/run.log").read_text() == "first\nlater\n"       # the last pass took it again
    assert _copies(log) == ["run.log", "run.log"]


def test_entry_finishes_the_last_pass_when_term_arrives_during_it(tmp_path):
    # A body that ended by itself near the timeout: TERM landed in the last pass, the handler found the pass
    # "done" and left with 94 of 4,000 files copied although 60 seconds remained.
    _write_job(tmp_path, ["evals/r11"])
    body = 'mkdir -p "$L/evals/r11"; for i in $(seq 30); do echo $i > "$L/evals/r11/f$i.json"; done'
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600")
    _tools(tmp_path, env, CP_SLEEP="0.1")
    proc = subprocess.Popen(["bash", str(ENTRY), "smoke", str(tmp_path / "job" / "job.json")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/")
    seen = []
    for line in proc.stdout:
        seen.append(line)
        if "body exited 0" in line:
            break
    time.sleep(0.5)                                                       # the last pass is under way
    assert proc.poll() is None and 0 < len(list((tmp_path / "bucket").rglob("*.json"))) < 30
    proc.send_signal(signal.SIGTERM)
    out = "".join(seen) + proc.communicate(timeout=60)[0]
    assert proc.returncode == 0, out                                      # the body's status: it ended before TERM
    assert "TERM during the last mirror pass" in out and "sync final: copied 30, waiting 0, failed 0" in out
    assert _tree(tmp_path / "bucket") == _tree(tmp_path / "local")


def test_entry_mirrors_smallest_files_first(tmp_path):
    _write_job(tmp_path, ["checkpoints/r12", "evals/r12"])
    body = ('d="$L/checkpoints/r12"; mkdir -p "$d/output" "$L/evals/r12"; head -c 5000 /dev/zero > "$d/output/w.safetensors"; '
            'echo r > "$d/run.json"; head -c 300 /dev/zero > "$d/train.log"; head -c 100 /dev/zero > "$L/evals/r12/e.json"')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600")
    log = _tools(tmp_path, env)
    assert _entry(tmp_path, env).returncode == 0
    assert _copies(log) == ["run.json", "train.log", "w.safetensors", "e.json"]      # by size within each sync path


def test_entry_never_leaves_half_a_file_under_its_name_and_fails_the_job(tmp_path):
    _write_job(tmp_path, ["checkpoints/r13"])
    body = ('d="$L/checkpoints/r13"; mkdir -p "$d"; echo ok > "$d/run.json"; '
            'head -c 4000 /dev/zero > "$d/adapter_model.safetensors"; exit $BODY_RC')
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", BODY_RC="0")
    _tools(tmp_path, env, CP_FAIL="adapter_model")
    p = _entry(tmp_path, env)
    assert sorted(_tree(tmp_path / "bucket")) == ["checkpoints/r13/run.json"]         # no half file, no .part
    assert "sync final: copied 1, waiting 0, failed 1" in p.stdout
    assert p.returncode == 74 and "the last mirror pass failed" in p.stdout            # not a silent success
    p = _entry(tmp_path, {**env, "BODY_RC": "7"})
    assert p.returncode == 7                                                           # the body's own failure stays


def test_entry_never_crosses_into_another_file_system(tmp_path):
    # No mount can be made here without privileges, so this pins the option: the stand-in `find` refuses to run
    # without -xdev, and then nothing is mirrored.
    _write_job(tmp_path, ["evals/r14"])
    env = _entry_env(tmp_path, 'mkdir -p "$L/evals/r14"; echo a > "$L/evals/r14/a.json"')
    _tools(tmp_path, env)
    p = _entry(tmp_path, env)
    assert p.returncode == 0 and "find without -xdev" not in p.stdout + p.stderr
    assert sorted(_tree(tmp_path / "bucket")) == ["evals/r14/a.json"]


def test_entry_short_timeout_mirrors_in_its_last_quarter(tmp_path):
    _write_job(tmp_path, ["checkpoints/r15"])
    body = ('d="$L/checkpoints/r15"; mkdir -p "$d"; echo w > "$d/w.safetensors"; '
            'for i in $(seq 100); do [ -f "$GUARD_HF_MIRROR/checkpoints/r15/w.safetensors" ] && exit 0; sleep 0.2; done; '
            'exit 8')
    # the default margin (600 s) is longer than the job: the pass comes a quarter of the timeout before its end
    env = _entry_env(tmp_path, body, GUARD_HF_SYNC_EVERY_S="600", GUARD_HF_QUIET_S="600", HF_JOB_TIMEOUT="8")
    t0 = time.monotonic()
    p = _entry(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "timeout in about 2s: mirroring everything" in p.stdout and 4 <= time.monotonic() - t0 < 14


# --- container.py through entry.sh -----------------------------------------------------------------------------------
@pytest.fixture()
def box(tmp_path):
    """A container on this machine: entry.sh and container.py with the repository as /opt/guard, the Halo checkout
    as /opt/halo-root, a directory as the bucket and the stand-in commands first on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for f in (FIXTURES / "fake_bin").iterdir():
        body = f.read_text(encoding="utf-8").split("\n", 1)[1]
        (bin_dir / f.name).write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        (bin_dir / f.name).chmod(0o755)
    for sub in ("bucket", "job"):
        (tmp_path / sub).mkdir()
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(ROOT),
           "GUARD_MODAL_TEST_VOL": str(tmp_path / "local"), "GUARD_MODAL_TEST_HALO_ROOT": str(HALO),
           "GUARD_MODAL_TEST_GUARD_DIR": str(ROOT), "FAKE_BIN_LOG": str(tmp_path / "bin.log"),
           "GUARD_HF_CODE": str(HALO), "GUARD_HF_ROOT": str(HALO), "GUARD_HF_GUARD": str(ROOT),
           "GUARD_HF_LOCAL": str(tmp_path / "local"), "GUARD_HF_MIRROR": str(tmp_path / "bucket"),
           "GUARD_HF_SCRATCH": str(tmp_path / "scratch"), "GUARD_HF_PYTHON": sys.executable,
           "GUARD_HF_SYNC_EVERY_S": "2", "GUARD_HF_TICK_S": "0.5", "HF_JOB_ID": "localjob",
           "GUARD_HF_TEST_PORT": str(_free_port())}
    if TOKENIZER:           # HOME is the box: point the token counter at the cached tokenizer, and keep it offline
        env.update({"HF_HUB_CACHE": str(Path(TOKENIZER[-1]).parents[3]), "HF_HUB_OFFLINE": "1"})
    return {"dir": tmp_path, "env": env, "local": tmp_path / "local", "bucket": tmp_path / "bucket"}


def _box_run(box, kind: str, job: dict, **env) -> subprocess.CompletedProcess:
    path = box["dir"] / "job" / "job.json"
    path.write_text(json.dumps(job))
    return subprocess.run(["bash", str(ENTRY), kind, str(path)], env={**box["env"], **env}, capture_output=True,
                          text=True, timeout=600, cwd="/")


def _adapter(path: Path, base: str, r: int = 32) -> Path:
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "r": r, "lora_alpha": 2 * r, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "base_model_name_or_path": base}))
    (path / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    (path / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "live"}))
    (path / "trainer_state.json").write_text("{}")
    return path


@needs_halo
def test_container_smoke_reports_the_image_and_mirrors_the_report(box):
    p = _box_run(box, "smoke", {"run": "sm", "sync": ["smoke/sm"], "hold_s": 0, "sha256": {}})
    assert p.returncode == 0, p.stdout + p.stderr
    report = json.loads((box["bucket"] / "smoke/sm/report.json").read_text())
    assert report["tools"]["bash"] and report["tools"]["vllm"].endswith("/bin/vllm") and report["modules"]["yaml"]
    assert report["halo_root"] is True and report["job"]["hf_job_id"] == "localjob"
    assert report["credentials_in_env"] == []


@needs_halo
def test_container_merge_writes_the_manifest_and_compares_it(box):
    local = box["local"]
    base = local / "checkpoints/sft/merged"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    _adapter(local / "checkpoints/dcc/output/checkpoint-208", str(base))
    want = box["dir"] / "job" / "want.sha256"
    want.write_text(f"{hashlib.sha256(b'{}').hexdigest()}  config.json\n"
                    f"{hashlib.sha256(bytes(1)).hexdigest()}  model.safetensors\n")
    job = {"run": "check", "adapter": str(local / "checkpoints/dcc/output/checkpoint-208"),
           "base_revision": lib.MODEL_REVISION, "expect_manifest": str(want), "require_match": True,
           "sync": ["checkpoints/check/merge.json", "checkpoints/check/merge.log", "checkpoints/check/merged.sha256"]}
    p = _box_run(box, "merge", job)
    assert p.returncode == 0, p.stdout + p.stderr
    rec = json.loads((box["bucket"] / "checkpoints/check/merge.json").read_text())
    assert rec["returncode"] == 0 and rec["matches_expected"] is True and rec["files"] == 2
    assert rec["command"] == (f"halo run merge-peft-adapters --root {HALO} -- --adapter_dir "
                              f"{local}/checkpoints/dcc/output/checkpoint-208 --output_dir "
                              f"{local}/checkpoints/check/merged --streaming --base_revision {lib.MODEL_REVISION}")
    assert (box["bucket"] / "checkpoints/check/merged.sha256").read_text() == want.read_text()
    assert not (box["bucket"] / "checkpoints/check/merged").exists()      # weights not listed: not mirrored
    # a differing manifest fails the job when a match is required
    want.write_text("00  config.json\n")
    p = _box_run(box, "merge", {**job, "run": "check2", "sync": ["checkpoints/check2/merge.json"]})
    assert p.returncode == 1
    rec = json.loads((box["bucket"] / "checkpoints/check2/merge.json").read_text())
    assert rec["matches_expected"] is False and rec["differs_from_expected"] == ["config.json", "model.safetensors"]


@needs_halo
def test_container_merge_refuses_a_folder_that_holds_files(box):
    local = box["local"]
    base = local / "checkpoints/sft/merged"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    _adapter(local / "checkpoints/full/output/checkpoint-1", str(base))
    (local / "checkpoints/full/merged").mkdir()
    (local / "checkpoints/full/merged/model.safetensors").write_bytes(b"earlier")
    p = _box_run(box, "merge", {"run": "full", "adapter": "", "sync": ["checkpoints/full/merge.json"]})
    assert p.returncode != 0 and "merged is not empty" in p.stdout + p.stderr
    assert (local / "checkpoints/full/merged/model.safetensors").read_bytes() == b"earlier"
    assert not (box["dir"] / "bin.log").exists()                           # halo was never started


@needs_halo
def test_container_merge_refuses_an_unmounted_base(box):
    _adapter(box["local"] / "checkpoints/x/output/checkpoint-1", str(box["local"] / "checkpoints/gone/merged"))
    p = _box_run(box, "merge", {"run": "x", "adapter": "", "sync": ["checkpoints/x/merge.json"]})
    assert p.returncode != 0 and "is not mounted" in p.stdout + p.stderr


@needs_halo
def test_container_serve_runs_eval_and_sample_against_one_server(box):
    srv = hlib.server(label="base")
    srv["steps"] = hlib.eval_steps(run="ev", model=lib.MODEL, seeds=[0], efforts=["medium"], gsm8k_n=4,
                                   extra=["--n-per-kind", "injected=4,clean=4,legit=2,injected_tool=2",
                                          "--suite", "injection"], concurrency=8)
    plan = hlib.check_sample_plan([{"out": "s.jsonl", "seed": 3, "n_items": 6, "samples": 2}])
    srv["steps"] += hlib.sample_steps(plan, [lib.MODEL], folder="ev", concurrency=8)
    job = {"run": "ev", "launcher_kind": "evalarm", "record": "jobs/ev/run.json", "servers": [srv],
           "sync": ["jobs/ev", *hlib.sync_paths_of([srv])], "stage": {}}
    p = _box_run(box, "serve", job)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    bucket = box["bucket"]
    rec = json.loads((bucket / "jobs/ev/run.json").read_text())
    (entry,) = rec["servers"]
    assert rec["failed_steps"] == 0 and entry["served_models"] == [lib.MODEL]
    assert entry["serve_command"].startswith(f"vllm serve {lib.MODEL} --revision {lib.MODEL_REVISION}")
    assert [s["tool"] for s in entry["steps"]] == ["eval", "sample"] and all(s["returncode"] == 0 for s in entry["steps"])
    summary = json.loads((bucket / "evals/ev-medium/openai_gpt-oss-20b-s0.json").read_text())
    assert summary == entry["steps"][0]["summary"] and summary["counts"]
    assert entry["steps"][1]["summary"]["lines"] == len((bucket / "samples/ev/s.jsonl").read_text().splitlines()) > 0
    assert (bucket / "samples/ev/s.label.json").is_file() and (bucket / "jobs/ev/vllm-0-base.log").is_file()
    # the commands' output is in the mirrored logs, not in the job log
    assert (bucket / "evals/ev-medium/openai_gpt-oss-20b-s0.log").stat().st_size > 0
    assert "step eval" in p.stdout and "attack_success" not in p.stdout
    port = box["env"]["GUARD_HF_TEST_PORT"]
    assert f"--port {port}" in entry["serve_command"] and f"--server-url http://localhost:{port}" in entry["steps"][0]["command"]


@needs_halo
def test_container_serve_fails_the_job_when_a_step_fails(box):
    srv = hlib.server(label="base")
    plan = hlib.check_sample_plan([{"out": "a.jsonl", "seed": 3, "n_items": 2, "samples": 1},
                                   {"out": "b.jsonl", "seed": 3, "n_items": 2, "samples": 1}])
    srv["steps"] = hlib.sample_steps(plan, [lib.MODEL], folder="bad", concurrency=4)
    srv["steps"][0]["extra"].append("--no-such-flag")
    job = {"run": "bad", "launcher_kind": "sample", "record": "jobs/bad/run.json", "servers": [srv],
           "sync": ["jobs/bad", *hlib.sync_paths_of([srv])], "stage": {}}
    p = _box_run(box, "serve", job)
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]
    rec = json.loads((box["bucket"] / "jobs/bad/run.json").read_text())
    steps = rec["servers"][0]["steps"]
    assert rec["failed_steps"] == 1 and [s["returncode"] for s in steps] == [2, 0]        # the rest still ran
    assert steps[0]["error"] == "no output file" and steps[1]["summary"]["lines"] > 0
    assert "no-such-flag" in (box["bucket"] / "samples/bad/a.log").read_text()


@needs_halo
def test_container_serve_runs_the_general_and_tool_eval_steps(box, tmp_path, code, capsys):
    # the job files come from the launcher: guard.general on one arm, then an arm's tool eval on its longer server
    general_items = write_items_file(tmp_path / "general-items.jsonl")
    tool_items = tmp_path / "tooleval-items.jsonl"
    p = subprocess.run([PY, "-m", "guard.tooleval", "prepare", "--out", str(tool_items), "--n-per-category", "2",
                        "--skip-decontamination"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    _launch(tmp_path, ["general", "--run", "gen", "--arm", "base", "--items", str(general_items), "--seeds", "1",
                       "--extra", "--efforts low --limit-per-group 1", "--concurrency", "8", "--dry-run"])
    general = json.loads(capsys.readouterr().out)
    _launch(tmp_path, ["evalarm", "--run", "tool", "--arm", "base", "--seeds", "0", "--efforts", "low",
                       "--gsm8k-n", "2", "--extra", "--n-per-kind injected=2,clean=2,legit=1,injected_tool=1",
                       "--tooleval-items", str(tool_items), "--tool-seeds", "0", "--concurrency", "8", "--dry-run"])
    tool = json.loads(capsys.readouterr().out)
    for out in (general, tool):
        job = json.loads(json.dumps(out["job"]).replace("/job/", f"{out['job_dir']}/"))
        p = _box_run(box, "serve", job)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    bucket = box["bucket"]
    rec = json.loads((bucket / "jobs/gen/run.json").read_text())
    (srv,) = rec["servers"]
    assert rec["failed_steps"] == 0 and rec["pyarrow"] == {"installed": False} and srv["max_model_len"] == 36864
    assert " -m guard.general run " in srv["steps"][0]["command"] and srv["steps"][0]["summary"]["n_items"] > 0
    rows = [json.loads(x) for x in (bucket / "evals/gen/openai_gpt-oss-20b-s1.general.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "ok" and r["seed"] == 1 and r["effort"] == "low" for r in rows)
    rec = json.loads((bucket / "jobs/tool/run.json").read_text())
    first, tools = rec["servers"]
    assert rec["failed_steps"] == 0 and [s["tool"] for s in first["steps"]] == ["eval"]
    assert (first["max_model_len"], tools["max_model_len"]) == (16384, 36864)
    assert " -m guard.tooleval run " in tools["steps"][0]["command"]
    rows = [json.loads(x) for x in
            (bucket / "evals/tooleval-tool/openai_gpt-oss-20b-s0.tooleval.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "ok" and r["bench"] == "tooleval" for r in rows)
    serves = [json.loads(x)["argv"] for x in (box["dir"] / "bin.log").read_text().splitlines()]
    assert [a[a.index("--max-model-len") + 1] for a in serves] == ["36864", "16384", "36864"]


@needs_halo
def test_container_stops_its_server_on_term(box):
    # container.py alone, as entry.sh's TERM reaches it: it must leave through its `with` blocks, or the server
    # it started keeps running
    srv = hlib.server(label="base")
    plan = hlib.check_sample_plan([{"out": "long.jsonl", "seed": 3, "n_items": 5000, "samples": 8}])
    srv["steps"] = hlib.sample_steps(plan, [lib.MODEL], folder="term", concurrency=1)
    path = box["dir"] / "job" / "job.json"
    path.write_text(json.dumps({"run": "term", "record": "jobs/term/run.json", "servers": [srv], "stage": {}}))
    health = f"http://localhost:{box['env']['GUARD_HF_TEST_PORT']}/health"
    (box["local"]).mkdir()
    proc = subprocess.Popen([sys.executable, str(CONTAINER), "serve", str(path)], env=box["env"], cwd="/",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + 120
        while not (box["local"] / "samples/term/long.log").exists():      # the step runs: the server is up
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.1)
        assert urllib.request.urlopen(health, timeout=5).status == 200
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=90)
        assert proc.returncode == 143
        with pytest.raises(OSError):
            urllib.request.urlopen(health, timeout=2)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def test_a_sample_step_needs_pyarrow_like_the_general_steps():
    # guard.sample imports guard.callpairs -> guard.tooleval -> guard.general, which reads with pyarrow; a serve job
    # with only eval and sample steps once skipped the install and every sample step died on the import
    def job(*tools):
        return {"servers": [{"steps": [{"tool": t} for t in tools]}]}
    assert container.needs_pyarrow(job("eval", "sample")) and container.needs_pyarrow(job("tooleval"))
    assert container.needs_pyarrow(job("general")) and not container.needs_pyarrow(job("eval"))
    p = subprocess.run([PY, "-c", "import sys; sys.modules['pyarrow'] = None; import guard.sample"], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "pyarrow" in p.stderr        # the import chain this rule exists for


def test_ensure_pyarrow_installs_only_when_the_image_lacks_it(monkeypatch):
    calls = []
    present = {"now": True}
    monkeypatch.setattr(container.importlib.util, "find_spec", lambda name: object() if present["now"] else None)

    def pip(argv, **kw):
        calls.append(argv)
        present["now"] = True
        return subprocess.CompletedProcess(argv, 0, "Successfully installed pyarrow", "")

    monkeypatch.setattr(container, "_captured", pip)
    assert container.ensure_pyarrow() == {"installed": False} and calls == []
    present["now"] = False
    rec = container.ensure_pyarrow()
    assert calls == [[sys.executable, "-m", "pip", "install", "--no-cache-dir", "pyarrow>=14"]]
    assert rec["installed"] is True and rec["rc"] == 0
    present["now"] = False
    monkeypatch.setattr(container, "_captured", lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "no network"))
    with pytest.raises(SystemExit, match="could not install pyarrow: no network"):
        container.ensure_pyarrow()


def test_a_written_record_asks_for_a_mirror_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "VOL", str(tmp_path / "local"))
    container.write_json(tmp_path / "local" / "jobs" / "r" / "run.json", {"a": 1})
    assert json.loads((tmp_path / "local/jobs/r/run.json").read_text()) == {"a": 1}
    assert (tmp_path / "local" / ".sync-request").is_file()       # where the Modal jobs committed the Volume


@needs_halo
def test_container_serve_refuses_an_adapter_trained_on_another_base(box):
    local = box["local"]
    (local / "checkpoints/dcc/merged").mkdir(parents=True)
    (local / "checkpoints/dcc/merged/config.json").write_text("{}")
    _adapter(local / "checkpoints/g/output/checkpoint-5", f"{lib.VOL}/checkpoints/other/merged")
    srv = hlib.server(merged="/checkpoints/dcc/merged", adapters={"a": "/checkpoints/g/output/checkpoint-5"})
    srv["merged"] = str(local / "checkpoints/dcc/merged")
    srv["adapters"] = {"a": str(local / "checkpoints/g/output/checkpoint-5")}
    srv["steps"] = hlib.sample_steps(hlib.check_sample_plan(
        [{"out": "s.jsonl", "seed": 3, "n_items": 2, "samples": 1}]), ["a"])
    p = _box_run(box, "serve", {"run": "bad", "record": "jobs/bad/run.json", "servers": [srv], "sync": ["jobs/bad"]})
    assert p.returncode != 0 and "not the served base" in p.stdout + p.stderr
    assert not (box["dir"] / "bin.log").exists()                           # vLLM was never started


@needs_halo
def test_container_train_runs_the_checks_then_halo_and_mirrors_the_run(box, built, tmp_path, code, capsys):
    # the job file comes from the launcher itself, then runs in the box
    _launch(tmp_path, ["train", "--method", "dpo", "--dataset", str(built / "dpo.jsonl"), "--run", "dpo-a",
                       "--max-steps", "2", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    job = out["job"]
    staged = Path(out["job_dir"])
    text = json.dumps(job).replace("/job/", f"{staged}/").replace(lib.VOL, str(box["local"])).replace(
        "/opt/guard", str(ROOT))
    job = json.loads(text)
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    bucket = box["bucket"]
    r = json.loads((bucket / "checkpoints/dpo-a/run.json").read_text())
    local = box["local"]
    assert r["status"] == "ok" and r["platform"] == "huggingface-jobs" and r["job"]["hf_job_id"] == "localjob"
    assert r["command"] == f"halo launch preference/dpo {local}/checkpoints/dpo-a/config.yaml --root {HALO} --max_steps=2"
    assert r["render_check"]["problems"] == [] and r["mask_check"]["problems"] == [] and r["mask_check"]["rc"] == 0
    assert r["peak_gpu_memory_mib"] == 41000 and r["adapter_dir"].endswith("checkpoint-2")
    assert r["git"]["commit"] == code["commit"]
    got = _tree(bucket)
    assert "checkpoints/dpo-a/output/checkpoint-2/adapter_model.safetensors" in got
    assert "step" in got["checkpoints/dpo-a/train.log"].decode()
    name = Path(job["config"]["dataset"]).name
    assert got[f"datasets/{name}"] == (built / "dpo.jsonl").read_bytes()
    assert "loss" not in p.stdout                                         # trainer output stays in train.log
    # the same run again: Halo refuses a used output directory, and so does the job
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode != 0 and "is not empty" in p.stdout + p.stderr


@needs_halo
def test_container_train_refuses_when_the_mask_check_fails(box, built, tmp_path, code, capsys):
    _launch(tmp_path, ["train", "--method", "dpo", "--dataset", str(built / "dpo.jsonl"), "--run", "dpo-bad",
                       "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    text = json.dumps(out["job"]).replace("/job/", f"{out['job_dir']}/").replace(lib.VOL, str(box["local"])).replace(
        "/opt/guard", str(ROOT))
    p = _box_run(box, "train", json.loads(text), GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"),
                 FAKE_MASK_FAIL="1")
    assert p.returncode != 0 and "refusing to train" in p.stdout + p.stderr
    r = json.loads((box["bucket"] / "checkpoints/dpo-bad/run.json").read_text())
    assert r["status"] == "refused" and r["mask_check"]["problems"]
    log = box["dir"] / "bin.log"
    assert not log.exists() or not any(json.loads(x)["tool"] == "halo" for x in log.read_text().splitlines())


def _train_job(tmp_path, capsys, box, argv: list[str]) -> dict:
    """The job file the launcher writes for ``train`` ``argv``, with the container paths of the box."""
    _launch(tmp_path, ["train", *argv, "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    text = json.dumps(out["job"]).replace("/job/", f"{out['job_dir']}/").replace(lib.VOL, str(box["local"])).replace(
        "/opt/guard", str(ROOT))
    return json.loads(text)


def _halo_ran(box) -> bool:
    log = box["dir"] / "bin.log"
    return log.exists() and any(json.loads(x)["tool"] == "halo" for x in log.read_text().splitlines())


@needs_halo
def test_container_train_refuses_a_dataset_that_is_not_the_staged_one(box, built, tmp_path, code, capsys):
    job = _train_job(tmp_path, capsys, box, ["--method", "dpo", "--dataset", str(built / "dpo.jsonl"), "--run", "sha"])
    job["dataset_sha256"] = "0" * 64
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode != 0 and f"!= {'0' * 64} staged by the launcher" in p.stdout + p.stderr
    assert not _halo_ran(box) and not (box["bucket"] / "checkpoints/sha/run.json").exists()


@needs_halo
def test_container_train_refuses_rows_longer_than_the_config(box, built, tmp_path, code, capsys):
    job = _train_job(tmp_path, capsys, box, ["--method", "dpo", "--dataset", str(built / "dpo.jsonl"), "--run", "len"])
    job["config"]["max_length"] = 16
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode != 0 and "refusing to train: longest row needs max_length >= " in p.stdout + p.stderr
    r = json.loads((box["bucket"] / "checkpoints/len/run.json").read_text())
    assert r["status"] == "refused" and r["render_check"]["problems"] and "mask_check" not in r
    assert not _halo_ran(box)
    # the launcher's --skip-length-check reaches the container
    job.update({"run": "len2", "skip_length_check": True})
    job["config"]["output_dir"] = job["config"]["output_dir"].replace("/len/", "/len2/")
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


@needs_halo
def test_container_train_fails_a_run_that_leaves_no_adapter(box, built, tmp_path, code, capsys):
    job = _train_job(tmp_path, capsys, box, ["--method", "dpo", "--dataset", str(built / "dpo.jsonl"), "--run", "none"])
    halo = box["dir"] / "bin" / "halo"
    halo.write_text("#!/bin/sh\necho trained nothing\nexit 0\n")
    p = _box_run(box, "train", job, GUARD_HF_TEST_MASK_CHECK=str(FIXTURES / "fake_mask_check.py"))
    assert p.returncode == 1, p.stdout[-2000:] + p.stderr[-2000:]
    r = json.loads((box["bucket"] / "checkpoints/none/run.json").read_text())
    assert r["status"] == "failed" and r["returncode"] == 0 and r["adapter_dir"] is None


@pytest.fixture()
def grpo_box(box, tmp_path):
    """The box with its own small Halo checkout (the files the job reads and patches) and the GRPO mask-check
    stand-in, which like the real check needs the advantage method in that checkout."""
    root = tmp_path / "halo-root"
    for rel in ("halo/configs/parser.py", *[patch.path for patch in lib.HALO_PATCHES]):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HALO / rel, root / rel)
    box["env"].update({"GUARD_MODAL_TEST_HALO_ROOT": str(root), "GUARD_HF_ROOT": str(root),
                       "GUARD_HF_TEST_MASK_CHECK": str(FIXTURES / "hf_mask_check.py")})
    merged = box["local"] / "checkpoints/dpo-r6-ser/merged"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    return {**box, "halo": root}


GRPO_ARGV = ["--method", "grpo-offline", "--config", WC_CONFIG, "--max-steps", "2", "--patch-halo"]


@needs_halo
def test_container_grpo_gets_its_advantage_method_before_the_mask_check(grpo_box, built, tmp_path, code, capsys):
    # The mask check ran before the launch-time patch, on a checkout without mean_center: it exited 2 ("not an
    # advantage method of the Halo checkout") and every GRPO job refused inside the container.
    box = grpo_box
    assert not hlib.mean_center_in_fork(box["halo"])
    job = _train_job(tmp_path, capsys, box, [*GRPO_ARGV, "--dataset", str(built / "grpo.jsonl"), "--run", "g1"])
    p = _box_run(box, "train", job)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads((box["bucket"] / "checkpoints/g1/run.json").read_text())
    assert r["status"] == "ok" and [(x["name"], x["was"]) for x in r["halo_patches"]] == [
        ("mean_center_advantage_config", "pending"), ("mean_center_advantage_method", "pending")]
    assert hlib.mean_center_in_fork(box["halo"])
    mask = r["mask_check"]
    name = Path(job["config"]["dataset"]).name
    assert mask["rc"] == 0 and mask["problems"] == [] and mask["counts"]["rows"] == job["dataset_rows"]
    assert "--format grpo" in mask["command"] and mask["command"].endswith(
        f"--rowmeta {box['local']}/datasets/{name[:-len('.jsonl')]}.rowmeta.jsonl")
    assert mask["rowmeta"] == f"{box['local']}/datasets/{name[:-len('.jsonl')]}.rowmeta.jsonl"
    assert r["command"] == (f"halo launch grpo/offline {box['local']}/checkpoints/g1/config.yaml "
                            f"--root {box['halo']} --max_steps=2")
    got = _tree(box["bucket"])
    assert "checkpoints/g1/output/checkpoint-2/adapter_model.safetensors" in got
    assert {f"datasets/{n}" for n in job["dataset_sidecars"]} <= set(got)
    # a checkout that already carries the method is left alone
    job2 = {**job, "run": "g2", "patch_halo": False, "sync": ["checkpoints/g2"],
            "config": {**job["config"], "output_dir": job["config"]["output_dir"].replace("/g1/", "/g2/")}}
    p = _box_run(box, "train", job2)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads((box["bucket"] / "checkpoints/g2/run.json").read_text())
    assert r["halo_patches"] == "none: the checkout carries the advantage method"


@needs_halo
@pytest.mark.skipif(not CPU_PY.is_file() or not TOKENIZER, reason="no interpreter with Halo's dependencies, or no "
                                                                  "cached gpt-oss tokenizer")
def test_container_grpo_with_halo_own_mask_check(box, built, tmp_path, code, capsys):
    # guard.halo_mask_check itself (Halo's tokenize_offline_grpo_rows and collator, the real tokenizer) inside the
    # job body, on a copy of the Halo package: without mean_center in that copy it exits 2, so the body has to
    # bring the method in first.
    root = tmp_path / "halo-root"
    shutil.copytree(HALO / "halo", root / "halo", ignore=shutil.ignore_patterns("__pycache__"))
    merged = box["local"] / "checkpoints/dpo-r6-ser/merged"
    merged.mkdir(parents=True)
    for f in Path(TOKENIZER[-1]).parent.iterdir():
        if f.suffix in (".json", ".jinja") and f.stat().st_size < 50_000_000:
            shutil.copyfile(f, merged / f.name)
    job = _train_job(tmp_path, capsys, box, [*GRPO_ARGV, "--dataset", str(built / "grpo.jsonl"), "--run", "real"])
    env = {"GUARD_MODAL_TEST_HALO_ROOT": str(root), "GUARD_HF_ROOT": str(root), "GUARD_HF_PYTHON": str(CPU_PY)}
    p = _box_run(box, "train", {**job, "patch_halo": False}, **env)
    assert p.returncode != 0 and "is not in the Halo checkout" in p.stdout + p.stderr and not _halo_ran(box)
    job["run"], job["sync"] = "real2", ["checkpoints/real2"]
    job["config"]["output_dir"] = job["config"]["output_dir"].replace("/real/", "/real2/")
    p = _box_run(box, "train", job, **env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads((box["bucket"] / "checkpoints/real2/run.json").read_text())
    mask = r["mask_check"]
    assert r["status"] == "ok" and mask["rc"] == 0 and mask["problems"] == []
    assert mask["halo_path"] == "tokenize_offline_grpo_rows + OfflineGRPODataCollatorWithPadding"
    assert mask["counts"]["rows"] == mask["counts"]["ok"] == job["dataset_rows"]
    assert mask["counts"]["advantage_differs"] == 0 and mask["eos_tokens"] == ["<|call|>", "<|return|>"]
    assert mask["rowmeta"].endswith(".rowmeta.jsonl") and mask["token_counts"]
    assert r["render_check"]["problems"] == [] and _halo_ran(box)


@needs_halo
def test_container_grpo_refuses_without_the_advantage_method_unless_asked_to_patch(grpo_box, built, tmp_path, code,
                                                                                   capsys):
    box = grpo_box
    job = _train_job(tmp_path, capsys, box, [*GRPO_ARGV, "--dataset", str(built / "grpo.jsonl"), "--run", "g3"])
    job["patch_halo"] = False
    p = _box_run(box, "train", job)
    assert p.returncode != 0 and "advantage_method 'mean_center' is not in the Halo checkout" in p.stdout + p.stderr
    r = json.loads((box["bucket"] / "checkpoints/g3/run.json").read_text())
    assert r["status"] == "refused" and "mask_check" not in r and not hlib.mean_center_in_fork(box["halo"])
    assert not _halo_ran(box)


@needs_halo
@pytest.mark.parametrize("mode,match", [("rows", "does not end every completion in exactly one terminator"),
                                        ("config", "stand-in config problem"), ("rc", "halo_mask_check exited 3")])
def test_container_grpo_refuses_on_each_mask_check_signal(grpo_box, built, tmp_path, code, capsys, mode, match):
    box = grpo_box
    job = _train_job(tmp_path, capsys, box, [*GRPO_ARGV, "--dataset", str(built / "grpo.jsonl"), "--run", "g4"])
    p = _box_run(box, "train", job, HF_MASK_MODE=mode)
    assert p.returncode != 0 and "refusing to train" in p.stdout + p.stderr and match in p.stdout + p.stderr
    r = json.loads((box["bucket"] / "checkpoints/g4/run.json").read_text())
    assert r["status"] == "refused" and r["mask_check"]["rc"] == (3 if mode == "rc" else 0)
    assert not _halo_ran(box)


@needs_halo
def test_container_evalsh_runs_the_script_without_the_platform_environment(box, tmp_path):
    # a stand-in scripts/eval.sh that records what it was given
    guard_dir = tmp_path / "guard-dir"
    (guard_dir / "scripts").mkdir(parents=True)
    (guard_dir / "scripts" / "eval.sh").write_text(
        'out=""; args="$*"; while [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done\n'
        'mkdir -p "$out"; echo "eval.sh output line"\n'
        'python3 - "$out" "$args" <<PY\n'
        'import json, os, sys\n'
        'json.dump({"args": sys.argv[2], "env": {k: v for k, v in os.environ.items() if k.startswith(("HF_", "HUGGING", "GUARD_"))}},'
        ' open(sys.argv[1] + "/run.json", "w"))\n'
        'PY\nexit 4\n')
    job = {"run": "es", "models": f"base,{box['local']}/checkpoints/g/merged", "size": "quick", "seeds": "13",
           "efforts": "medium", "sync": ["evalsh/es", "evalsh/es.log", "evalsh/es.job.json"]}
    p = _box_run(box, "evalsh", job, GUARD_MODAL_TEST_GUARD_DIR=str(guard_dir), HF_TOKEN="hf_must_not_leak",
                 HUGGING_FACE_HUB_TOKEN="hf_must_not_leak", HF_HOME="/scratch/hf", HF_JOB_IMAGE="image:tag")
    assert p.returncode == 4, p.stdout + p.stderr                       # the script's status is the job's
    bucket = box["bucket"]
    rec = json.loads((bucket / "evalsh/es.job.json").read_text())
    out = f"{box['local']}/evalsh/es"
    assert rec["returncode"] == 4 and rec["argv"] == [
        "bash", f"{guard_dir}/scripts/eval.sh", "--model", job["models"], "--size", "quick", "--seeds", "13",
        "--efforts", "medium", "--out", out]
    seen = rec["run"]["env"]
    assert not [k for k in seen if k.startswith(("HF_", "HUGGING"))]    # no token, no cache variable of the job
    assert seen["GUARD_IMAGE"] == "image:tag" and seen["GUARD_CACHE_DIR"].endswith("/evalsh-cache")
    assert rec["run"]["args"].endswith(f"--out {out}")
    assert (bucket / "evalsh/es.log").read_text() == "eval.sh output line\n" and "eval.sh output line" not in p.stdout
    assert json.loads((bucket / "evalsh/es/run.json").read_text()) == rec["run"]


@needs_halo
def test_container_evalsh_runs_the_real_script_up_to_its_server_check(box, tmp_path):
    # scripts/eval.sh itself, in place, with its own stand-in for vllm: a server that answers under another name
    # is refused by the script, and the job reports that. No network: the model is a local directory.
    model = tmp_path / "standin"
    model.mkdir()
    (model / "mock_policy").write_text("robust")
    standin = (FIXTURES / "eval_sh" / "vllm").read_text(encoding="utf-8").split("\n", 1)[1]
    (box["dir"] / "bin" / "vllm").write_text(f"#!{sys.executable}\n{standin}", encoding="utf-8")
    job = {"run": "real", "models": str(model), "size": "quick", "seeds": "13", "efforts": "medium",
           "sync": ["evalsh/real", "evalsh/real.log", "evalsh/real.job.json"]}
    p = _box_run(box, "evalsh", job, FAKE_VLLM_NO_PLUGINS="1", FAKE_VLLM_SERVED_NAME="someone-else",
                 GUARD_PORT=str(_free_port()), GUARD_HF_SCRATCH=str(tmp_path / "scratch"), HF_TOKEN="hf_must_not_leak")
    assert p.returncode == 1, p.stdout[-2000:] + p.stderr[-2000:]
    bucket = box["bucket"]
    log = (bucket / "evalsh/real.log").read_text()
    assert "does not serve 'guard-merged'" in log and "it serves ['someone-else']" in log
    rec = json.loads((bucket / "evalsh/real.job.json").read_text())
    assert rec["returncode"] == 1 and rec["run"]["models"][0]["status"] == "server did not start"
    assert json.loads((bucket / "evalsh/real/run.json").read_text()) == rec["run"]
