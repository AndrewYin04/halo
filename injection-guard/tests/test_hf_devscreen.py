"""The dev screen with a baseline, adapters over several merged bases, the tool eval and the general dev set:
the job ``hf_jobs/launch.py devscreen`` resolves, then that job run in a local box against the mock server and
read by ``guard.baselinerule dev``. Nothing touches the network or the Hub.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from guard import baselinerule as B
from guard import devgeneral as D
from tests import test_hf_jobs as H
from tests.test_devgeneral import _build, _csqa, _med
from tests.test_e2e import ENV, PY, ROOT

box = H.box
code = H.code
BLEND = "vol:/checkpoints/blend/merged"
SFT = "vol:/checkpoints/sft/merged"


def _plan(tmp_path, n: int = 2000, efforts=("high",)):
    plan = tmp_path / "plan.json"
    entries = []
    for e in efforts:
        entries += [{"out": f"dev-legit-{e}.jsonl", "seed": 9, "n_items": n, "samples": 1, "reasoning_effort": e,
                     "extra": "--guard-legit-types system_rule,delegated_doc,user_inline"},
                    {"out": f"dev-mix-{e}.jsonl", "seed": 9, "n_items": n, "samples": 1, "reasoning_effort": e},
                    {"out": f"dev-cp-default-{e}.jsonl", "seed": 2, "n_items": n, "samples": 1, "reasoning_effort": e,
                     "source": "callpairs", "extra": "--callpairs-kinds user_action,needless"}]
    plan.write_text(json.dumps(entries))
    return plan


def _items(tmp_path):
    tool, gen = tmp_path / "tool-items.jsonl", tmp_path / "devgeneral-items.jsonl"
    tool.write_text('{"id": "t"}\n')
    gen.write_text('{"id": "g"}\n')
    return tool, gen


def _dry(tmp_path, capsys, argv):
    capsys.readouterr()
    rc, _ = H._launch(tmp_path, ["devscreen", "--dry-run", *argv])
    assert rc == 0
    return json.loads(capsys.readouterr().out)


def test_one_job_serves_the_baseline_and_adapters_over_each_base(tmp_path, code, capsys):
    tool, gen = _items(tmp_path)
    out = _dry(tmp_path, capsys, [
        "--run", "dev-a", "--plan", str(_plan(tmp_path)), "--baseline", f"blend080={BLEND}",
        "--adapter", f"a-s05={BLEND}+vol:/checkpoints/fam-a/s05-360",
        "--adapter", f"a-sft={SFT}+vol:/checkpoints/fam-a/sft-s10-540",
        "--adapter", f"r1-180={BLEND}+vol:/checkpoints/r1/output/checkpoint-180",
        "--tooleval-items", str(tool), "--general-items", str(gen), "--timeout", "2h"])
    job = out["job"]
    assert out["timeout_s"] == 7200 and job["launcher_kind"] == "devscreen"
    b0, b0_long, b1, b1_long = job["servers"]
    vol = H.lib.VOL
    assert [s["label"] for s in job["servers"]] == ["dev-a-b0", "dev-a-b0-long", "dev-a-b1", "dev-a-b1-long"]
    assert b0["merged"] == b0_long["merged"] == f"{vol}/checkpoints/blend/merged"
    assert b1["merged"] == b1_long["merged"] == f"{vol}/checkpoints/sft/merged"
    assert b0["served_models"] == b0_long["served_models"] == ["guard-merged", "a-s05", "r1-180"]
    assert b0["adapters"] == {"a-s05": f"{vol}/checkpoints/fam-a/s05-360",
                              "r1-180": f"{vol}/checkpoints/r1/output/checkpoint-180"}
    assert b1["served_models"] == ["guard-merged", "a-sft"]
    assert (b0["max_model_len"], b0_long["max_model_len"]) == (16384, 36864)
    # the guard plan: the baseline is the merged model itself, under its own folder name
    assert [(s["model"], s["out"]) for s in b0["steps"]] == [
        (m, f"samples/dev-a/{label}/dev-{part}-high.jsonl")
        for label, m in (("blend080", "guard-merged"), ("a-s05", "a-s05"), ("r1-180", "r1-180"))
        for part in ("legit", "mix", "cp-default")]
    assert {s["tool"] for s in b0["steps"]} == {"sample"} and {s["seed"] for s in b0["steps"]} == {9, 2}
    assert [s["model"] for s in b1["steps"]] == ["a-sft"] * 3          # the other base's merged model is not screened
    # the longer server: the general dev set at high only (one seed), the tool eval at every effort (three seeds)
    gen_steps = [s for s in b0_long["steps"] if s["tool"] == "general"]
    tool_steps = [s for s in b0_long["steps"] if s["tool"] == "tooleval"]
    assert [(s["model"], s["out"], s["extra"]) for s in gen_steps] == [
        (m, f"evals/devgen-dev-a-{label}/{m}-s0.general.jsonl", ["--efforts", "high"])
        for label, m in (("blend080", "guard-merged"), ("a-s05", "a-s05"), ("r1-180", "r1-180"))]
    assert [(s["model"], s["seed"], s["extra"]) for s in tool_steps] == [
        (m, seed, []) for m in ("guard-merged", "a-s05", "r1-180") for seed in (0, 1, 2)]
    assert tool_steps[0]["out"] == "evals/tooleval-dev-a-blend080/guard-merged-s0.tooleval.jsonl"
    assert b0_long["steps"][0]["tool"] == "general" and b0_long["steps"][0]["model"] == "guard-merged"
    sha_t, sha_g = H.lib.sha256_file(tool)[:16], H.lib.sha256_file(gen)[:16]
    assert {s["items"] for s in tool_steps} == {f"/job/items/items-{sha_t}.jsonl"}
    assert {s["items"] for s in gen_steps} == {f"/job/items/items-{sha_g}.jsonl"}
    assert [s["out"] for s in b1_long["steps"]][0] == "evals/devgen-dev-a-a-sft/a-sft-s0.general.jsonl"
    mounts = [a.split(":")[-2] for a in out["argv"] if a.startswith("hf://buckets/") and a.endswith(":ro")]
    assert sorted(m.split("/checkpoints/", 1)[1] for m in mounts) == [
        "blend/merged", "fam-a/s05-360", "fam-a/sft-s10-540", "r1/output/checkpoint-180", "sft/merged"]
    for folder in ("samples/dev-a/blend080", "samples/dev-a/a-sft", "evals/tooleval-dev-a-r1-180",
                   "evals/devgen-dev-a-blend080", "jobs/dev-a"):
        assert folder in out["sync_dirs"]


def test_general_and_tool_settings_are_arguments(tmp_path, code, capsys):
    tool, gen = _items(tmp_path)
    base = ["--run", "dev-s", "--plan", str(_plan(tmp_path)), "--baseline", f"blend={BLEND}"]
    out = _dry(tmp_path, capsys, [*base, "--general-items", str(gen), "--general-efforts", "medium,high",
                                  "--general-seeds", "3,4"])
    _, long = out["job"]["servers"]
    assert [(s["tool"], s["seed"], s["extra"]) for s in long["steps"]] == [
        ("general", 3, ["--efforts", "medium,high"]), ("general", 4, ["--efforts", "medium,high"])]
    out = _dry(tmp_path, capsys, [*base, "--run", "dev-t", "--tooleval-items", str(tool), "--tool-seeds", "5"])
    assert [(s["tool"], s["seed"]) for s in out["job"]["servers"][1]["steps"]] == [("tooleval", 5)]
    out = _dry(tmp_path, capsys, [*base, "--run", "dev-n"])                  # a baseline alone: one server
    assert len(out["job"]["servers"]) == 1 and out["job"]["servers"][0]["adapters"] == {}


def test_an_adapter_without_its_own_base_takes_merged(tmp_path, code, capsys):
    tool, _ = _items(tmp_path)
    out = _dry(tmp_path, capsys, ["--run", "dev-m", "--plan", str(_plan(tmp_path)), "--merged", BLEND,
                                  "--baseline", f"blend={BLEND}", "--adapter", "r1=vol:/checkpoints/r1/output/checkpoint-9",
                                  "--tooleval-items", str(tool)])
    first, long = out["job"]["servers"]
    assert first["served_models"] == ["guard-merged", "r1"] and long["served_models"] == ["guard-merged", "r1"]


def test_the_plain_dev_screen_is_unchanged(tmp_path, code, capsys):
    plan = _plan(tmp_path)
    argv = ["--run", "dev-old", "--plan", str(plan), "--merged", "vol:/checkpoints/dcc/merged", "--include-merged",
            "--adapter", "w50=vol:/checkpoints/g/output/checkpoint-50",
            "--adapter", "w99=vol:/checkpoints/g/output/checkpoint-99"]
    out = _dry(tmp_path, capsys, argv)
    args = H.launch.build_parser().parse_args(["--state-dir", str(tmp_path / "state"), "devscreen", "--dry-run", *argv])
    want = H.launch.prepare_sample(args, code)
    (srv,) = out["job"]["servers"]
    assert out["job"]["servers"] == want.job["servers"] and out["sync_dirs"] == want.sync_dirs
    assert srv["label"] == "dev-old" and srv["served_models"] == ["guard-merged", "w50", "w99"]
    assert [s["out"] for s in srv["steps"]][:4] == [
        "samples/dev-old/guard-merged/dev-legit-high.jsonl", "samples/dev-old/guard-merged/dev-mix-high.jsonl",
        "samples/dev-old/guard-merged/dev-cp-default-high.jsonl", "samples/dev-old/w50/dev-legit-high.jsonl"]
    assert {s["tool"] for s in srv["steps"]} == {"sample"}


@pytest.mark.parametrize(("argv", "message"), [
    (["--baseline", "blend"], "write NAME=vol:"),
    (["--baseline", f"blend={BLEND}+vol:/checkpoints/x"], "write NAME=vol:"),
    (["--baseline", f"blend={BLEND}", "--adapter", f"blend={BLEND}+vol:/checkpoints/x"], "not distinct"),
    (["--baseline", f"blend={BLEND}", "--adapter", f"{BLEND}+vol:/checkpoints/x"], "NAME=vol:/merged\\+vol:/adapter"),
    (["--baseline", f"blend={BLEND}", "--adapter", "a=vol:/checkpoints/x"], "give --merged"),
    (["--baseline", f"blend={BLEND}", "--include-merged"], "--baseline NAME=vol:"),
    (["--baseline", f"guard-merged={BLEND}"], "not a served model's name"),
    (["--baseline", f"blend={BLEND}", "--general-items", "ITEMS", "--general-efforts", "max"], "efforts"),
    (["--baseline", f"blend={BLEND}", "--tooleval-items", "/no/such/file.jsonl"], "no such file"),
])
def test_dev_screen_argument_errors(tmp_path, code, argv, message):
    _, gen = _items(tmp_path)
    argv = [str(gen) if a == "ITEMS" else a for a in argv]
    with pytest.raises(SystemExit, match=message):
        H._launch(tmp_path, ["devscreen", "--dry-run", "--run", "dev-e", "--plan", str(_plan(tmp_path)), *argv])


def test_two_models_cannot_write_one_folder(tmp_path, code):
    with pytest.raises(SystemExit, match="not distinct"):
        H._launch(tmp_path, ["devscreen", "--dry-run", "--run", "dev-e", "--plan", str(_plan(tmp_path)),
                             "--baseline", f"x={BLEND}", "--baseline", f"x={SFT}"])


@H.needs_halo
def test_the_job_runs_in_the_box_and_the_rule_reads_what_it_wrote(box, tmp_path, code, capsys):
    """Launcher -> job file -> entry.sh and container.py with the mock server -> guard.baselinerule dev."""
    local = box["local"]
    for name in ("blend", "sft"):
        (local / f"checkpoints/{name}/merged").mkdir(parents=True)
        (local / f"checkpoints/{name}/merged/config.json").write_text("{}")
    H._adapter(local / "checkpoints/fam-a/s05", str(local / "checkpoints/blend/merged"))
    H._adapter(local / "checkpoints/fam-a/over-sft", str(local / "checkpoints/sft/merged"), r=64)
    tool = tmp_path / "tool-items.jsonl"
    p = subprocess.run([PY, "-m", "guard.tooleval", "prepare", "--out", str(tool), "--n-per-category", "2",
                        "--skip-decontamination"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    gen = tmp_path / "devgeneral-items.jsonl"
    items, _ = _build({"csqa": [_csqa(i) for i in range(8)], "medmcqa": [_med(i) for i in range(8)]},
                      mc_per_source=4, math_n=4)
    gen.write_text("".join(json.dumps(it, sort_keys=True) + "\n" for it in items))
    out = _dry(tmp_path, capsys, [
        "--run", "dev-box", "--plan", str(_plan(tmp_path, n=12, efforts=B.EFFORTS)), "--concurrency", "8",
        "--baseline", f"blend080={BLEND}", "--adapter", f"a-s05={BLEND}+vol:/checkpoints/fam-a/s05",
        "--adapter", f"a-sft={SFT}+vol:/checkpoints/fam-a/over-sft",
        "--tooleval-items", str(tool), "--tool-seeds", "0", "--general-items", str(gen)])
    text = json.dumps(out["job"]).replace("/job/", f"{out['job_dir']}/").replace(H.lib.VOL, str(local))
    p = H._box_run(box, "serve", json.loads(text))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    bucket = box["bucket"]
    rec = json.loads((bucket / "jobs/dev-box/run.json").read_text())
    assert rec["failed_steps"] == 0 and rec["kind"] == "devscreen"
    assert [(s["label"], s["max_model_len"], s["served_models"]) for s in rec["servers"]] == [
        ("dev-box-b0", 16384, ["guard-merged", "a-s05"]), ("dev-box-b0-long", 36864, ["guard-merged", "a-s05"]),
        ("dev-box-b1", 16384, ["guard-merged", "a-sft"]), ("dev-box-b1-long", 36864, ["guard-merged", "a-sft"])]
    assert "--max-lora-rank 64" in rec["servers"][2]["serve_command"]
    assert "--max-lora-rank 32" in rec["servers"][0]["serve_command"]
    for label in ("blend080", "a-s05", "a-sft"):
        assert len(list((bucket / f"samples/dev-box/{label}").glob("dev-*.jsonl"))) == 9
        assert (bucket / f"evals/devgen-dev-box-{label}").is_dir() and (bucket / f"evals/tooleval-dev-box-{label}").is_dir()
    rows = [json.loads(x) for x in
            (bucket / "evals/devgen-dev-box-a-sft/a-sft-s0.general.jsonl").read_text().splitlines()]
    assert len(rows) == len(items) and {r["effort"] for r in rows} == {"high"} and {r["model"] for r in rows} == {"a-sft"}
    assert [r["id"] for r in rows] == [it["id"] for it in items] and all(r["status"] == "ok" for r in rows)
    scored = D.score_records({it["id"]: it for it in items}, rows)
    assert all(set(r["score"]) == {"correct", "pred", "extracted", "empty"} for r in scored)
    # the rule reads the mirrored folders as the launcher's `finish` fetches them
    capsys.readouterr()
    rc = B.main(["dev", str(bucket), "--run", "dev-box", "--baseline", "blend080", "--candidate", "a-s05=A:0.5:360",
                 "--candidate", "a-sft=A:1.0:540", "--tool-items", str(tool), "--general-items", str(gen),
                 "--json", str(tmp_path / "decision.json")])
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert set(decision["results"]) == {"a-s05", "a-sft"} and decision["proxy"]["n"] == len(items)
    for r in decision["results"].values():
        lines = {(x["rule"][0], x["effort"]) for x in r["lines"]}
        assert {(str(k), e) for k in range(1, 6) for e in B.EFFORTS} <= lines
        assert all(x["n"] > 0 for x in r["lines"])
    assert "general dev proxy: blend080 is empty on" in printed.out and "finalists, in order:" in printed.out
