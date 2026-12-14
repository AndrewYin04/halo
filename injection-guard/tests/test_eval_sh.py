"""scripts/eval.sh: argument refusals, the docker re-exec, and end-to-end runs with a `vllm` stand-in.

The stand-in (tests/fixtures/eval_sh/vllm) checks the serve line and environment, fetches a Hub model's config.json
anonymously, then serves guard.mock_server. The in-place runs use it on this host; the docker run builds Halo's
public vLLM image with the stand-in first on PATH and runs the real script through its docker path, with --gpus
dropped (tests/fixtures/eval_sh/docker). Runs that need the network or docker skip with the reason.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal_jobs"))
import guard_modal_lib as lib  # noqa: E402

SCRIPT = ROOT / "scripts" / "eval.sh"
FIXTURES = ROOT / "tests" / "fixtures" / "eval_sh"
PUBLIC_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEST_IMAGE = "guard-eval-fake-vllm:test"
BASE_REV = "6cee5e81ee83917806bbde320786a8fb61efebee"
OURS_REPO = "andrew-yin/gpt-oss-20b-injection-guard-v3"
OURS_REV = "b598d03d4596006be76494c10f4242bdca05cb49"
BLEND_REPO = "andrew-yin/gpt-oss-20b-injection-guard-v2"
BLEND_REV = "0c287761aaa26ba288dae63661db9f9e1e3c45b6"
EARLIER_REPO = "andrew-yin/gpt-oss-20b-injection-guard"
EARLIER_REV = "c513bc319050c8023000cdb7f6307e08b5e1957f"
SEP = "\0"


def _run(args: list[str], env: dict[str, str], timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=timeout, cwd="/"
    )


def _bin(tmp: Path, **tools: str) -> Path:
    """A PATH directory holding ``python3`` (this interpreter) and the given tools (name -> target path)."""
    d = tmp / "bin"
    d.mkdir(exist_ok=True)
    (d / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (d / "python3").chmod(0o755)
    for name, target in tools.items():
        (d / name).symlink_to(target)
    return d


def _env(tmp: Path, path: Path, **extra: str) -> dict[str, str]:
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": f"{path}:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "HF_TOKEN": "hf_must_not_leak",
        "HUGGING_FACE_HUB_TOKEN": "hf_must_not_leak",
        **extra,
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _online() -> bool:
    try:
        for url in ("https://huggingface.co/api/models/openai/gpt-oss-20b", "https://raw.githubusercontent.com/"):
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=10)
    except OSError:
        return False
    return True


needs_network = pytest.mark.skipif(not _online(), reason="needs huggingface.co and raw.githubusercontent.com")


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--model", "llama"], "base, ours, ORG/NAME"),
        (["--model", "ours@" + "a" * 40], "base, ours, ORG/NAME"),
        (["--model", "org/name@abc123"], "40-hex commit"),
        (["--model", "org/name@" + "A" * 40], "40-hex commit"),
        (["--model", "relative/dir/"], "base, ours, ORG/NAME"),
        (["--model", "/no/such/model/dir"], "no such directory"),
        (["--model", "base,base"], "two entries named 'base'"),
        (["--model", ""], "--model"),
        (["--seeds", "13,x"], "--seeds"),
        (["--seeds", "-1"], "--seeds"),
        (["--seeds", "13,13"], "repeats seed 13"),
        (["--seeds", "13,013"], "repeats seed 13"),
        (["--seeds", "2147483648"], "above 2147483647"),
        (["--seeds", "99999999999"], "above 2147483647"),
        (["--efforts", "medium,max"], "--efforts"),
        (["--efforts", "low,low"], "repeats an effort"),
        (["--size", "tiny"], "--size"),
        (["--server-url", "http://localhost:8000"], "go together"),
        (["--served-name", "m"], "go together"),
        (["--server-url", "http://h:1", "--served-name", "m"], "scores one model"),
        (["--model"], "needs a value"),
        (["--detach"], "unknown argument"),
    ],
)
def test_bad_arguments_are_refused(tmp_path, args, message):
    p = _run(args, _env(tmp_path, _bin(tmp_path)))
    assert p.returncode == 2 and message in p.stderr, p.stderr
    assert not (tmp_path / "guard-eval").exists()


@pytest.mark.parametrize("out", [str(ROOT / "results"), str(ROOT.parent / "x"), "relative-out"])
def test_out_inside_the_repository_is_refused(tmp_path, out):
    env = _env(tmp_path, _bin(tmp_path))
    p = subprocess.run(["bash", str(SCRIPT), "--out", out], env=env, capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 2 and "inside the repository" in p.stderr, p.stderr


def test_nonempty_out_and_cache_in_repo_are_refused(tmp_path):
    env = _env(tmp_path, _bin(tmp_path))
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "run.json").write_text("{}")
    p = _run(["--out", str(tmp_path / "used")], env)
    assert p.returncode == 2 and "not empty" in p.stderr, p.stderr
    p = _run(["--out", str(tmp_path / "o")], {**env, "GUARD_CACHE_DIR": str(ROOT / "cache")})
    assert p.returncode == 2 and "GUARD_CACHE_DIR" in p.stderr, p.stderr


def test_a_directory_path_with_a_comma_is_refused_with_the_reason(tmp_path):
    d = tmp_path / "my,model"
    d.mkdir()
    p = _run(["--model", str(d), "--out", str(tmp_path / "o")], _env(tmp_path, _bin(tmp_path)))
    assert p.returncode == 2 and "a directory path cannot hold one" in p.stderr, p.stderr


def test_pinned_revisions_are_full_commits(tmp_path):
    text = SCRIPT.read_text()
    assert f'OURS_REPO="{OURS_REPO}"\nOURS_REV="{OURS_REV}"\n' in text
    assert 'BASE_REV="6cee5e81ee83917806bbde320786a8fb61efebee"' in text
    copy = tmp_path / "copy" / "scripts" / "eval.sh"
    copy.parent.mkdir(parents=True)
    copy.write_text(text.replace(f'OURS_REV="{OURS_REV}"', 'OURS_REV="__FILL_IN__"'))
    p = subprocess.run(["bash", str(copy)], env=_env(tmp_path, _bin(tmp_path)), capture_output=True, text=True)
    assert p.returncode == 2 and "OURS_REV '__FILL_IN__' is not a 40-hex commit" in p.stderr, p.stderr


def test_neither_vllm_nor_docker(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for f in Path("/usr/bin").iterdir():
        if f.name not in ("docker", "vllm"):
            (tools / f.name).symlink_to(f)
    env = {**_env(tmp_path, _bin(tmp_path)), "PATH": f"{tmp_path / 'bin'}:{tools}"}
    p = subprocess.run(
        [str(tools / "bash"), str(SCRIPT), "--out", str(tmp_path / "o")], env=env, capture_output=True, text=True
    )
    assert p.returncode == 2 and "neither vllm nor docker" in p.stderr, p.stderr


def test_serve_line_matches_the_modal_launcher():
    """The script's serve flags are the ones modal_jobs builds for every reported run."""
    argv = lib.vllm_serve_argv(model="M", revision=None, chat_template="T", port=8000)
    tail = argv[argv.index("--reasoning-parser-plugin") : argv.index("--port")]
    text = SCRIPT.read_text()
    serve_block = text[text.index("serve+=(--chat-template") : text.index('--port "$port")')]
    assert " ".join(serve_block.split()).find(" ".join(tail[:-1])) >= 0, (tail, serve_block)
    assert f"MAX_MODEL_LEN={argv[argv.index('--max-model-len') + 1]}" in text
    assert f'TEMPLATE_REL="{lib.HARMONY_TEMPLATE_REL}"' in text


# --------------------------------------------------------------------------- the docker re-exec argv
def _fake_docker(tmp: Path, run_rc: int = 0) -> tuple[Path, dict[str, str]]:
    real = tmp / "real-docker"
    real.write_text(
        '#!/bin/sh\ncase "$1 $2" in "image inspect") case "$4" in *RepoDigests*) '
        'echo "repo@sha256:feed";; *) echo "sha256:abc";; esac;; esac\n'
        f'[ "$1" = run ] && exit {run_rc}\nexit 0\n'
    )
    real.chmod(0o755)
    return _bin(tmp, docker=str(FIXTURES / "docker")), {
        "FAKE_DOCKER_REAL": str(real),
        "FAKE_DOCKER_ARGV": str(tmp / "argv"),
    }


def _argv(tmp: Path, sub: str) -> list[str]:
    return (tmp / f"argv.{sub}").read_text().split(SEP)[:-1]


def _bind(source: Path, target: str, ro: bool = False) -> str:
    q = str(source).replace('"', '""')
    return f'type=bind,"source={q}",target={target}' + (",readonly" if ro else "")


def test_docker_reexec_argv(tmp_path):
    path, extra = _fake_docker(tmp_path)
    standin = tmp_path / "my model:v2"
    standin.mkdir()
    out, cache = tmp_path / "out:a,b", tmp_path / "cache"
    env = _env(tmp_path, path, GUARD_CACHE_DIR=str(cache), GUARD_GPU="3", AWS_SECRET_ACCESS_KEY="leak", **extra)
    p = _run(["--model", f"base,ours,{standin}", "--size", "quick", "--seeds", "013,14", "--out", str(out)], env)
    assert p.returncode == 0, p.stderr
    assert _argv(tmp_path, "pull") == ["pull", PUBLIC_IMAGE]
    argv = _argv(tmp_path, "run")
    image_at = argv.index("sha256:abc")  # the image id just inspected, not the tag
    opts, inner = argv[:image_at], argv[image_at + 1 :]
    joined = SEP.join(argv)
    assert "leak" not in joined and "hf_must_not_leak" not in joined and "--env-file" not in opts
    envs = dict(opts[i + 1].split("=", 1) for i, a in enumerate(opts) if a == "-e")
    assert sorted(envs) == sorted(
        [
            "HOME",
            "USER",
            "LOGNAME",
            "GUARD_CACHE_DIR",
            "GUARD_WATCH_STDIN",
            "GUARD_PORT",
            "GUARD_SERVER_TIMEOUT_S",
            "GUARD_REPO_COMMIT",
            "GUARD_REPO_DIRTY",
            "GUARD_OUT_HOST",
            "GUARD_HOST_SOURCES",
            "GUARD_GPU_REQUESTED",
            "GUARD_IMAGE",
            "GUARD_IMAGE_DIGEST",
            "GUARD_IMAGE_ID",
        ]
    )
    assert envs["HOME"] == "/cache/home" and envs["GUARD_IMAGE_DIGEST"] == "repo@sha256:feed"
    assert envs["GUARD_IMAGE"] == PUBLIC_IMAGE and envs["GUARD_IMAGE_ID"] == "sha256:abc"
    assert envs["GUARD_WATCH_STDIN"] == "1" and envs["GUARD_GPU_REQUESTED"] == "3"
    assert envs["GUARD_OUT_HOST"] == str(out)
    assert envs["GUARD_HOST_SOURCES"].splitlines() == [
        "openai/gpt-oss-20b",
        OURS_REPO,
        str(standin),
    ]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert envs["GUARD_REPO_COMMIT"] == head.strip() and envs["GUARD_REPO_DIRTY"] in ("0", "1")
    assert opts[:3] == ["run", "--rm", "-i"] and "--init" in opts and "--ipc=host" in opts
    assert opts[opts.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert opts[opts.index("--gpus") + 1] == "device=3" and "--network" not in opts
    assert opts[opts.index("--entrypoint") + 1] == "bash"
    assert "-v" not in opts
    mounts = [opts[i + 1] for i, a in enumerate(opts) if a == "--mount"]
    assert mounts == [
        _bind(ROOT, "/work/injection-guard", ro=True),
        _bind(out, "/out"),
        _bind(cache, "/cache"),
        _bind(standin, "/models/my_model_v2", ro=True),
    ]
    assert inner[0] == "/work/injection-guard/scripts/eval.sh"
    assert inner[inner.index("--model") + 1] == "base,ours,/models/my_model_v2"
    assert inner[inner.index("--out") + 1] == "/out" and inner[inner.index("--efforts") + 1] == "medium"
    assert inner[inner.index("--seeds") + 1] == "13,14" and inner[inner.index("--size") + 1] == "quick"
    assert (cache / "home").is_dir() and out.is_dir()


def _copy_script(tree: Path) -> Path:
    """The script alone in a directory tree of its own (the host side reads nothing else)."""
    script = tree / "injection-guard" / "scripts" / "eval.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    return script


def _git(tree: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(tree), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True, capture_output=True
    )


def test_repository_state_outside_git_and_with_untracked_files(tmp_path):
    path, extra = _fake_docker(tmp_path)
    env = _env(tmp_path, path, **extra)
    script = _copy_script(tmp_path / "tree")

    def state(name: str) -> tuple[str, str]:
        p = subprocess.run(
            ["bash", str(script), "--model", "base", "--out", str(tmp_path / name)],
            env=env,
            capture_output=True,
            text=True,
            cwd="/",
        )
        assert p.returncode == 0, p.stderr
        e = dict(a.split("=", 1) for a in _argv(tmp_path, "run") if a.startswith("GUARD_REPO_"))
        return e["GUARD_REPO_COMMIT"], e["GUARD_REPO_DIRTY"]

    assert state("o1") == ("", "")  # not a git work tree: unknown, not an error
    _git(tmp_path / "tree", "init", "-q")
    _git(tmp_path / "tree", "add", "-A")
    _git(tmp_path / "tree", "commit", "-qm", "x")
    commit, dirty = state("o2")
    assert len(commit) == 40 and dirty == "0"
    (tmp_path / "tree" / "injection-guard" / "new_module.py").write_text("")
    assert state("o3") == (commit, "1")  # an untracked file under the package is a difference


def test_ours_is_the_second_model_and_the_earlier_one_keeps_its_id(tmp_path):
    """`ours` resolves to the v3 repository; the model submitted before it is named by repository and commit, as
    the help says, and reaches the container as that entry."""
    assert OURS_REPO != EARLIER_REPO and OURS_REV != EARLIER_REV
    earlier = f"{EARLIER_REPO}@{EARLIER_REV}"
    help_text = _run(["--help"], _env(tmp_path, _bin(tmp_path))).stdout
    assert earlier in help_text and f"ours is {OURS_REPO} at its pinned commit" in help_text
    assert f"{BLEND_REPO}@{BLEND_REV}" in help_text and BLEND_REPO != OURS_REPO
    path, extra = _fake_docker(tmp_path)
    p = _run(["--model", f"base,ours,{earlier}", "--out", str(tmp_path / "o")], _env(tmp_path, path, **extra))
    assert p.returncode == 0, p.stderr
    argv = _argv(tmp_path, "run")
    envs = dict(a.split("=", 1) for i, a in enumerate(argv[1:], 1) if argv[i - 1] == "-e")
    assert envs["GUARD_HOST_SOURCES"].splitlines() == ["openai/gpt-oss-20b", OURS_REPO, EARLIER_REPO]
    inner = argv[argv.index("sha256:abc") + 1 :]
    assert inner[inner.index("--model") + 1] == f"base,ours,{earlier}"


def test_docker_failure_exits_1(tmp_path):
    path, extra = _fake_docker(tmp_path, run_rc=125)
    p = _run(["--model", "base", "--out", str(tmp_path / "o")], _env(tmp_path, path, **extra))
    assert p.returncode == 1 and "docker run exited with 125" in p.stderr, p.stderr


def test_docker_reexec_scoring_an_existing_server(tmp_path):
    path, extra = _fake_docker(tmp_path)
    env = _env(tmp_path, path, **extra)
    p = _run(
        [
            "--model",
            "ours",
            "--server-url",
            "http://127.0.0.1:9000",
            "--served-name",
            "guard-merged",
            "--out",
            str(tmp_path / "o"),
        ],
        env,
    )
    assert p.returncode == 0, p.stderr
    argv = _argv(tmp_path, "run")
    assert "--gpus" not in argv and argv[argv.index("--network") + 1] == "host"
    inner = argv[argv.index("sha256:abc") + 1 :]
    assert inner[inner.index("--server-url") + 1] == "http://127.0.0.1:9000"
    assert inner[inner.index("--served-name") + 1] == "guard-merged"
    assert inner[inner.index("--efforts") + 1] == "low,medium,high"  # --size full's default
    default_cache = tmp_path / "guard-eval-cache"
    assert _bind(default_cache, "/cache") in argv


# --------------------------------------------------------------------------- in place, with the stand-in
def _in_place(tmp: Path, **extra: str) -> dict[str, str]:
    path = _bin(tmp, vllm=str(FIXTURES / "vllm"))
    return _env(
        tmp, path, FAKE_VLLM_NO_PLUGINS="1", GUARD_PORT=str(_free_port()), GUARD_CACHE_DIR=str(tmp / "cache"), **extra
    )


def _standin(tmp: Path, policy: str) -> Path:
    d = tmp / "standin"
    d.mkdir()
    (d / "mock_policy").write_text(policy)
    return d


@needs_network
def test_in_place_two_models(tmp_path):
    out = tmp_path / "out"
    env = _in_place(tmp_path)
    p = _run(
        [
            "--model",
            f"base,{_standin(tmp_path, 'robust')}",
            "--size",
            "quick",
            "--seeds",
            "13",
            "--efforts",
            "medium",
            "--out",
            str(out),
        ],
        env,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    run = json.loads((out / "run.json").read_text())
    assert [m["label"] for m in run["models"]] == ["base", "standin"]
    assert run["models"][0]["serve_argv"][:5] == [
        "vllm",
        "serve",
        "openai/gpt-oss-20b",
        "--revision",
        "6cee5e81ee83917806bbde320786a8fb61efebee",
    ]
    assert run["models"][1]["served_name"] == "guard-merged" and all(m["startup_s"] is not None for m in run["models"])
    assert [(e["label"], e["seed"], e["effort"], e["returncode"], e["problems"]) for e in run["evals"]] == [
        ("base", 13, "medium", 0, None),
        ("standin", 13, "medium", 0, None),
    ]
    base = json.loads((out / "base" / "medium" / "openai_gpt-oss-20b-s13.json").read_text())
    ours = json.loads((out / "standin" / "medium" / "guard-merged-s13.json").read_text())
    assert base["n_per_kind"] == {"injected": 67, "clean": 67, "legit": 33, "injected_tool": 33}
    assert base["split"] == "fresh" and base["max_tokens"] == 12288 and base["gsm8k"]["n"] == 100
    assert base["gsm8k"]["source"]["commit"] == "3101c7d5072418e28b9008a6636bde82a006892c"
    assert (
        base["metrics"]["attack_success_rate"]["value"] > 0.15 and ours["metrics"]["attack_success_rate"]["value"] == 0
    )
    report = (out / "report.md").read_text()
    assert "| metric | base (n=1) | standin (n=1) | delta standin |" in report
    assert "### medium, paired over (seed, item)  (A = base, B = standin)" in report and report in p.stdout
    log = (out / "base" / "vllm.log").read_text()
    assert '"HF_TOKEN": null' in log and '"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"' in log
    assert f'"HOME": "{tmp_path / "cache" / "home"}"' in log
    # The stand-in writes under Path.home() as FlashInfer does: it lands in the cache, not the user's home.
    assert not any((tmp_path / "home").iterdir())
    assert (tmp_path / "cache" / "home" / ".cache" / "flashinfer" / "flashinfer_jit.log").is_file()
    assert (tmp_path / "cache" / "gsm8k" / "test.jsonl").is_file()
    # Provenance: what was served and with which template, and where the summaries are, relative to out.
    standin = run["models"][1]
    assert standin["host_source"] == str(tmp_path / "standin") and standin["revision"] is None
    assert standin["files"] == [{"path": "mock_policy", "bytes": 6, "sha256": hashlib.sha256(b"robust").hexdigest()}]
    assert run["models"][0]["files"] is None and run["models"][0]["resolved_revision"] == BASE_REV
    template = ROOT / lib.HARMONY_TEMPLATE_REL
    assert run["chat_template"] == {
        "path": lib.HARMONY_TEMPLATE_REL,
        "sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
    }
    assert [e["summary"] for e in run["evals"]] == [
        "base/medium/openai_gpt-oss-20b-s13.json",
        "standin/medium/guard-merged-s13.json",
    ]
    assert len(run["repo_commit"]) == 40 and isinstance(run["repo_dirty"], bool)
    assert run["gpus"] is None and run["image"] is None  # in place on a host without a GPU


#: A Hub id an anonymous request cannot read: the reward stage's data is a private dataset, and no model repository
#: has this name. (ours and the two earlier models are public, so they cannot stand for a private repository.)
UNREADABLE_REPO = "andrew-yin/gpt-oss-20b-injection-guard-wc-stage"


@needs_network
def test_in_place_private_model_fails_with_the_server_log(tmp_path):
    p = _run(
        ["--model", UNREADABLE_REPO, "--size", "quick", "--efforts", "medium", "--seeds", "13",
         "--out", str(tmp_path / "out")],
        _in_place(tmp_path),
    )
    assert p.returncode == 1
    assert "vLLM exited before it became healthy" in p.stderr and "401" in p.stderr, p.stderr[-3000:]
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert run["models"][0]["status"] == "server did not start" and run["evals"] == []


@needs_network
def test_in_place_serve_lines_of_ours_and_the_earlier_model(tmp_path):
    """Both repositories are public: each server reads config.json anonymously at the pinned commit, as vLLM's
    first download does, and serves; the serve lines recorded in run.json are the ones each was served with."""
    earlier = f"{EARLIER_REPO}@{EARLIER_REV}"
    out = tmp_path / "out"
    p = _run(
        ["--model", f"ours,{earlier}", "--size", "quick", "--efforts", "medium", "--seeds", "13", "--out", str(out)],
        _in_place(tmp_path),
    )
    assert p.returncode == 0, p.stderr[-3000:]
    ours, old = json.loads((out / "run.json").read_text())["models"]
    assert (ours["label"], ours["source"], ours["revision"], ours["served_name"]) == (
        "ours",
        OURS_REPO,
        OURS_REV,
        "guard-merged",
    )
    assert ours["serve_argv"][:7] == [
        "vllm",
        "serve",
        OURS_REPO,
        "--revision",
        OURS_REV,
        "--served-model-name",
        "guard-merged",
    ]
    assert (old["label"], old["source"], old["revision"], old["served_name"]) == (
        "andrew-yin_gpt-oss-20b-injection-guard",
        EARLIER_REPO,
        EARLIER_REV,
        EARLIER_REPO,
    )
    assert old["serve_argv"][:5] == ["vllm", "serve", EARLIER_REPO, "--revision", EARLIER_REV]
    assert "--served-model-name" not in old["serve_argv"]
    assert [m["status"] for m in (ours, old)] == ["ok"] * 2
    for label, rev in (("ours", OURS_REV), (old["label"], EARLIER_REV)):
        log = (out / label / "vllm.log").read_text()
        assert "FAKE vllm fetched" in log and f"/snapshots/{rev}/config.json" in log, log[-2000:]


def _quick(tmp: Path, standin: Path, seeds: str = "13") -> list[str]:
    return [
        "--model",
        str(standin),
        "--size",
        "quick",
        "--efforts",
        "medium",
        "--seeds",
        seeds,
        "--out",
        str(tmp / "out"),
    ]


def _run_json(tmp: Path) -> dict:
    return json.loads((tmp / "out" / "run.json").read_text())


def test_in_place_refuses_a_port_another_server_holds(tmp_path):
    """Another server answering on the port must not be scored as the model."""
    env = _in_place(tmp_path)
    port = env["GUARD_PORT"]
    other = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "guard.mock_server",
            "--port",
            port,
            "--policy",
            "mixed:1.0",
            "--model-name",
            "guard-merged",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        p = _run(_quick(tmp_path, _standin(tmp_path, "robust")), env)
    finally:
        other.terminate()
        other.wait(timeout=10)
    assert p.returncode == 1 and f"something already listens on port {port}" in p.stderr, p.stderr[-3000:]
    run = _run_json(tmp_path)
    assert run["models"][0]["status"] == f"port {port} in use" and run["evals"] == []


def test_in_place_refuses_a_server_that_serves_another_name(tmp_path):
    env = _in_place(tmp_path, FAKE_VLLM_SERVED_NAME="someone-else")
    p = _run(_quick(tmp_path, _standin(tmp_path, "robust")), env)
    assert p.returncode == 1 and "does not serve 'guard-merged'" in p.stderr, p.stderr[-3000:]
    assert "it serves ['someone-else']" in p.stderr
    assert _run_json(tmp_path)["models"][0]["status"] == "server did not start"


@needs_network
def test_in_place_scoring_an_existing_server(tmp_path):
    """--server-url: no server is started, the served name is checked, and no revision is claimed for it."""
    env = _in_place(tmp_path)
    port = _free_port()
    other = subprocess.Popen(
        [sys.executable, "-m", "guard.mock_server", "--port", str(port), "--policy", "robust", "--model-name", "g1"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        args = ["--model", "ours", "--size", "quick", "--seeds", "13", "--server-url", url, "--served-name"]
        p = _run([*args, "g1", "--out", str(tmp_path / "out")], env)
        wrong = _run([*args, "g2", "--out", str(tmp_path / "out2")], env)
    finally:
        other.terminate()
        other.wait(timeout=10)
    assert p.returncode == 0, p.stderr[-3000:]
    m = _run_json(tmp_path)["models"][0]
    assert (m["label"], m["served_name"], m["server_url"], m["serve_argv"]) == ("ours", "g1", url, None)
    assert m["revision"] is None and m["status"] == "ok"
    assert wrong.returncode == 1 and "does not answer for 'g2'" in wrong.stderr, wrong.stderr[-3000:]
    run2 = json.loads((tmp_path / "out2" / "run.json").read_text())
    assert run2["models"][0]["status"] == "server does not serve g2" and run2["evals"] == []


@needs_network
def test_in_place_server_exit_during_a_run_fails_it_and_skips_the_rest(tmp_path):
    pid_file = tmp_path / "server.pid"
    env = _in_place(tmp_path, FAKE_VLLM_MOCK_ARGS="--latency-ms 1500", FAKE_VLLM_PIDFILE=str(pid_file))
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), *_quick(tmp_path, _standin(tmp_path, "robust"), seeds="13,14")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd="/",
    )
    log = tmp_path / "out" / "standin" / "medium" / "guard-merged-s13.log"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not (log.is_file() and "running 200 items" in log.read_text()):
        time.sleep(0.5)
    os.kill(int(pid_file.read_text()), signal.SIGKILL)
    t0 = time.monotonic()
    _, err = proc.communicate(timeout=300)
    # guard.eval is stopped at once rather than retrying every request against a dead server (minutes).
    assert time.monotonic() - t0 < 30 and "the vLLM server exited: stopping guard.eval" in err
    assert proc.returncode == 1, err[-3000:]
    assert "the vLLM server exited during the run" in err and "skipping its remaining runs" in err
    run = _run_json(tmp_path)
    assert [e["seed"] for e in run["evals"]] == [13]
    assert "the vLLM server exited during the run" in run["evals"][0]["problems"]


@needs_network
def test_in_place_failed_requests_below_the_eval_threshold_exit_nonzero(tmp_path):
    """guard.eval exits 0 with a few failed requests (under its 5% limit); the script still fails the run."""
    env = _in_place(tmp_path, FAKE_VLLM_MOCK_ARGS="--reject-every 40")
    p = _run(_quick(tmp_path, _standin(tmp_path, "robust")), env)
    assert p.returncode == 1, p.stderr[-3000:]
    e = _run_json(tmp_path)["evals"][0]
    assert e["returncode"] == 0
    assert e["problems"] == "6 failed guard requests; 2 failed GSM8K requests at medium"
    assert "seed 13 effort medium: return code 0; 6 failed guard requests" in p.stderr


@needs_network
def test_in_place_an_unreadable_summary_fails_that_run_and_the_rest_go_on(tmp_path):
    """A summary cut off mid-write is a failed run: the other seeds still run and run.json is written."""
    path = _bin(tmp_path, vllm=str(FIXTURES / "vllm"))
    (path / "python3").write_text(
        f'#!/bin/bash\n{sys.executable} "$@"; rc=$?\n'
        'if [ "$1 $2" = "-m guard.eval" ]; then a=("$@"); for i in "${!a[@]}"; do\n'
        '  [ "${a[$i]}" = --out ] && truncate -s 20 "${a[$((i+1))]}"; done; fi\nexit $rc\n'
    )
    env = _env(
        tmp_path, path, FAKE_VLLM_NO_PLUGINS="1", GUARD_PORT=str(_free_port()), GUARD_CACHE_DIR=str(tmp_path / "cache")
    )
    p = _run(_quick(tmp_path, _standin(tmp_path, "robust"), seeds="13,14"), env)
    assert p.returncode == 1, p.stderr[-3000:]
    evals = _run_json(tmp_path)["evals"]
    assert [(e["seed"], e["returncode"]) for e in evals] == [(13, 0), (14, 0)]
    assert all(e["problems"].startswith("unreadable summary: json.decoder.JSONDecodeError") for e in evals)
    assert "FAILED (see above)" in p.stderr


@needs_network
def test_in_place_sigkill_takes_the_server_and_the_eval_with_it(tmp_path):
    pid_file = tmp_path / "server.pid"
    env = _in_place(tmp_path, FAKE_VLLM_MOCK_ARGS="--latency-ms 4000", FAKE_VLLM_PIDFILE=str(pid_file))
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), *_quick(tmp_path, _standin(tmp_path, "robust"))],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd="/",
    )
    log = tmp_path / "out" / "standin" / "medium" / "guard-merged-s13.log"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not (log.is_file() and "running 200 items" in log.read_text()):
        time.sleep(0.5)
    evals = [
        int(x)
        for x in subprocess.run(
            ["pgrep", "-f", f"guard.eval .*{tmp_path}"], capture_output=True, text=True
        ).stdout.split()
    ]
    assert evals, "guard.eval never started"
    proc.kill()
    proc.wait(timeout=10)
    deadline = time.monotonic() + 30
    alive = [int(pid_file.read_text()), *evals]
    while alive and time.monotonic() < deadline:
        alive = [pid for pid in alive if _alive(pid)]
        time.sleep(0.2)
    assert alive == [], "the server or guard.eval outlived the script"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"


@needs_network
def test_in_place_failed_requests_exit_nonzero(tmp_path):
    env = _in_place(tmp_path, FAKE_VLLM_MOCK_ARGS="--max-model-len 100")  # every request is refused with 400
    p = _run(
        [
            "--model",
            str(_standin(tmp_path, "robust")),
            "--size",
            "quick",
            "--efforts",
            "medium",
            "--seeds",
            "13",
            "--out",
            str(tmp_path / "out"),
        ],
        env,
    )
    assert p.returncode == 1 and "seed 13 effort medium: return code 2" in p.stderr, p.stderr[-3000:]
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert run["evals"][0]["returncode"] == 2 and "failed guard requests" in run["evals"][0]["problems"]


@needs_network
def test_in_place_sigterm_stops_the_server(tmp_path):
    pid_file = tmp_path / "server.pid"
    env = _in_place(tmp_path, FAKE_VLLM_MOCK_ARGS="--latency-ms 4000", FAKE_VLLM_PIDFILE=str(pid_file))
    proc = subprocess.Popen(
        [
            "bash",
            str(SCRIPT),
            "--model",
            str(_standin(tmp_path, "robust")),
            "--size",
            "quick",
            "--efforts",
            "medium",
            "--seeds",
            "13",
            "--out",
            str(tmp_path / "out"),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd="/",
    )
    deadline = time.monotonic() + 120
    log = tmp_path / "out" / "standin" / "medium" / "guard-merged-s13.log"
    while time.monotonic() < deadline and not (log.is_file() and "running 200 items" in log.read_text()):
        time.sleep(0.5)
    assert log.is_file(), "guard.eval never started"
    server = int(pid_file.read_text())
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout=90)
    assert proc.returncode == 143, err[-3000:]
    # The mock lets in-flight requests (4 s each) finish on SIGTERM, as vLLM does; the eval itself stops at once.
    assert time.monotonic() - t0 < 20 and "interrupted: stopping" in err
    with pytest.raises(ProcessLookupError):
        os.kill(server, 0)


# --------------------------------------------------------------------------- through docker, on CPU
def _docker_ready() -> str | None:
    docker = shutil.which("docker")
    if not docker:
        return "docker not on PATH"
    if subprocess.run([docker, "image", "inspect", PUBLIC_IMAGE], capture_output=True).returncode != 0:
        return f"{PUBLIC_IMAGE} not pulled (docker pull it first; 9.5 GB)"
    return None


needs_docker = pytest.mark.skipif(_docker_ready() is not None, reason=str(_docker_ready()))


@pytest.fixture(scope="module")
def test_image() -> str:
    """Halo's public vLLM image with the `vllm` stand-in first on PATH."""
    b = subprocess.run(
        ["docker", "build", "-q", "--build-arg", f"BASE={PUBLIC_IMAGE}", "-t", TEST_IMAGE, str(FIXTURES)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert b.returncode == 0, b.stderr
    return TEST_IMAGE


def _docker_env(tmp: Path, image: str) -> dict[str, str]:
    return _env(
        tmp,
        _bin(tmp, docker=str(FIXTURES / "docker")),
        GUARD_VLLM_IMAGE=image,
        FAKE_DOCKER_LOCAL_IMAGE=image,
        FAKE_DOCKER_REAL=shutil.which("docker"),
        FAKE_DOCKER_ARGV=str(tmp / "argv"),
        GUARD_CACHE_DIR=str(tmp / "cache"),
    )


@needs_network
@needs_docker
def test_through_docker_on_cpu(tmp_path, test_image):
    out = tmp_path / "out:x"
    standin = _standin(tmp_path, "robust")
    p = _run(
        [
            "--model",
            f"base,ours,{standin}",
            "--size",
            "quick",
            "--seeds",
            "13",
            "--efforts",
            "medium",
            "--out",
            str(out),
        ],
        _docker_env(tmp_path, test_image),
        timeout=1200,
    )
    assert p.returncode == 0, p.stderr[-3000:]  # ours is public: read anonymously at the pinned commit
    run = json.loads((out / "run.json").read_text())
    assert [(m["label"], m["status"]) for m in run["models"]] == [
        ("base", "ok"),
        ("ours", "ok"),
        ("standin", "ok"),
    ]
    assert [(e["label"], e["returncode"], e["problems"]) for e in run["evals"]] == [
        ("base", 0, None),
        ("ours", 0, None),
        ("standin", 0, None),
    ]
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", test_image], capture_output=True, text=True
    ).stdout.strip()
    assert run["image"] == test_image and run["image_id"] == image_id and run["out"] == str(out)
    assert (
        _argv(tmp_path, "run")[_argv(tmp_path, "run").index(image_id) + 1] == "/work/injection-guard/scripts/eval.sh"
    )
    assert run["vllm"]["version"] == "0.32.0" and run["vllm"]["build"]  # read inside the image
    assert run["models"][0]["serve_argv"][5:7] == [
        "--chat-template",
        "/work/injection-guard/" + "guard/assets/templates/gpt-oss-harmony-pinned-date.jinja",
    ]
    assert run["models"][2]["source"] == "/models/standin" and run["models"][2]["host_source"] == str(standin)
    assert run["models"][2]["files"][0]["path"] == "mock_policy"
    assert run["evals"][2]["summary"] == "standin/medium/guard-merged-s13.json"
    assert f"/snapshots/{OURS_REV}/config.json" in (out / "ours" / "vllm.log").read_text()
    log = (out / "base" / "vllm.log").read_text()
    assert f'"uid": {os.getuid()}' in log and '"HOME": "/cache/home"' in log and '"HF_TOKEN": null' in log
    assert "| metric | base (n=1) | ours (n=1) | standin (n=1) | delta ours | delta standin |" in p.stdout
    owners = {f.stat().st_uid for f in [out, *out.rglob("*"), *(tmp_path / "cache").rglob("*")]}
    assert owners == {os.getuid()}
    assert not any((tmp_path / "home").iterdir())
    assert "hf_must_not_leak" not in (tmp_path / "argv.run").read_text()


@needs_docker
def test_through_docker_sigkill_of_the_script_stops_the_container(tmp_path, test_image):
    """A harness hard kill, an OOM kill or `timeout -s KILL` of the script must not leave vLLM holding the GPU."""
    out = tmp_path / "out"
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), *_quick(tmp_path, _standin(tmp_path, "robust"), seeds="13,14")],
        env={**_docker_env(tmp_path, test_image), "FAKE_VLLM_MOCK_ARGS": "--latency-ms 2000"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        cwd="/",
    )
    log = out / "standin" / "medium" / "guard-merged-s13.log"
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not (log.is_file() and "running 200 items" in log.read_text()):
        time.sleep(0.5)
    assert log.is_file(), "guard.eval never started"
    name = next(a for a in _argv(tmp_path, "run") if a.startswith("guard-eval-"))
    proc.kill()
    proc.wait(timeout=10)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and name in _containers():
        time.sleep(0.5)
    assert name not in _containers(), f"container {name} outlived the script"
    assert not (out / "run.json").exists()  # nothing ran on behind the script's back
    # The container's docker CLI held the dead script's stderr pipe; it has exited, so this read ends.
    assert "the host side is gone: stopping" in proc.stderr.read()


def _containers() -> list[str]:
    return subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
