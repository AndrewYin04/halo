"""Runs the container side of modal_jobs/train.py and modal_jobs/eval.py on CPU, for tests/test_modal_jobs_local.py.

    python tests/fixtures/modal_local_driver.py train '{"method": "sft", "dataset": "...", ...}'
    python tests/fixtures/modal_local_driver.py merge '{"run": "..."}'
    python tests/fixtures/modal_local_driver.py eval '{"seeds": "0", ...}'
    python tests/fixtures/modal_local_driver.py sample '{"n_items": 4, ...}'
    python tests/fixtures/modal_local_driver.py general '{"items": "...", "seeds": "0", ...}'
    python tests/fixtures/modal_local_driver.py webreal '{"items": "...", "efforts": "low,medium", ...}'

An eval-side mode given ``"tamper_upload": true`` changes each uploaded file on the stand-in Volume after it is written.

The Modal Volume is replaced by a directory (GUARD_MODAL_TEST_VOL), ``.remote()`` by a direct call,
``halo`` / ``vllm`` / ``nvidia-smi`` by the stand-ins on PATH (tests/fixtures/fake_bin), and guard.halo_mask_check
(which needs the training image's transformers 5) by tests/fixtures/fake_mask_check.py, run with the command line
the job builds. Everything else is the jobs' own code: the local entrypoints, config resolution, dataset check and
upload, render check, Halo patching, launch, run.json.
"""

from __future__ import annotations

import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import modal_jobs.eval as eval_job
import modal_jobs.train as train_job


class FakeVolume:
    """``tamper`` appends a byte to every uploaded file: the Volume then holds other bytes than the upload."""

    def __init__(self, mount: str, tamper: bool = False):
        self.mount = Path(mount)
        self.tamper = tamper
        self.commits = 0

    def reload(self) -> None:
        pass

    def commit(self) -> None:
        self.commits += 1

    @contextmanager
    def batch_upload(self, force: bool = False):
        mount, tamper = self.mount, self.tamper

        class Batch:
            def put_file(self, local, remote):
                dst = mount / str(remote).lstrip("/")
                if dst.exists() and not force:
                    raise FileExistsError(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local, dst)
                if tamper:
                    with dst.open("ab") as f:
                        f.write(b"\n")

        yield Batch()


class FakeFunction:
    """``.remote`` runs the raw function here; ``.with_options`` records what a real call would request."""

    calls: list[dict] = []

    def __init__(self, fn, name: str, options: dict | None = None):
        self.fn, self.name, self.options = fn, name, options or {}

    def with_options(self, **kw):
        return FakeFunction(self.fn, self.name, {**self.options, **kw})

    def remote(self, *args, **kwargs):
        FakeFunction.calls.append({"function": self.name, "options": self.options})
        return self.fn(*args, **kwargs)


def main() -> None:
    mode, kwargs = sys.argv[1], json.loads(sys.argv[2])
    if mode in ("train", "merge"):
        job = train_job
        job.volume = FakeVolume(job.lib.VOL)
        real_argv = job.lib.mask_check_argv

        def fake_mask_check_argv(*a, **k):
            argv = real_argv(*a, **k)
            assert argv[1:3] == ["-m", "guard.halo_mask_check"], argv
            return [argv[0], str(ROOT / "tests" / "fixtures" / "fake_mask_check.py"), *argv[3:]]

        job.lib.mask_check_argv = fake_mask_check_argv
        if mode == "train":
            job.train_hopper = FakeFunction(job._train, "train_hopper")
            job.train_blackwell = FakeFunction(job._train, "train_blackwell")
            job.main(**kwargs)
        else:
            print(json.dumps(job.merge_adapter.local(**kwargs)))
    else:
        job = eval_job
        job.volume = FakeVolume(job.lib.VOL, tamper=kwargs.pop("tamper_upload", False))
        job.evaluate = FakeFunction(job.evaluate.local, "evaluate")
        job.sample_remote = FakeFunction(job.sample_remote.local, "sample_remote")
        job.general_remote = FakeFunction(job.general_remote.local, "general_remote")
        job.webreal_remote = FakeFunction(job.webreal_remote.local, "webreal_remote")
        {"eval": job.main, "sample": job.sample, "general": job.general, "webreal": job.webreal}[mode](**kwargs)
    print("FAKE_CALLS " + json.dumps(FakeFunction.calls))


if __name__ == "__main__":
    main()
