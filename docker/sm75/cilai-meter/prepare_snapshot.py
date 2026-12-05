# SPDX-License-Identifier: Apache-2.0
"""Prepare a read-only scheduler overlay for an upcoming vLLM 0.34.0 release."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
SCHEDULER = Path("vllm/v1/core/sched/scheduler.py")
OBSERVER = Path("vllm/cilai_request_snapshot.py")
BASES = {
    "59f3df5a65cc6dc090009470e4fae8bc4e8cae3ccca022d291fa52bbfc3291db",
    "a1f2cd1a9abd5a11ce81fc1f01727ac445340334f226dd1b59bb0774716a117b",
}


def prepare(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() not in BASES:
        raise ValueError("unverified vLLM scheduler source")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".cilai-snapshot-") as temporary:
        candidate = Path(temporary) / "overlay"
        scheduler = candidate / SCHEDULER
        scheduler.parent.mkdir(parents=True)
        scheduler.write_bytes(content)
        with (ROOT / "request-snapshot-0.34.0.patch").open("rb") as patch:
            subprocess.run(["patch", "-p1", "-F", "0", "-t", "-N"], cwd=candidate,
                           stdin=patch, check=True)
        shutil.copyfile(ROOT / "request_snapshot.py", candidate / OBSERVER)
        for relative in (SCHEDULER, OBSERVER):
            file = candidate / relative
            compile(file.read_bytes(), str(relative), "exec")
            file.chmod(0o644)
        candidate.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler_source", type=Path)
    parser.add_argument("overlay_directory", type=Path)
    args = parser.parse_args()
    prepare(args.scheduler_source, args.overlay_directory)


if __name__ == "__main__":
    main()
