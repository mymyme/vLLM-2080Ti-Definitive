"""Activate metering on the host's pinned Qwen4 container and verify it."""

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request


UNIT = "cilai-qwen4-35b-a3b.service"
NAME = "cilai-q4-240k-fp8-plain"
BASE_IMAGE = "vllm-2080ti:0.3.3-vllm0.34.0"
IMAGE_ID = "sha256:e354af901d85dbedd4fcf57fc9cec445b3a8e8793d5e4aa7aa180e81a01c887f"
ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:18940"
DOCKER = "/usr/bin/docker"
CTL = "/usr/bin/systemctl"
SNAPSHOT_TARGET = "/var/lib/cilai-model-runtime"
SNAPSHOT_NAME = "requests.json"
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
REQUEST_OBSERVER = "vllm/cilai_request_snapshot.py"
FILES = (
    "vllm/entrypoints/openai/responses/api_router.py",
    "vllm/entrypoints/openai/responses/protocol.py",
    "vllm/entrypoints/openai/responses/serving.py",
    SCHEDULER,
)


def run(*argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def output(*argv):
    return run(*argv, stdout=subprocess.PIPE).stdout.strip()


def inspect(name):
    row, = json.loads(output(DOCKER, "container", "inspect", name))
    return row


class DockerConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect("/run/docker.sock")


def create_container(config, host_config, candidate):
    payload = {**config, "HostConfig": host_config}
    version = output(DOCKER, "version", "--format", "{{.Server.APIVersion}}")
    connection = DockerConnection("localhost", timeout=10)
    try:
        connection.request(
            "POST", f"/v{version}/containers/create?name={candidate}",
            json.dumps(payload), {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            result = json.load(response)
            if response.status != 201:
                raise RuntimeError(f"Docker create failed with HTTP {response.status}")
            return result["Id"]
    finally:
        connection.close()


def verify_host():
    if (os.geteuid() != 0 or socket.gethostname().split(".")[0] != "cilai-Super-Server"
            or Path("/sys/class/dmi/id/board_name").read_text().strip() != "X10DRG-Q"
            or ROOT.stat().st_uid != 0 or ROOT.stat().st_mode & 0o022):
        raise RuntimeError("Run the verified package from a root-owned T10 directory")
    if output(DOCKER, "image", "inspect", "--format", "{{.Id}}", BASE_IMAGE) != IMAGE_ID:
        raise RuntimeError("Unexpected base image")
    if output(CTL, "is-active", UNIT) != "active":
        raise RuntimeError("Qwen4 unit is not active")


def prepare_overlay(container, *, request_snapshots=False):
    site = output(
        DOCKER, "exec", container, "/usr/bin/python3", "-c",
        "from importlib.util import find_spec; from pathlib import Path; "
        "print(Path(find_spec('vllm').origin).resolve().parent.parent)",
    )
    if (not re.fullmatch(r"/[A-Za-z0-9_./-]+/(?:dist|site)-packages", site)
            or ".." in Path(site).parts):
        raise RuntimeError(f"Unexpected vLLM package location: {site!r}")
    print(f"Validating vLLM source in {site}", flush=True)
    overlay = ROOT / "overlay"
    overlay.mkdir(mode=0o755)
    for relative in FILES:
        local = overlay / relative
        local.parent.mkdir(parents=True, exist_ok=True)
        run(DOCKER, "cp", f"{container}:{site}/{relative}", str(local))
    run("/usr/bin/sha256sum", "-c", "--strict", str(ROOT / "base.sha256"), cwd=overlay)
    with (ROOT / "vllm-0.34.0.patch").open() as patch:
        run("/usr/bin/patch", "-p1", "--fuzz=0", "--batch", "--forward", cwd=overlay, stdin=patch)
    shutil.copyfile(ROOT / "engine_meter.py", overlay / "vllm/cilai_engine_meter.py")
    snapshots = ROOT / "request-snapshot-overlay"
    if request_snapshots:
        run(sys.executable, str(ROOT / "prepare_snapshot.py"),
            str(overlay / SCHEDULER), str(snapshots))
    modules = (*FILES, "vllm/cilai_engine_meter.py")
    if request_snapshots:
        modules += (REQUEST_OBSERVER,)
    mounts = []
    for relative in modules:
        local = (snapshots if request_snapshots and relative in (SCHEDULER, REQUEST_OBSERVER)
                 else overlay) / relative
        source = local.read_text()
        compile(source, relative, "exec")
        local.chmod(0o644)
        mounts.append({"Type": "bind", "Source": str(local), "Target": f"{site}/{relative}", "ReadOnly": True})
    return mounts


def read_json(path):
    with urllib.request.urlopen(URL + path, timeout=3) as response:
        return json.load(response)


def wait_ready(*, metered):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if subprocess.run((CTL, "is-active", "--quiet", UNIT), check=False).returncode != 0:
            raise RuntimeError("Qwen4 unit exited during startup")
        try:
            rows = read_json("/v1/models")["data"]
            if any(row["id"] == "qwen4-radixark-nvfp4" and row["max_model_len"] == 240000 for row in rows):
                if not metered or read_json("/v1/cilai-meter")["profile"] == "engine-responses-v1":
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(3)
    raise RuntimeError("Qwen4 startup timed out")


def require_private_directory(path, uid):
    path = path.resolve(strict=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077 or any(path.iterdir()):
        raise RuntimeError("Request snapshots require an unused private directory owned by the engine user")
    return path


def wait_snapshot(directory):
    expected = {row["id"] for row in read_json("/v1/models")["data"]}
    path = directory / SNAPSHOT_NAME
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077 and info.st_size <= 128 * 1024:
                value = json.loads(path.read_text())
                if set(value) == {"at", "model", "requests"} and value["model"] in expected and (
                    isinstance(value["requests"], list) and time.time() - 5 <= value["at"] <= time.time() + 2
                ):
                    return
        except (OSError, TypeError, ValueError):
            pass
        time.sleep(.25)
    raise RuntimeError("Engine request snapshot did not become ready")


def activate(snapshot_directory=None):
    verify_host()
    baseline = inspect(NAME)
    config = baseline["Config"]
    args = config["Cmd"]
    old = baseline["Id"]
    if (baseline["Image"] != IMAGE_ID or config["Image"] != BASE_IMAGE
            or not baseline["State"]["Running"] or baseline["HostConfig"]["Memory"] != 40 * 1024**3
            or baseline["HostConfig"]["AutoRemove"] or "--speculative-config" in args
            or json.loads(args[args.index("--engram-config") + 1]).get("disk_offload") is not False
            or config["User"] != "1000:1000" or "--tool-call-parser" in args
            or any(env.startswith(("CILAI_ENGINE_METER_DB=", "CILAI_MODEL_RUNTIME_FILE="))
                   for env in config["Env"])):
        raise RuntimeError("Existing container does not match the validated RAM baseline")

    if snapshot_directory is not None:
        snapshot_directory = require_private_directory(snapshot_directory, int(config["User"].split(":")[0]))
    mounts = prepare_overlay(old, request_snapshots=snapshot_directory is not None)
    state = ROOT / "state"
    state.mkdir(mode=0o700)
    os.chown(state, 1000, 1000)
    target = "/var/lib/cilai-engine-meter"
    mounts.append({"Type": "bind", "Source": str(state), "Target": target})
    config["Cmd"] = [*args, "--enable-auto-tool-choice", "--tool-call-parser", "qwen4"]
    config["Env"].append(f"CILAI_ENGINE_METER_DB={target}/attempts.sqlite")
    if snapshot_directory is not None:
        mounts.append({"Type": "bind", "Source": str(snapshot_directory), "Target": SNAPSHOT_TARGET})
        config["Env"].append(f"CILAI_MODEL_RUNTIME_FILE={SNAPSHOT_TARGET}/{SNAPSHOT_NAME}")
    host_config = baseline["HostConfig"]
    host_config["Mounts"] = [*(host_config.get("Mounts") or []), *mounts]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate = f"{NAME}-meter-{stamp}"
    backup = f"{NAME}-pre-meter-{stamp}"
    new = create_container(config, host_config, candidate)

    print(f"candidate={new} baseline={old} backup={backup}", flush=True)
    try:
        run(CTL, "stop", UNIT)
        run(DOCKER, "rename", old, backup)
        run(DOCKER, "rename", new, NAME)
        run(CTL, "start", UNIT)
        wait_ready(metered=True)
        if snapshot_directory is not None:
            wait_snapshot(snapshot_directory)
        run(sys.executable, "-I", str(ROOT / "smoke.py"))
    except (Exception, KeyboardInterrupt):
        with (ROOT / "candidate-engine.log").open("w") as logs:
            subprocess.run((DOCKER, "logs", "--tail", "180", new), stdout=logs, stderr=logs, check=False)
        run(CTL, "stop", UNIT)
        if inspect(new)["Name"] == f"/{NAME}":
            run(DOCKER, "rename", new, f"{candidate}-failed")
        if inspect(old)["Name"] != f"/{NAME}":
            run(DOCKER, "rename", old, NAME)
        run(CTL, "start", UNIT)
        wait_ready(metered=False)
        print("Original Qwen4 container recovered", flush=True)
        raise
    print(f"Qwen4 metering ready. Original container retained as {backup}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-snapshot-dir", type=Path)
    activate(parser.parse_args().request_snapshot_dir)
