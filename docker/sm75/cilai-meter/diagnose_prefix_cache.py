"""Read-only diagnostics for the failed, pinned T10 prefix-cache candidate."""

import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile

BASELINE = "908a295d68fe73f1a2429b07fbcc7239ef00b6115010f74e7f75a7c3708e792c"
CANDIDATE = "4393e816e43737b048a688482446e8bb2db1d192bbfe7b389320575b75aeb568"
DOCKER = "/usr/bin/docker"


def output(*args):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=True, timeout=30).stdout


def main():
    if (os.geteuid() != 0 or socket.gethostname().split(".")[0] != "cilai-Super-Server"
            or Path("/sys/class/dmi/id/board_name").read_text().strip() != "X10DRG-Q"):
        raise RuntimeError("Run the read-only diagnostic on T10 as administrator")
    old, candidate = (json.loads(output(DOCKER, "inspect", identifier))[0]
                      for identifier in (BASELINE, CANDIDATE))
    if old["Id"] != BASELINE or candidate["Id"] != CANDIDATE or candidate["State"]["Running"]:
        raise RuntimeError("The pinned failed candidate changed or is running")
    directory = Path(tempfile.mkdtemp(prefix="prefix-cache-diagnostic-",
                                     dir="/var/lib/cilai-qwen4-trial"))
    directory.chmod(0o755)

    def save(name, value):
        path = directory / name
        path.write_text(value)
        path.chmod(0o644)

    host_keys = ("Runtime", "DeviceRequests", "Devices", "DeviceCgroupRules", "Privileged",
                 "CapAdd", "CapDrop", "SecurityOpt", "UsernsMode", "IpcMode", "ShmSize",
                 "Memory", "MemorySwap", "Ulimits", "NetworkMode", "CgroupnsMode")
    comparison = {
        "baseline": BASELINE, "candidate": CANDIDATE,
        "same_image": old["Image"] == candidate["Image"],
        "same_environment": old["Config"]["Env"] == candidate["Config"]["Env"],
        "same_mounts": old["Mounts"] == candidate["Mounts"],
        "baseline_state": old["State"], "candidate_state": candidate["State"],
        "baseline_args": old["Config"]["Cmd"], "candidate_args": candidate["Config"]["Cmd"],
        "host_config_different_keys": sorted(key for key in old["HostConfig"]
            if old["HostConfig"][key] != candidate["HostConfig"].get(key)),
        "host_config": {key: {"baseline": old["HostConfig"].get(key),
                              "candidate": candidate["HostConfig"].get(key)} for key in host_keys},
    }
    save("container-comparison.json", json.dumps(comparison, indent=2) + "\n")
    save("candidate-full.log", output(DOCKER, "logs", "--timestamps", "--tail", "4000", CANDIDATE))
    kernel = output("/usr/bin/journalctl", "-k", "--no-pager", "--utc",
                    "--since", "2026-12-10 07:10:00 UTC", "--until", "2026-12-10 07:25:00 UTC")
    relevant = [line for line in kernel.splitlines()
                if any(word in line.lower() for word in ("nvrm", "nvidia", "denied", "seccomp", "oom"))]
    save("kernel-gpu.log", "\n".join(relevant[-200:]) + "\n")
    print(json.dumps({"state": "diagnostic-complete", "directory": str(directory),
                      "services_changed": False}), flush=True)


if __name__ == "__main__":
    main()
