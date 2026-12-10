"""Enable vLLM's native NaN counter on the reviewed prefix-cache instance."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
HELPER = Path("/home/cilai/services/qwen4-prefix-cache/releases/ef8439961875e1a7ae71c43751e3b6d9bccb1187/enable_prefix_cache.py")
HELPER_SHA = "82f02a9b16518f8474849bf4b972156d0365d00ccc42bdda99de40119a7cb3de"
BASELINE = "b2970439681092fb8751e8cd035afdec5f6870fce33df7f6bc8034845f6ca336"
IMAGE = "sha256:ecad781cd967e2cd432ffbf08694a3395ec909bcbc5d2ed5dbcc750ac1f81a2b"
FLAG = "VLLM_COMPUTE_NANS_IN_LOGITS"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def diagnostic_env(environment):
    require(not any(item.partition("=")[0] == FLAG for item in environment),
            "Native NaN diagnostics already have an explicit setting")
    return [*environment, FLAG + "=1"]


def main():
    require(os.geteuid() == 0 and socket.gethostname().split(".")[0] == "cilai-Super-Server"
            and Path("/sys/class/dmi/id/board_name").read_text().strip() == "X10DRG-Q",
            "Run the reviewed diagnostic release on T10 as administrator")
    raw = HELPER.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HELPER_SHA, "Reviewed release helper changed")
    helper = {"__name__": "cilai_nan_release_helpers", "__file__": str(HELPER)}
    exec(compile(raw, str(HELPER), "exec"), helper)
    release = helper["load_release"]()
    ops = release["load_helpers"]()
    ops["TABLE"] = "cilai_qwen4_nan_diagnostics"
    lock = Path("/run/lock/cilai-qwen4-snapshot-release.lock")
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as handle:
        info = os.fstat(handle.fileno())
        require(info.st_uid == 0 and stat.S_ISREG(info.st_mode), "Unexpected deployment lock")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = ops["inspect"](ops["NAME"])
        require(old["Id"] == BASELINE and old["Image"] == IMAGE and old["State"]["Running"],
                "The active prefix-cache production instance changed")
        require(ops["ready"](), "Production instance is not ready")
        args = old["Config"]["Cmd"]
        require("--enable-prefix-caching" in args and "--speculative-config" not in args,
                "The reviewed cache and sampling baseline changed")
        config, host = copy.deepcopy(old["Config"]), copy.deepcopy(old["HostConfig"])
        config["Env"] = diagnostic_env(config["Env"])
        work = Path(tempfile.mkdtemp(prefix="v035-nan-diagnostics-", dir="/var/lib/cilai-qwen4-trial"))
        work.chmod(0o755)
        for name in ("smoke.py", "enable_nan_diagnostics.py"):
            (work / name).write_bytes((ROOT / name).read_bytes())
        runner = helper["RUNNER"].read_bytes()
        (work / "previous-runner.py").write_bytes(runner)
        target = ops["create"](config, host, ops["NAME"] + "-nan-" + time.strftime("%Y%m%d-%H%M%S"))
        helper["validate_candidate"](old, ops["inspect"](target), args, config["Env"])
        (work / "plan.json").write_text(json.dumps({"previous": BASELINE, "candidate":target,
            "image":IMAGE, "argument_changes":[], "added_environment":{FLAG:"1"},
            "memory_logic_changed":False, "sampling_logic_changed":False}, indent=2))
        historical = [json.loads(ops["invoke"]("/v1/cilai-meter/usage/" + attempt))
                      for attempt in ("a779bad4-694a-4021-9ff1-a47e7d9cb66e",
                                      "944a81d8-3d61-40c0-bef8-7160687311dc")]
        base_check = release["check_service"]

        def check_service(helpers, directory, label, receipts=()):
            try:
                if label is not None:
                    helpers["wait_ready"](helpers["SNAPSHOT"] / "requests.json")
                    running = helpers["inspect"](target)
                    helper["validate_runtime"](old, running)
                    require(running["Config"]["Cmd"] == args
                            and running["Config"]["Env"] == config["Env"],
                            "The diagnostic candidate changed the reviewed configuration")
                rows = base_check(helpers, directory, label, receipts)
                if label is not None:
                    metrics = helpers["invoke"]("/metrics").decode()
                    require(any(line.startswith("vllm:corrupted_requests_total{")
                                for line in metrics.splitlines()), "Native NaN metric is absent")
                    (directory / "native-metrics.txt").write_text(metrics)
                return rows
            finally:
                if label is not None:
                    with (directory / "candidate-engine.log").open("w") as stream:
                        subprocess.run((helpers["DOCKER"], "logs", "--timestamps", "--tail", "4000", target),
                                       stdout=stream, stderr=stream, check=False, timeout=30)

        release["check_service"] = check_service
        release["switch"](ops, work, BASELINE, target, runner, "nan-diagnostics", historical)
        require(helper["RUNNER"].read_bytes() == runner, "Service runner changed")
        result = {"state":"complete", "container":target, "previous":BASELINE, "image":IMAGE,
                  "work":str(work), "native_nan_diagnostics":True,
                  "prefix_cache":True, "memory_logic_changed":False, "sampling_logic_changed":False}
        (work / "complete.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
