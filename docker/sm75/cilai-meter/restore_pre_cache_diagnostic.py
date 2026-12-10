"""Restore the validated pre-cache profile with the native NaN counter retained."""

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
ACTIVE = "e35c8989e7881cb03aedd26c7463304836f05aac5bcbe7b0c8a163fa3ec0b3ea"
BASELINE = "908a295d68fe73f1a2429b07fbcc7239ef00b6115010f74e7f75a7c3708e792c"
IMAGE = "sha256:ecad781cd967e2cd432ffbf08694a3395ec909bcbc5d2ed5dbcc750ac1f81a2b"
FLAG = "VLLM_COMPUTE_NANS_IN_LOGITS"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def verify_baseline(old):
    args = old["Config"]["Cmd"]
    require(old["Id"] == BASELINE and old["Image"] == IMAGE and not old["State"]["Running"],
            "The saved pre-cache baseline differs")
    expected = {"--max-model-len":"240000", "--max-num-seqs":"6", "--kv-cache-dtype":"fp8",
                "--tensor-parallel-size":"2", "--max-num-batched-tokens":"2048"}
    require(all(args.count(k) == 1 and args[args.index(k)+1] == v for k,v in expected.items()),
            "Saved baseline model capabilities differ")
    require("--no-enable-prefix-caching" in args and "--enable-prefix-caching" not in args
            and "--speculative-config" not in args, "Saved baseline sampling or cache mode differs")
    keys = {x.partition("=")[0] for x in old["Config"]["Env"]}
    require(not keys.intersection({FLAG,"VLLM_DISTRIBUTED_USE_SPLIT_GROUP",
                                   "NCCL_COMM_SPLIT_SHARE_RESOURCES"}),
            "Saved baseline already contains a diagnostic or communication override")


def main():
    require(os.geteuid() == 0 and socket.gethostname().split(".")[0] == "cilai-Super-Server"
            and Path("/sys/class/dmi/id/board_name").read_text().strip() == "X10DRG-Q",
            "Run the reviewed comparison release on T10 as administrator")
    raw = HELPER.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HELPER_SHA, "Reviewed helper changed")
    helper = {"__name__":"cilai_pre_cache_helpers", "__file__":str(HELPER)}
    exec(compile(raw,str(HELPER),"exec"),helper)
    release = helper["load_release"]()
    ops = release["load_helpers"]()
    ops["TABLE"] = "cilai_qwen4_pre_cache_diagnostic"
    lock = Path("/run/lock/cilai-qwen4-snapshot-release.lock")
    with os.fdopen(os.open(lock,os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,0o600),"w") as handle:
        info = os.fstat(handle.fileno())
        require(info.st_uid == 0 and stat.S_ISREG(info.st_mode), "Unexpected deployment lock")
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = ops["inspect"](ops["NAME"])
        require(active["Id"] == ACTIVE and active["Image"] == IMAGE and active["State"]["Running"],
                "Active diagnostic instance changed")
        require(ops["ready"](), "Active instance is not ready")
        old = ops["inspect"](BASELINE)
        verify_baseline(old)
        config,host = copy.deepcopy(old["Config"]),copy.deepcopy(old["HostConfig"])
        config["Env"].append(FLAG+"=1")
        work = Path(tempfile.mkdtemp(prefix="v035-pre-cache-diagnostic-",dir="/var/lib/cilai-qwen4-trial"))
        work.chmod(0o755)
        for name in ("smoke.py","restore_pre_cache_diagnostic.py"):
            (work/name).write_bytes((ROOT/name).read_bytes())
        runner = helper["RUNNER"].read_bytes()
        (work/"previous-runner.py").write_bytes(runner)
        target = ops["create"](config,host,ops["NAME"]+"-pre-cache-"+time.strftime("%Y%m%d-%H%M%S"))
        helper["validate_candidate"](old,ops["inspect"](target),config["Cmd"],config["Env"])
        plan = {"previous":ACTIVE,"saved_baseline":BASELINE,"candidate":target,"image":IMAGE,
                "prefix_cache":False,"max_num_batched_tokens":2048,"native_nan_diagnostics":True,
                "memory_logic_changed":False,"sampling_logic_changed":False}
        (work/"plan.json").write_text(json.dumps(plan,indent=2))
        historical = [json.loads(ops["invoke"]("/v1/cilai-meter/usage/"+attempt))
                      for attempt in ("a192544f-dd8d-4d25-9a41-fd90454ca6db",
                                      "85e8c635-d3cc-49c8-b2e5-6e34d083aabf")]
        base_check = release["check_service"]

        def check_service(helpers,directory,label,receipts=()):
            try:
                if label is not None:
                    helpers["wait_ready"](helpers["SNAPSHOT"]/"requests.json")
                    started = helpers["inspect"](target)
                    helper["validate_runtime"](old,started)
                    require(started["Config"]["Cmd"] == config["Cmd"]
                            and started["Config"]["Env"] == config["Env"], "Comparison configuration differs")
                rows = base_check(helpers,directory,label,receipts)
                if label is not None:
                    metrics = helpers["invoke"]("/metrics").decode()
                    require(any(x.startswith("vllm:corrupted_requests_total{") for x in metrics.splitlines()),
                            "Native NaN metric is absent")
                    (directory/"native-metrics.txt").write_text(metrics)
                return rows
            finally:
                if label is not None:
                    with (directory/"candidate-engine.log").open("w") as stream:
                        subprocess.run((helpers["DOCKER"],"logs","--timestamps","--tail","4000",target),
                                       stdout=stream,stderr=stream,check=False,timeout=30)

        release["check_service"] = check_service
        release["switch"](ops,work,ACTIVE,target,runner,"pre-cache-diagnostic",historical)
        require(helper["RUNNER"].read_bytes() == runner,"Service runner changed")
        result = {**plan,"state":"complete","container":target,"work":str(work)}
        (work/"complete.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
