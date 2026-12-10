"""Enable native prefix caching on the pinned Qwen4 v0.3.5 production instance."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
RELEASE = Path("/home/cilai/services/qwen4-sm75-v0.3.3/staging/v035-fef96f6-r1/release.py")
RELEASE_SHA = "89ece086a778ceba0011c7ab608ba21421a1be6fe69d2a866702f49e0834e001"
BASELINE = "908a295d68fe73f1a2429b07fbcc7239ef00b6115010f74e7f75a7c3708e792c"
IMAGE = "sha256:ecad781cd967e2cd432ffbf08694a3395ec909bcbc5d2ed5dbcc750ac1f81a2b"
RUNNER = Path("/usr/local/lib/cilai-ai/qwen4-service.py")
PREFILL_BUDGET = 2560
NATIVE_ENV = {"VLLM_DISTRIBUTED_USE_SPLIT_GROUP": "1", "NCCL_DEBUG": "INFO",
              "NCCL_DEBUG_SUBSYS": "INIT,ALLOC,SHM,P2P"}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def load_release():
    code = RELEASE.read_bytes()
    require(hashlib.sha256(code).hexdigest() == RELEASE_SHA, "Reviewed v0.3.5 release helper changed")
    namespace = {"__name__": "cilai_prefix_release_helpers", "__file__": str(RELEASE)}
    exec(compile(code, str(RELEASE), "exec"), namespace)
    return namespace


def cache_args(args):
    require(args.count("--no-enable-prefix-caching") == 1
            and "--enable-prefix-caching" not in args, "Expected the active cache-disabled baseline")
    for key, value in {"--max-model-len": "240000", "--max-num-seqs": "6",
                       "--kv-cache-dtype": "fp8", "--tensor-parallel-size": "2",
                       "--max-num-batched-tokens": "2048"}.items():
        require(args.count(key) == 1 and args[args.index(key) + 1] == value, f"Baseline changed {key}")
    require("--enable-chunked-prefill" in args and "--speculative-config" not in args,
            "Expected chunked prefill without speculative decoding")
    result = list(args)
    result[result.index("--no-enable-prefix-caching")] = "--enable-prefix-caching"
    result[result.index("--max-num-batched-tokens") + 1] = str(PREFILL_BUDGET)
    return result


def cache_env(environment):
    keys = {value.partition("=")[0] for value in environment}
    require(not keys.intersection(NATIVE_ENV), "Native communication overrides already configured")
    return [*environment, *(f"{key}={value}" for key, value in NATIVE_ENV.items())]


def host_differences(old, staged):
    before, after = old["HostConfig"], staged["HostConfig"]
    return sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))


def validate_runtime(old, staged):
    changed = host_differences(old, staged)
    require(not changed, "Running candidate changed HostConfig: " + ", ".join(changed))


def validate_candidate(old, staged, args, environment):
    require(staged["Image"] == old["Image"] == IMAGE and not staged["State"]["Running"],
            "Candidate image or initial state changed")
    for key in ("Entrypoint", "User", "WorkingDir", "Labels", "Image"):
        require(staged["Config"][key] == old["Config"][key], f"Candidate changed Config.{key}")
    require(staged["Config"]["Cmd"] == args, "Candidate arguments differ from the reviewed plan")
    require(staged["Config"]["Env"] == environment, "Candidate changed the reviewed environment")
    for key in ("DeviceRequests", "Binds", "Memory", "MemorySwap", "CpuShares", "CpusetCpus", "CpusetMems",
                "NetworkMode", "IpcMode", "ShmSize", "AutoRemove", "SecurityOpt", "Privileged", "ReadonlyRootfs"):
        require(staged["HostConfig"][key] == old["HostConfig"][key], f"Candidate changed HostConfig.{key}")
    mounts = lambda container: {item["Destination"]: item for item in container["Mounts"]}
    require(mounts(staged) == mounts(old), "Weights, Engram, metering or snapshot mounts changed")


def main():
    require(os.geteuid() == 0 and socket.gethostname().split(".")[0] == "cilai-Super-Server"
            and Path("/sys/class/dmi/id/board_name").read_text().strip() == "X10DRG-Q",
            "Run the reviewed release on T10 as administrator")
    release = load_release()
    ops = release["load_helpers"]()
    ops["TABLE"] = "cilai_qwen4_prefix_cache_release"
    lock = Path("/run/lock/cilai-qwen4-snapshot-release.lock")
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as handle:
        info = os.fstat(handle.fileno())
        require(info.st_uid == 0 and stat.S_ISREG(info.st_mode), "Unexpected deployment lock")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = ops["inspect"](ops["NAME"])
        require(old["Id"] == BASELINE and old["State"]["Running"] and old["Image"] == IMAGE,
                "Active production instance changed")
        require(ops["ready"](), "Production instance is not ready")
        args = cache_args(old["Config"]["Cmd"])
        config, host = copy.deepcopy(old["Config"]), copy.deepcopy(old["HostConfig"])
        config["Cmd"] = args
        config["Env"] = cache_env(old["Config"]["Env"])
        work = Path(tempfile.mkdtemp(prefix="v035-prefix-cache-", dir="/var/lib/cilai-qwen4-trial"))
        work.chmod(0o755)
        pending = []
        identifiers = ops["output"](ops["DOCKER"], "ps", "-a", "--filter", "status=created",
                                    "--filter", f"name=^{ops['NAME']}-prefix-", "-q", "--no-trunc")
        for identifier in identifiers.splitlines():
            prior = ops["inspect"](identifier)
            if (prior["Image"] == IMAGE and prior["Config"]["Cmd"] == args
                    and prior["Config"]["Env"] == config["Env"]):
                pending.append({"id": prior["Id"], "name": prior["Name"],
                                "host_differences": host_differences(old, prior)})
        (work / "preexisting-created-candidates.json").write_text(json.dumps(pending, indent=2) + "\n")
        for name in ("smoke.py", "check_prefix_cache.py", "enable_prefix_cache.py"):
            (work / name).write_bytes((ROOT / name).read_bytes())
        runner = RUNNER.read_bytes()
        (work / "previous-runner.py").write_bytes(runner)
        candidate = f"{ops['NAME']}-prefix-{time.strftime('%Y%m%d-%H%M%S')}"
        target = ops["create"](config, host, candidate)
        staged = ops["inspect"](target)
        (work / "plan.json").write_text(json.dumps({"previous": BASELINE, "candidate": target,
            "image": IMAGE, "args": args, "native_environment": NATIVE_ENV,
            "prestart_host_differences": host_differences(old, staged),
            "native_memory_logic_changed": False}, indent=2))
        validate_candidate(old, staged, args, config["Env"])
        proof = Path("/var/lib/cilai-qwen4-trial/v035-fast-production-ktq9awy4/fast-production-meter.jsonl")
        receipts = [json.loads(line) for line in proof.read_text().splitlines()]
        receipts = [row for row in receipts if row["case"] == "disconnect"]
        require(len(receipts) == 1, "Reviewed historical cancel receipt missing")
        before = ops["output"]("/usr/bin/nvidia-smi", "--query-gpu=index,memory.used,memory.free",
                                "--format=csv,noheader,nounits")
        (work / "gpu-before.csv").write_text(before + "\n")
        base_check = release["check_service"]

        def checked_service(helpers, directory, label, historical=()):
            try:
                if label is not None:
                    helpers["wait_ready"](helpers["SNAPSHOT"] / "requests.json")
                    started = helpers["inspect"](target)
                    (directory / "running-host-differences.json").write_text(
                        json.dumps(host_differences(old, started)) + "\n")
                    validate_runtime(old, started)
                rows = base_check(helpers, directory, label, historical)
                if label is not None:
                    path = directory / "prefix-cache-probe.json"
                    with path.open("x") as stream:
                        subprocess.run(("/usr/bin/python3", "-I", str(directory / "check_prefix_cache.py")),
                                       stdout=stream, check=True, timeout=600)
                return rows
            except BaseException:
                if label is not None:
                    with (directory / "candidate-engine.log").open("w") as stream:
                        subprocess.run((helpers["DOCKER"], "logs", "--timestamps", "--tail", "4000", target),
                                       stdout=stream, stderr=stream, check=False, timeout=30)
                    with (directory / "candidate-state.json").open("w") as stream:
                        subprocess.run((helpers["DOCKER"], "inspect", "--format", "{{json .State}}", target),
                                       stdout=stream, stderr=stream, check=False, timeout=10)
                raise

        release["check_service"] = checked_service
        release["switch"](ops, work, BASELINE, target, runner, "prefix-cache", receipts)
        require(RUNNER.read_bytes() == runner, "Service runner changed")
        with (work / "candidate-engine.log").open("w") as stream:
            subprocess.run((ops["DOCKER"], "logs", "--timestamps", "--tail", "4000", target),
                           stdout=stream, stderr=stream, check=True, timeout=30)
        (work / "gpu-after.csv").write_text(ops["output"]("/usr/bin/nvidia-smi",
            "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits") + "\n")
        result = {"state": "complete", "container": target, "previous": BASELINE,
                  "invocation": release["current"](ops), "work": str(work),
                  "prefix_cache": True, "max_model_len": 240000, "max_num_seqs": 6,
                  "max_num_batched_tokens": PREFILL_BUDGET, "native_environment": NATIVE_ENV,
                  "image": IMAGE}
        (work / "complete.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
