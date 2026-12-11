"""Backport upstream #286 to the pinned T10 image and validate before activation."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
HELPER = Path("/home/cilai/services/qwen4-prefix-cache/releases/ef8439961875e1a7ae71c43751e3b6d9bccb1187/enable_prefix_cache.py")
HELPER_SHA = "82f02a9b16518f8474849bf4b972156d0365d00ccc42bdda99de40119a7cb3de"
ACTIVE = "bffac33eddcd984d9f93c8824cb318546f342a928faaa41f176d659e83a270f2"
CACHE_TEMPLATE = "e35c8989e7881cb03aedd26c7463304836f05aac5bcbe7b0c8a163fa3ec0b3ea"
BASE_IMAGE = "sha256:ecad781cd967e2cd432ffbf08694a3395ec909bcbc5d2ed5dbcc750ac1f81a2b"
BASE_TAG = "vllm-2080ti:0.3.5-vllm0.34.0"
IMAGE_TAG = "cilai-qwen4:sm75-marlin-f9984240"
CSRC = Path("/home/cilai/services/qwen4-prefix-cache/sources/vllm-62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.tar.gz")
CSRC_SHA = "d34df355804b31cb1f7d0aaadc7bbded1df2cece1427c6f43c1fee9ebadec0af"
RUNNER_SHA = "d0647723b93e88128eac11c7b5a1615da0f794815c6e9d19628dc52c728da4b5"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def native_corrupted(metrics):
    rows = [line for line in metrics.splitlines() if line.startswith("vllm:corrupted_requests_total{")]
    require(len(rows) == 1, "Native numerical error metric missing or ambiguous")
    return float(rows[0].rsplit(" ", 1)[1])


def verify_mounts(before, after, evidence):
    expected = {mount["Destination"]: mount for mount in before}
    actual = {mount["Destination"]: mount for mount in after}
    require(len(expected) == len(before) and len(actual) == len(after), "Duplicate mount destination")
    evidence.write_text(json.dumps({"expected": expected, "actual": actual,
                                   "same": expected == actual}, indent=2))
    require(expected == actual, "Candidate runtime mount fields differ")


def verify_runner_target(source, candidate, image_id, evidence):
    gate = {"__name__": "cilai_startup_pin_preflight"}
    exec(compile(source, "candidate-runner.py", "exec"), gate)

    def checked_output(*command):
        if command == (gate["DOCKER"], "image", "inspect", "--format", "{{.Id}}", IMAGE_TAG):
            return image_id
        if command == (gate["DOCKER"], "container", "inspect", gate["CONTAINER"]):
            return json.dumps([candidate])
        raise RuntimeError("Unexpected startup preflight command")

    gate["output"] = checked_output
    require(gate["get_container"]()["Id"] == candidate["Id"], "Startup gate rejected candidate")
    evidence.write_text(json.dumps({"candidate": candidate["Id"], "image": image_id,
                                   "image_tag": IMAGE_TAG, "state": "passed"}, indent=2))


def main():
    require(os.geteuid() == 0 and socket.gethostname().split(".")[0] == "cilai-Super-Server"
            and Path("/sys/class/dmi/id/board_name").read_text().strip() == "X10DRG-Q",
            "Run the reviewed fix on T10 as administrator")
    raw = HELPER.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HELPER_SHA, "Reviewed release helper changed")
    helper = {"__name__": "cilai_marlin_release_helpers", "__file__": str(HELPER)}
    exec(compile(raw, str(HELPER), "exec"), helper)
    release = helper["load_release"]()
    ops = release["load_helpers"]()
    ops["TABLE"] = "cilai_qwen4_marlin_fix"
    with os.fdopen(os.open("/run/lock/cilai-qwen4-snapshot-release.lock",
                           os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as handle:
        info = os.fstat(handle.fileno())
        require(info.st_uid == 0 and stat.S_ISREG(info.st_mode), "Unexpected deployment lock")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = ops["inspect"](ops["NAME"])
        require(active["Id"] == ACTIVE and active["Image"] == BASE_IMAGE and active["State"]["Running"],
                "Active comparison instance changed")
        require(ops["ready"](), "Active instance is not ready")
        runner = helper["RUNNER"].read_bytes()
        require(hashlib.sha256(runner).hexdigest() == RUNNER_SHA, "Service runner differs from the reviewed baseline")
        template = ops["inspect"](CACHE_TEMPLATE)
        args = template["Config"]["Cmd"]
        require(template["Image"] == BASE_IMAGE and not template["State"]["Running"]
                and "--enable-prefix-caching" in args and "--speculative-config" not in args,
                "Saved cache-enabled diagnostic template changed")
        for key, value in {"--max-model-len": "240000", "--max-num-seqs": "6",
                           "--tensor-parallel-size": "2", "--kv-cache-dtype": "fp8",
                           "--max-num-batched-tokens": "2560"}.items():
            require(args.count(key) == 1 and args[args.index(key) + 1] == value, "Template changed " + key)
        require("VLLM_COMPUTE_NANS_IN_LOGITS=1" in template["Config"]["Env"], "Native diagnostic flag missing")
        require(hashlib.sha256(CSRC.read_bytes()).hexdigest() == CSRC_SHA, "Pinned upstream CUDA source changed")
        require(not any(m["Destination"] in ("/usr/local/lib/python3.12/dist-packages",
                    "/usr/local/lib/python3.12/dist-packages/vllm",
                    "/usr/local/lib/python3.12/dist-packages/vllm/_custom_ops.py") for m in template["Mounts"]),
                "A runtime mount would mask the corrected Marlin operator")
        work = Path(tempfile.mkdtemp(prefix="v035-marlin-fix-", dir="/var/lib/cilai-qwen4-trial"))
        work.chmod(0o755)
        context = work / "build-context"
        context.mkdir()
        shutil.copyfile(CSRC, context / "vllm.tar.gz")
        shutil.copytree(SOURCE / "docker/sm75/marlin", context / "marlin")
        for name in ("smoke.py", "check_prefix_cache.py", "fix_marlin_overflow.py"):
            shutil.copyfile(ROOT / name, work / name)
        docker = ops["DOCKER"]
        pinned = json.loads(subprocess.check_output([docker, "image", "inspect", BASE_TAG]))[0]
        require(pinned["Id"] == BASE_IMAGE, "Local build base tag no longer matches production image")
        with (work / "build.log").open("w") as output:
            subprocess.run([docker, "build", "--pull=false", "--network=none", "--build-arg", "BASE_IMAGE=" + BASE_TAG,
                            "--build-arg", "MAX_JOBS=4", "-f", str(ROOT / "Dockerfile.marlin"),
                            "-t", IMAGE_TAG, str(context)], stdout=output, stderr=subprocess.STDOUT,
                           check=True, timeout=7200)
        image = json.loads(subprocess.check_output([docker, "image", "inspect", IMAGE_TAG]))[0]
        base = json.loads(subprocess.check_output([docker, "image", "inspect", BASE_IMAGE]))[0]
        require(image["RootFS"]["Layers"][:len(base["RootFS"]["Layers"])] == base["RootFS"]["Layers"],
                "Candidate does not extend the pinned production image")
        image_id = image["Id"]
        (work / "image.json").write_text(json.dumps({"base": BASE_IMAGE, "image": image_id,
            "upstream_fix": "f99842400d6e574ed6fd87313221bf533fd024f4"}, indent=2))
        config, host = copy.deepcopy(template["Config"]), copy.deepcopy(template["HostConfig"])
        config["Image"] = IMAGE_TAG
        target = ops["create"](config, host, ops["NAME"] + "-marlin-" + time.strftime("%Y%m%d-%H%M%S"))
        staged = ops["inspect"](target)
        require(staged["Image"] == image_id and not staged["State"]["Running"], "Candidate image or state differs")
        for key in template["Config"]:
            if key != "Image":
                require(staged["Config"][key] == template["Config"][key], "Candidate changed Config." + key)
        verify_mounts(template["Mounts"], staged["Mounts"], work / "mount-comparison.json")
        (work / "previous-runner.py").write_bytes(runner)
        release["OLD_IMAGE"], release["IMAGE"] = BASE_TAG, IMAGE_TAG
        target_runner = release["make_runner"](runner, BASE_IMAGE, image_id)
        (work / "candidate-runner.py").write_bytes(target_runner)
        verify_runner_target(target_runner, staged, image_id, work / "startup-pin-preflight.json")
        plan = {"previous": ACTIVE, "template": CACHE_TEMPLATE, "candidate": target, "image": image_id,
                "image_tag": IMAGE_TAG, "runner_sha256": hashlib.sha256(target_runner).hexdigest(),
                "prefix_cache": True, "max_num_batched_tokens": 2560, "native_nan_diagnostics": True,
                "memory_logic_changed": False, "sampling_logic_changed": False}
        (work / "plan.json").write_text(json.dumps(plan, indent=2))
        historical = [json.loads(ops["invoke"]("/v1/cilai-meter/usage/" + attempt))
                      for attempt in ("90c2341b-da42-4f55-a788-66379da4d2e8", "21d69c7d-8a6d-438b-8c5a-77f9b38956db")]
        original_run = ops["run"]
        probed = False

        def checked_run(*command, **kwargs):
            nonlocal probed
            if command == (ops["CTL"], "start", ops["UNIT"]) and not probed:
                probed = True
                require(not ops["inspect"](ACTIVE)["State"]["Running"], "Model GPU must be free for numeric tests")
                for label, test_image, script in (
                    ("stock-overflow", BASE_IMAGE, "nvfp4_marlin_gemm2_overflow.py"),
                    ("fixed-epilogue", image_id, "nvfp4_marlin_epilogue.py"),
                ):
                    name = "cilai-qwen4-marlin-test-" + label + "-" + work.name.rsplit("-", 1)[1]
                    with (work / (label + ".log")).open("w") as output:
                        try:
                            subprocess.run([docker, "run", "--rm", "--name", name, "--network=none",
                                            "--gpus", "device=1", "--entrypoint", "python3",
                                            "-v", str(SOURCE / "tests/standalone_tests") + ":/diagnostics:ro",
                                            test_image, "/diagnostics/" + script], stdout=output,
                                           stderr=subprocess.STDOUT, check=True, timeout=240)
                        finally:
                            subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=30, check=False)
            return original_run(*command, **kwargs)

        ops["run"] = checked_run
        original_check = release["check_service"]

        def checked_service(helpers, directory, label, receipts=()):
            try:
                if label is not None:
                    helpers["wait_ready"](helpers["SNAPSHOT"] / "requests.json")
                    running = helpers["inspect"](target)
                    helper["validate_runtime"](template, running)
                    require(running["Config"] == staged["Config"], "Running candidate configuration changed")
                rows = original_check(helpers, directory, label, receipts)
                if label is not None:
                    checks = {"__name__": "cilai_marlin_cache_check", "__file__": str(directory / "check_prefix_cache.py")}
                    exec(compile((directory / "check_prefix_cache.py").read_bytes(), checks["__file__"], "exec"), checks)
                    checks["main"]()
                    metrics = helpers["invoke"]("/metrics").decode()
                    require(native_corrupted(metrics) == 0, "Numerical errors occurred during candidate checks")
                    (directory / "native-metrics.txt").write_text(metrics)
                return rows
            finally:
                if label is not None:
                    with (directory / "candidate-engine.log").open("w") as output:
                        subprocess.run([docker, "logs", "--timestamps", "--tail", "4000", target],
                                       stdout=output, stderr=output, timeout=30, check=False)

        release["check_service"] = checked_service
        release["switch"](ops, work, ACTIVE, target, target_runner, "marlin-fix", historical)
        require(helper["RUNNER"].read_bytes() == target_runner, "Service runner differs from the reviewed candidate")
        result = {**plan, "state": "complete", "work": str(work), "original_chat_test": "pending"}
        (work / "complete.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
