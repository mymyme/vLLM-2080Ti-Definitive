# SPDX-License-Identifier: Apache-2.0
"""Measure multimodal throughput and first-token latency on an isolated Qwen4 server."""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import statistics
import struct
import threading
import time
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

from checkpoint import SERVED_NAME

LEVELS = (1, 2, 4, 6)
ROUTES = {
    "radixark": ("qwen4-radixark-nvfp4", "http://127.0.0.1:18940/v1"),
    "tech2wild": (SERVED_NAME, "http://127.0.0.1:18941/v1"),
}

PALETTE = {"红": (255, 0, 0), "绿": (0, 255, 0), "蓝": (0, 0, 255), "黄": (255, 255, 0)}
CASES = ("红蓝黄绿红蓝黄绿红", "绿黄蓝红绿黄蓝红绿", "蓝红绿黄蓝红绿黄蓝",
         "黄绿红蓝黄绿红蓝黄", "红黄绿蓝红黄绿蓝红", "蓝绿红黄蓝绿红黄蓝")


def image_url(colour, width, height):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = b"\0" + bytes(PALETTE[colour]) * width
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_image_case(colours, case, filler, repeats):
    content = []
    if filler:
        content.append({"type": "text", "text": filler})
    for i, colour in enumerate(colours):
        width, height = (2048, 1536) if case == 3 and i == 0 else (320, 240)
        content.append({"type": "image_url", "image_url": {"url": image_url(colour, width, height)}})
    content.append({"type": "text", "text": (
        f"按输入顺序识别每张图的颜色。每张图用一个汉字（红、绿、蓝或黄），拼成字符串。"
        f"只输出 JSON 字符串数组，数组含 {repeats} 个相同字符串，无其他内容。"
    )})
    return [{"role": "user", "content": content}]


def stream(base, model, messages, cap, gate=None):
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": cap,
               "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
               "stream_options": {"include_usage": True}}
    request = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    if gate is not None:
        gate.wait(timeout=30)
    start = time.perf_counter()
    first_token = first_content = finish = usage = None
    answer = []
    done = False
    with urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            data = json.loads(data)
            if data.get("error"):
                raise ValueError(str(data["error"]))
            if data.get("model") != model:
                raise ValueError("Unexpected response model")
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content")
                reason = delta.get("reasoning") or delta.get("reasoning_content")
                now = time.perf_counter()
                if first_token is None and (content or reason):
                    first_token = now
                if content:
                    if first_content is None and content.strip():
                        first_content = now
                    answer.append(content)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = time.perf_counter()
    if not (done and finish == "stop" and first_content is not None and usage and usage["completion_tokens"] > 0):
        raise ValueError(f"Incomplete stream: done={done}, finish={finish}, usage={usage}")
    return start, end, "".join(answer).strip(), {
        "ttft_ms": round((first_token - start) * 1000, 2),
        "first_content_ms": round((first_content - start) * 1000, 2),
        "elapsed_ms": round((end - start) * 1000, 2),
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
    }


def measure_level(base, model, inputs, cap, concurrency):
    gate = threading.Barrier(concurrency)
    timings = []
    failures = []
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(stream, base, model, messages, cap, gate if i < concurrency else None)
            for i, (_, messages) in enumerate(inputs)
        ]
        for request, ((case, _), future) in enumerate(zip(inputs, futures), 1):
            row = {"request": request, "case": case + 1}
            rows.append(row)
            try:
                start, end, answer, metrics = future.result()
                row.update(metrics)
                timings.append((start, end))
                if json.loads(answer) != [CASES[case]] * 4:
                    raise ValueError(f"Unexpected image order: {answer[:160]}")
            except Exception as error:
                row["error"] = str(error)
                failures.append({"request": request, "case": case + 1, "error": str(error)})

    report = {"concurrency": concurrency, "request_count": len(inputs),
              "successful_requests": len(inputs) - len(failures), "requests": rows, "failures": failures}
    if not failures:
        duration = max(end for _, end in timings) - min(start for start, _ in timings)
        tokens = sum(row["completion_tokens"] for row in rows)
        report["completion_tokens"] = tokens
        report["batch_wall_s"] = round(duration, 4)
        report["aggregate_output_tokens_per_s"] = round(tokens / duration, 2)
        for metric in ("ttft_ms", "first_content_ms"):
            values = [row[metric] for row in rows]
            report[metric] = {"median": round(statistics.median(values), 2), "max": max(values)}
    return report


def run(base, model, mode, filler, cap, levels=LEVELS):
    with urlopen(base + "/models", timeout=10) as response:
        ids = [item["id"] for item in json.load(response)["data"]]
    if model not in ids:
        raise ValueError(f"Model {model!r} is absent from {ids!r}")
    if mode == "smoke":
        *_, answer, text = stream(base, model, [{"role": "user", "content": "只回复数字：17乘19等于多少？"}], cap)
        if answer != "323":
            raise ValueError(f"Unexpected text completion: {answer!r}")
        messages = make_image_case("蓝", 0, "", 1)
        *_, answer, img = stream(base, model, messages, cap)
        if json.loads(answer) != ["蓝"]:
            raise ValueError(f"Unexpected image completion: {answer!r}")
        return {"mode": mode, "model": model, "text": text, "image": img}

    cases = [(i, make_image_case(colours, i, filler if i == 4 else "", 4))
             for i, colours in enumerate(CASES)]
    if mode == "six":
        return {"mode": mode, "model": model, **measure_level(base, model, cases, cap, 6)}

    # Keep the workload identical across levels, including the large image and longer prompt.
    inputs = cases * 2
    measurements = [measure_level(base, model, inputs, cap, level) for level in levels]
    return {
        "mode": mode, "model": model, "images_per_request": 9, "max_tokens": cap,
        "long_text_sha256": hashlib.sha256(filler.encode("utf-8")).hexdigest(),
        "levels": measurements,
        "failures": [{"concurrency": m["concurrency"], **f} for m in measurements for f in m["failures"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sweep", "smoke", "six"])
    parser.add_argument("--route", choices=ROUTES,
                        help="sweep defaults to radixark; smoke and six retain the tech2wild endpoint")
    parser.add_argument("--base", help="override the selected route's OpenAI-compatible base URL")
    parser.add_argument("--model", help="override the served model ID")
    parser.add_argument("--concurrency", nargs="+", type=int, choices=LEVELS,
                        help="sweep levels in execution order (default: 1 2 4 6)")
    parser.add_argument("--long-text", type=Path, help="UTF-8 text prepended to case 5; use the same file for comparisons")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.concurrency and (args.mode != "sweep" or len(set(args.concurrency)) != len(args.concurrency)):
        parser.error("--concurrency requires sweep and each level may be specified once")
    route = args.route or ("radixark" if args.mode == "sweep" else "tech2wild")
    default_model, default_base = ROUTES[route]
    model = args.model or default_model
    base = (args.base or default_base).rstrip("/")
    filler = args.long_text.read_text(encoding="utf-8") if args.long_text else "这是一条模型检索测试记录。\n" * 128
    # Reserve a new report before submitting requests; keep results from previous runs.
    with args.output.open("x", encoding="utf-8") as file:
        try:
            result = run(base, model, args.mode, filler, args.max_tokens, args.concurrency or LEVELS)
        except Exception as error:
            result = {"mode": args.mode, "model": model, "failures": [{"error": str(error)}]}
        result["route"] = route
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    if result.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
