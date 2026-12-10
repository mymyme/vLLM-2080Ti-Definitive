"""Verify native Qwen4 prefix hits, suffix changes and metering on synthetic input."""

from concurrent.futures import ThreadPoolExecutor
import http.client
import importlib.util
from itertools import permutations
import json
from pathlib import Path
import re
import secrets
import time
import uuid
import urllib.request


def load_smoke():
    path = Path(__file__).with_name("smoke.py")
    spec = importlib.util.spec_from_file_location("cilai_cache_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(smoke, content, cache_salt=None):
    payload = {"model": smoke.MODEL, "input": content, "stream": True,
               "store": False, "temperature": 0, "max_output_tokens": 96,
               "reasoning": {"effort": "none"}}
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    quote = smoke.request("/v1/cilai-meter/prepare", payload)
    if quote["input_tokens"] < 4096 or quote["context_tokens"] != 240000:
        raise RuntimeError("The cache probe must cross a native cache block")
    attempt = str(uuid.uuid4())
    connection = http.client.HTTPConnection("127.0.0.1", 18940, timeout=180)
    began = time.monotonic()
    first = None
    text = ""
    terminal = None
    live = None
    try:
        connection.request("POST", "/v1/responses", json.dumps(payload), {
            "Content-Type": "application/json", "x-cilai-meter-attempt": attempt,
            "x-cilai-meter-input": str(quote["input_tokens"]),
        })
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Cache probe HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[6:])
                if event["type"] == "response.output_text.delta":
                    delta = event.get("delta", "")
                    if delta and first is None:
                        first = time.monotonic() - began
                    text += delta
                if event["type"] == "cilai.meter.usage":
                    live = event["usage"]
                if event["type"] == "response.completed":
                    terminal = event["response"]
    finally:
        connection.close()
    receipt = smoke.receipt(attempt)
    if terminal is None or receipt != smoke.receipt(attempt):
        raise RuntimeError("Cache probe has no stable successful terminal receipt")
    usage = terminal["usage"]
    expected = {"input": usage["input_tokens"], "output": usage["output_tokens"],
                "cached": usage["input_tokens_details"]["cached_tokens"]}
    if receipt["usage"] != expected or live != expected or expected["input"] != quote["input_tokens"]:
        raise RuntimeError("Cached input differs between the native and private meters")
    return {"first_text_seconds": first, "elapsed_seconds": time.monotonic() - began,
            "text": text.strip(), "receipt": receipt}


def question_for(order):
    labels = ("START_MARK", "MIDDLE_MARK", "END_MARK")
    return ("\nTask: Retrieve the three marker values. The output order is mandatory: "
            + ", ".join(labels[index] for index in order)
            + ". Output only their values in that exact order, separated by |. "
            "Do not reorder them by position in the source text.")


def main():
    smoke = load_smoke()
    with urllib.request.urlopen(smoke.BASE + "/metrics", timeout=10) as response:
        metrics = response.read().decode()
    config, = (line for line in metrics.splitlines() if line.startswith("vllm:cache_config_info{"))
    if 'enable_prefix_caching="True"' not in config or 'mamba_cache_mode="align"' not in config:
        raise RuntimeError("Native prefix caching and aligned recurrent state are not enabled")
    block = int(re.search(r'mamba_block_size="(\d+)"', config)[1])
    if block + 6 > 2560:
        raise RuntimeError("Native cache block exceeds the preserved prefill budget")
    seed = uuid.uuid4().hex[:8]
    markers = [f"START-{seed}", f"MIDDLE-{seed}", f"END-{seed}"]
    records = [f"Synthetic record {index:04d}: value {index * 7:06d}." for index in range(1400)]
    records.insert(700, "MIDDLE_MARK=" + markers[1])
    prefix = "START_MARK=" + markers[0] + "\n" + "\n".join(records) + "\nEND_MARK=" + markers[2]
    question = question_for((0, 1, 2))
    reverse_question = question_for((2, 1, 0))
    details = Path(__file__).with_name("prefix-cache-probe-details.json")
    result = {"block_tokens": block, "native_cache_config": config, "observations": [], "phase": "running"}

    def persist():
        temporary = details.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(details)
        finally:
            temporary.unlink(missing_ok=True)

    def record(case, row, expected, cache_expectation):
        row.update(case=case, expected_text=expected, cache_expectation=cache_expectation)
        result["observations"].append(row)
        persist()

    record("cold", sample(smoke, prefix + question), "|".join(markers), "cold")
    record("repeated", sample(smoke, prefix + question), "|".join(markers), "hit")
    record("changed_suffix", sample(smoke, prefix + reverse_question), "|".join(reversed(markers)), "hit")
    record("cold_same_input", sample(smoke, prefix + question, secrets.token_urlsafe(32)),
           "|".join(markers), "cold")
    record("cold_changed_input", sample(smoke, prefix + reverse_question, secrets.token_urlsafe(32)),
           "|".join(reversed(markers)), "cold")
    orders = list(permutations(range(3)))
    questions = [question_for(order) for order in orders]
    with ThreadPoolExecutor(max_workers=6) as executor:
        concurrent = list(executor.map(lambda question: sample(smoke, prefix + question), questions))
    for index, (row, order) in enumerate(zip(concurrent, orders, strict=True)):
        value = "|".join(markers[position] for position in order)
        record(f"concurrent_{index}", row, value, "hit")
    failures = []
    for row in result["observations"]:
        cached = row["receipt"]["usage"]["cached"]
        row["text_correct"] = row["text"] == row["expected_text"]
        row["cache_correct"] = cached > 0 if row["cache_expectation"] == "hit" else cached == 0
        if not row["text_correct"] or not row["cache_correct"]:
            failures.append(row["case"])
    result.update(phase="failed" if failures else "complete", failures=failures)
    persist()
    print(json.dumps(result), flush=True)
    if failures:
        raise RuntimeError("Native prefix validation failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
