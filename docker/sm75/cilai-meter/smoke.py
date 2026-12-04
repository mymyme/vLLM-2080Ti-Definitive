"""Verify the private Responses meter against synthetic requests."""

import base64
import http.client
import json
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib


BASE = "http://127.0.0.1:18940"
MODEL = "qwen4-radixark-nvfp4"
PROFILE = "engine-responses-v1"


def request(path, data=None, headers=None):
    encoded = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        BASE + path, encoded, {"Content-Type": "application/json", **(headers or {})}
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.load(response)


def receipt(attempt):
    for _ in range(50):
        try:
            return request(f"/v1/cilai-meter/usage/{attempt}")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            time.sleep(0.2)
    raise RuntimeError(f"Missing terminal receipt for {attempt}")


def image_url():
    def chunk(name, data):
        return (
            struct.pack(">I", len(data)) + name + data
            + struct.pack(">I", zlib.crc32(name + data))
        )

    size = 256
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + b"\xff\x00\x00" * size) * size
    png = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def run_case(name, content, *, expected=None, cancel=False, **options):
    payload = {
        "model": MODEL, "input": content, "max_output_tokens": 96,
        "reasoning": {"effort": "none"}, "stream": True, "store": False,
        "temperature": 0, **options,
    }
    quote = request("/v1/cilai-meter/prepare", payload)
    assert quote["profile"] == PROFILE and quote["context_tokens"] == 240000, quote
    attempt = str(uuid.uuid4())
    headers = {
        "Content-Type": "application/json", "x-cilai-meter-attempt": attempt,
        "x-cilai-meter-input": str(quote["input_tokens"]),
    }
    url = urllib.parse.urlsplit(BASE)
    con = http.client.HTTPConnection(url.hostname, url.port, timeout=45)
    con.request("POST", "/v1/responses", json.dumps(payload), headers)
    usage_event = None
    output = None
    aborted = False
    try:
        with con.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{name}: {response.status} {response.read(1000)}")
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if event.get("type") == "cilai.meter.usage":
                    assert event["attempt_id"] == attempt
                    assert event["sequence"] == (usage_event or {}).get("sequence", 0) + 1
                    usage_event = event
                if cancel and event.get("type") == "response.output_text.delta":
                    aborted = True
                    break
                if event.get("type") in ("response.completed", "response.incomplete"):
                    output = event["response"]
    finally:
        con.close()
    first = receipt(attempt)
    assert first == receipt(attempt)
    assert first["usage"]["input"] == quote["input_tokens"], (name, first, quote)
    assert usage_event and usage_event["usage"]["output"] > 0, name
    if cancel:
        assert aborted and first["reason"] == "abort", (name, first)
        assert first["usage"]["output"] >= usage_event["usage"]["output"], first
    else:
        assert output and first["usage"] == usage_event["usage"], (name, first)
        usage = output["usage"]
        assert first["usage"] == {
            "input": usage["input_tokens"], "output": usage["output_tokens"],
            "cached": usage["input_tokens_details"]["cached_tokens"],
        }, (name, first, usage)
        if expected is not None:
            assert expected(output["output"], first), (name, first, output["output"])
    print(json.dumps({"case": name, **first}), flush=True)


def includes_text(items, word):
    return any(
        word in part.get("text", "").lower()
        for item in items if item.get("type") == "message"
        for part in item.get("content", [])
    )


if __name__ == "__main__":
    assert request("/v1/cilai-meter")["profile"] == PROFILE
    models = request("/v1/models")["data"]
    assert any(m["id"] == MODEL and m["max_model_len"] == 240000 for m in models)
    run_case("text", "Reply with only OK.", expected=lambda items, _: includes_text(items, "ok"))
    run_case(
        "image", [{"role": "user", "content": [
            {"type": "input_image", "image_url": image_url()},
            {"type": "input_text", "text": "Name the image color. Reply in English."},
        ]}], expected=lambda items, _: includes_text(items, "red"),
    )
    tool = {
        "type": "function", "name": "return_color", "description": "Report a color",
        "parameters": {"type": "object", "properties": {"color": {"type": "string"}},
                       "required": ["color"], "additionalProperties": False},
    }
    run_case(
        "tool", "Use the return_color function to report red.", tools=[tool],
        tool_choice="required", max_output_tokens=192,
        expected=lambda items, _: any(
            item.get("type") == "function_call" and item.get("name") == "return_color"
            for item in items
        ),
    )
    run_case(
        "output-cap", "Enumerate the integers from 1 to 1000.",
        max_output_tokens=32, ignore_eos=True,
        expected=lambda _, result: result["reason"] == "length" and result["usage"]["output"] == 32,
    )
    run_case(
        "disconnect", "Enumerate the integers from 1 to 1000.",
        cancel=True, max_output_tokens=2048, ignore_eos=True,
    )
