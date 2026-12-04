# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the loader and streaming benchmark. No CUDA or model service required."""
import base64
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

import bench
from checkpoint import SERVED_NAME, merged_hc_weights, validate_shard


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(hidden_size=2, hc_count=2, hc_lowrank=3)
        self.group = "model.language_model.layers.0.attn_hyper_connection."
        self.down = (self.group + "input_mix_weight_down.weight", torch.arange(12).reshape(3, 4))
        self.inject = (self.group + "block_inject_weight.weight", torch.arange(8).reshape(2, 4))

    def test_interleaved_pairs_and_final_mixer(self):
        other = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
        weights = [self.inject, (other, self.down[1]), self.down]
        result = dict(merged_hc_weights(weights, self.config))
        fused = result[self.group + "input_mix_weight_down_block_inject.weight"]
        self.assertTrue(torch.equal(fused[:3], self.down[1]))
        self.assertTrue(torch.equal(fused[3:5], self.inject[1]))
        self.assertEqual(fused.shape, (16, 4))
        self.assertEqual(fused[5:].count_nonzero(), 0)
        self.assertIs(result[other], self.down[1])

    def test_invalid_pair(self):
        for weights in ([self.down], [self.inject, self.inject],
                        [self.down, (self.inject[0], torch.zeros(1, 4))]):
            with self.subTest(names=[w[0] for w in weights]), self.assertRaises(ValueError):
                list(merged_hc_weights(weights, self.config))

    def test_header_and_packed_dimensions(self):
        from safetensors.torch import save_file
        name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed"
        config = {"moe_intermediate_size": 8, "hidden_size": 32}
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "weights.safetensors"
            save_file({name: torch.zeros((8, 4), dtype=torch.int32)}, shard)
            validate_shard(shard, {name}, config)
            with self.assertRaisesRegex(ValueError, "header disagree"):
                validate_shard(shard, {"missing"}, config)
            with self.assertRaisesRegex(ValueError, "dtype or shape"):
                validate_shard(shard, {name}, {**config, "hidden_size": 64})


class StreamingTests(unittest.TestCase):
    def setUp(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/v1/models":
                    return self.send_error(404)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": SERVED_NAME}]}).encode())

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return self.send_error(404)
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parts = data["messages"][0]["content"]
                answer = "323"
                if isinstance(parts, list):
                    names = {rgb: name for name, rgb in bench.PALETTE.items()}
                    colours = []
                    for item in (x for x in parts if x["type"] == "image_url"):
                        raw = base64.b64decode(item["image_url"]["url"].split(",", 1)[1])
                        with Image.open(BytesIO(raw)) as img:
                            colours.append(names[img.getpixel((0, 0))])
                    if len(colours) == 9:
                        self.server.gate.wait(timeout=10)
                    answer = json.dumps(["".join(colours)] * (4 if len(colours) == 9 else 1))
                    if self.server.wrong and colours[0] == "红":
                        answer = '["wrong"]'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"delta": {"role": "assistant"}}]},
                    {"choices": [{"delta": {"reasoning": "thinking"}}]},
                    {"choices": [{"delta": {"content": answer}, "finish_reason": self.server.finish}]},
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 8}},
                ]
                for event in events:
                    self.wfile.write(("data: " + json.dumps({"model": SERVED_NAME, **event}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        class SixStreamServer(ThreadingHTTPServer):
            request_queue_size = 16

        self.server = SixStreamServer(("127.0.0.1", 0), Handler)
        self.server.gate = threading.Barrier(6)
        self.server.wrong = False
        self.server.finish = "stop"
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"

    def test_six_simultaneous_streams(self):
        result = bench.run(self.base, SERVED_NAME, "six", "long input", 64)
        self.assertEqual(result["failures"], [])
        self.assertEqual(len(result["requests"]), 6)
        self.assertAlmostEqual(result["aggregate_output_tokens_per_s"] * result["batch_wall_s"], 48, delta=1)
        for row in result["requests"]:
            self.assertLessEqual(row["ttft_ms"], row["first_content_ms"])
            self.assertLessEqual(row["first_content_ms"], row["elapsed_ms"])

    def test_semantic_failure(self):
        self.server.wrong = True
        result = bench.run(self.base, SERVED_NAME, "six", "", 64)
        self.assertEqual([f["case"] for f in result["failures"]], [1, 5])
        self.assertNotIn("aggregate_output_tokens_per_s", result)

    def test_smoke_and_truncation(self):
        result = bench.run(self.base, SERVED_NAME, "smoke", "", 64)
        self.assertEqual(result["image"]["completion_tokens"], 8)
        self.server.finish = "length"
        with self.assertRaisesRegex(ValueError, "Incomplete stream"):
            bench.run(self.base, SERVED_NAME, "smoke", "", 64)

    def test_requires_selected_model(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            bench.run(self.base, "other", "six", "", 64)


if __name__ == "__main__":
    unittest.main()
