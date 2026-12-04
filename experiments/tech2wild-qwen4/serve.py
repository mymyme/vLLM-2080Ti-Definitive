# SPDX-License-Identifier: Apache-2.0
"""Experimental two-T10 startup. The host chooses the two devices through Docker."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from checkpoint import SERVED_NAME, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-image-pixels", type=int, default=524288)
    parser.add_argument("--port", type=int, default=18941)
    parser.add_argument("--max-num-seqs", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--check-only", action="store_true", help="validate checkpoint and processor inputs on CPU")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1024 <= args.max_model_len <= 1048576:
        parser.error("invalid port or context length")
    if not 65536 <= args.max_image_pixels <= 16777216:
        parser.error("image pixel budget outside checkpoint limits")
    with tempfile.TemporaryDirectory(prefix="tech2wild-sm75-") as directory:
        view = Path(directory)
        prepare(args.checkpoint, view)
        if args.check_only:
            from PIL import Image
            from transformers import AutoConfig, AutoProcessor
            config = AutoConfig.from_pretrained(view, local_files_only=True)
            processor = AutoProcessor.from_pretrained(view, local_files_only=True)
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Color?"}]}]
            prompt = processor.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
            )
            batch = processor(text=[prompt], images=[Image.new("RGB", (320, 240), "red")], return_tensors="pt")
            grid = batch["image_grid_thw"]
            tokens = (batch["input_ids"] == config.image_token_id).sum().item()
            if len(grid) != 1 or tokens == 0 or tokens != grid.prod().item() // config.vision_config.spatial_merge_size**2:
                raise ValueError("Image grid and rendered token count disagree")
            print(f"Validated checkpoint index and processor; single image produced {tokens} visual tokens.")
            return
        import torch
        if torch.cuda.device_count() != 2 or any(
            torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)
        ):
            parser.error("allocate exactly two SM75 devices to this container")
        cmd = [
            "vllm", "serve", directory, "--host", "127.0.0.1", "--port", str(args.port),
            "--served-model-name", SERVED_NAME, "--dtype", "half", "--tensor-parallel-size", "2",
            "--quantization", "compressed-tensors", "--moe-backend", "marlin",
            "--engram-config", '{"cpu_offload":true}', "--enforce-eager",
            "--enable-chunked-prefill", "--no-enable-extensible-kv-cache", "--no-enable-prefix-caching",
            "--additional-config", '{"gdn_prefill_backend":"flashqla_legacy"}',
            "--mm-processor-cache-gb", "0", "--mm-processor-kwargs",
            json.dumps({"size": {"shortest_edge": 65536, "longest_edge": args.max_image_pixels}}),
            "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.max_num_seqs),
            "--max-num-batched-tokens", "1024", "--limit-mm-per-prompt", '{"image":9,"video":0}',
            "--default-chat-template-kwargs", '{"enable_thinking":false}',
        ]
        from vllm.entrypoints.cli.main import main as vllm_main
        sys.argv = cmd
        vllm_main()


if __name__ == "__main__":
    main()
