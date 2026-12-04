# Experimental Tech2wild Qwen4 on two T10 GPUs

[简体中文](README.zh-CN.md)

This branch builds on [weicj's vLLM 2080 Ti Definitive Edition v0.3.2](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.2) and [upstream vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0). It targets the [Tech2wild W4A16/FP8 PLE release](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/tree/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1). The model author's measurements used two 24 GiB RTX 3090 cards. Loading, output quality, peak VRAM and performance on two 16 GiB T10s await hardware testing.

## Running the experiment

Use a separate Linux AMD64 test host and a local model directory containing the 34 shards, the index, processor files and tokenizer-compat. If the files are Hugging Face snapshot symlinks, their targets must be accessible inside the mount. The FP8 PLE table alone needs about 19.1 GiB of lockable host memory. Run from the repository root.

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 --local-dir /data/models/tech2wild-qwen4
./build.sh
docker build --platform linux/amd64 -t tech2wild-qwen4-sm75:0.3.2 experiments/tech2wild-qwen4
docker run --rm -v /data/models/tech2wild-qwen4:/checkpoint:ro \
  tech2wild-qwen4-sm75:0.3.2 /checkpoint --check-only
docker run --rm --name tech2wild-sm75-test --network host --ipc=host \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  -v /data/models/tech2wild-qwen4:/checkpoint:ro \
  tech2wild-qwen4-sm75:0.3.2 /checkpoint --max-num-seqs 1
```

Select two idle devices on the test host. The server binds to loopback. From another shell, run the text and single-image smoke check. Stop the experiment container and start it again with `--max-num-seqs 6` for the six-stream run. Supply a new report filename on each run.

```bash
python3 experiments/tech2wild-qwen4/bench.py smoke --output smoke-01.json
# After restarting with --max-num-seqs 6 and waiting for /v1/models
python3 experiments/tech2wild-qwen4/bench.py six --output six-01.json
```

## Loader and benchmark

The adapter checks shard headers, INT4 packing, FP8 PLE dimensions and multimodal token IDs. A temporary model view presents the original weights to Qwen4Exp. Its loader joins the trained hyperconnection projections and adds the 16-row alignment padding. The supplied tokenizer and Jinja template feed the Qwen3VL image processor.

The candidate uses TP2, FP16 activations, INT4 Marlin experts, pinned-host PLE, FlashQLA SM75 prefill, eager execution, 8,192 context tokens and 1,024-token prefill chunks. Thinking, speculative decoding, prefix caching and the multimodal processor cache are off. Change the context with `--max-model-len` and the image pixel budget with `--max-image-pixels` (default 524,288).

Each of six simultaneous clients sends nine ordered colour cards. The fourth request includes a 2048×1536 source image. The fifth includes longer text, optionally supplied by `--long-text` using the same UTF-8 file across comparisons. Each request records time to first reasoning or text delta, time to first visible text, total elapsed time and reported token counts. When every request finishes normally with the correct image order, the report includes median and maximum first-token and first-content latency, and total completion tokens divided by wall time from first send through last completion. Compare equivalent workloads and record warm-up state and repeat counts.

CPU regression checks use PyTorch, Pillow and safetensors. Run `python3 -m unittest discover -s experiments/tech2wild-qwen4`. Upstream and model licenses and attribution apply.
