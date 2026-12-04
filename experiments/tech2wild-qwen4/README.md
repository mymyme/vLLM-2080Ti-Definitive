# Qwen4 multimodal comparison on two T10 GPUs

[简体中文](README.zh-CN.md)

The reference uses [weicj's v0.3.3 release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.3) with upstream vLLM v0.34.0. The upstream single-slot RadixArk profile has measurements on two 16 GiB T10s. The six-slot experiment and Tech2wild control await hardware validation. [Upstream hardware guide](../../profiles/2xT10/README.md)

| Launch mode | Configuration | Server slots / context per request | Loopback port |
| --- | --- | --- | --- |
| RadixArk `baseline` | NVFP4, seven DFlash2 draft tokens, FP8 target KV, decode CUDA Graphs, pinned-host Engram | 1 / 106,496 | 18940 |
| RadixArk `comparison` | Same weights and decoding route with multi-client experiment settings | 6 / 8,192 | 18940 |
| Tech2wild control | INT4 experts, FP16 activations, pinned-host FP8 PLE, eager execution, speculative decoding off | 6 / 8,192 | 18941 |

Both comparison servers use TP2, 1,024-token prefill chunks, a nine-image request limit and 524,288 pixels per image. Prefix and image processor caches are off. The client disables thinking. Weight format, KV precision and decoding differ, so the results compare end-to-end serving configurations.

## Preparing an isolated host

Run from the repository root on a separate Linux AMD64 host. Select two idle GPUs and use the same pair for each server in turn. Mount complete checkpoints including any symlink targets. Allow about 19.1 GiB of lockable RAM for the PLE table plus headroom.

```bash
./build.sh
exp=experiments/tech2wild-qwen4
target=/data/models/radixark-qwen4-nvfp4
draft=/data/models/radixark-qwen4-dflash2
control=/data/models/tech2wild-qwen4
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 --local-dir "$target"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$draft"
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 --local-dir "$control"
```

Start with the upstream single-slot baseline and use the six-slot comparison server for the full sweep. Both commands below print the configuration. Remove `--print-config` to start one server on the test host. Stop the experiment instance before switching modes. Override its experiment-specific state and log directory with `QWEN4_EXPERIMENT_LOG_DIR`.

```bash
bash "$exp/radixark.sh" baseline "$target" "$draft" 0,1 --print-config
bash "$exp/radixark.sh" comparison "$target" "$draft" 0,1 --print-config
```

The control image extends the same v0.3.3 runtime. Its adapter verifies the original Tech2wild INT4 shards and FP8 table, joins the trained hyperconnection projections and uses the supplied tokenizer and multimodal template.

```bash
docker build --platform linux/amd64 -t tech2wild-qwen4-sm75:0.3.3 "$exp"
docker run --rm -v "$control:/checkpoint:ro" tech2wild-qwen4-sm75:0.3.3 /checkpoint --check-only
docker run --rm --name tech2wild-sm75-test --network host --ipc=host \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 -v "$control:/checkpoint:ro" \
  tech2wild-qwen4-sm75:0.3.3 /checkpoint --max-num-seqs 6
```

## Measuring the four concurrency levels

In a second shell, use a new filename for each report. Warm up each server with the same text and single-image smoke test. Run the sweep against each six-slot server. On the single-slot baseline use `--concurrency 1` for a single-client measurement.

```bash
exp=experiments/tech2wild-qwen4
python3 "$exp/bench.py" smoke --route radixark --output radixark-smoke-01.json
python3 "$exp/bench.py" sweep --output radixark-sweep-01.json
# After switching to the Tech2wild experiment server
python3 "$exp/bench.py" smoke --route tech2wild --output tech2wild-smoke-01.json
python3 "$exp/bench.py" sweep --route tech2wild --output tech2wild-sweep-01.json
```

- `sweep` defaults to RadixArk at 1, 2, 4 and 6 in-flight requests. Select a subset with `--concurrency 2 4`. Override the endpoint or served model ID with `--base` and `--model`. The original `six` mode still sends six requests once. Both `smoke` and `six` default to the Tech2wild endpoint.
- Every sweep level sends the same 12 requests, repeating each of six ordered nine-image cases twice. The fourth includes a 2048×1536 source image and the fifth includes longer text. Initial requests start together, and clients submit the next request as a slot opens. Keep `--long-text`, `--max-tokens` and warm-up conditions fixed. Reports include the long-text hash.
- Reports record per-request latency to the first text or reasoning delta (`ttft_ms`), first non-whitespace visible text (`first_content_ms`), duration and token counts. When all requests in a level finish correctly, the report includes median and maximum latency for both metrics and total completion tokens divided by wall time from the first send to the last stream completion.
- A truncated stream, missing usage, transport error or incorrect image sequence marks its request and level as failed. Remaining levels still run. The CLI exits nonzero if any level fails. Actual scheduling depends on engine slots and available VRAM.

Run CPU tests using `python3 -m unittest discover -s experiments/tech2wild-qwen4` with PyTorch, Pillow and safetensors installed. Upstream and model licenses and attribution apply.
