#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 baseline|comparison MODEL_DIR DRAFT_DIR GPU_PAIR [--print-config]" >&2
  exit 2
fi
mode=$1
case "$mode" in
  baseline|comparison) ;;
  *) echo "Expected baseline or comparison" >&2; exit 2 ;;
esac
if [[ $# == 5 && "$5" != --print-config ]]; then
  echo "Expected --print-config" >&2
  exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
model=$(cd -- "$2" && pwd)
draft=$(cd -- "$3" && pwd)
if [[ ! -f "$model/config.json" || ! -f "$draft/config.json" ]]; then
  echo "The local target and draft directories must each contain config.json" >&2
  exit 2
fi
profile="$root/profiles/2xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x106K-text-image.env"
args=(--non-interactive --profile-file "$profile" --model-dir "$model"
  --speculative-model "$draft" --served-name qwen4-radixark-nvfp4
  --mode fast --ple-placement ram --service-scope local --port 18940 --gpu-devices "$4" --tp-size 2 --pp-size 1
  --log-dir "${QWEN4_EXPERIMENT_LOG_DIR:-$root/run-logs/qwen4-radixark-$mode}")
if [[ "$mode" == comparison ]]; then
  args+=(--max-num-seqs 6 --max-model-len 8192 --max-batched-tokens 1024 --mm-image-limit 9
    --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":524288}}'
    --mm-processor-cache-gb 0 --disable-prefix-caching 1)
fi
if [[ $# == 5 ]]; then
  args+=(--print-config)
fi
exec bash "$root/launcher.sh" "${args[@]}"
