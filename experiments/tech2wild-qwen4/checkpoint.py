# SPDX-License-Identifier: Apache-2.0
"""Adapt the released Tech2wild checkpoint to the v0.3.3 SM75 Qwen4Exp runtime."""
import json
from collections import defaultdict
from pathlib import Path

MODEL_ID = "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"
SERVED_NAME = "qwen4-tech2wild-sm75"
COMPONENTS = ("weight_packed", "weight_scale", "weight_shape")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runtime_config(config, weights):
    """Validate the storage contract before presenting the Qwen4Exp config."""
    text = config["text_config"]
    vision = config["vision_config"]
    if (config["architectures"] != ["Qwen4MoeForConditionalGeneration"]
            or config["model_type"] != "qwen4_moe"
            or text["model_type"] != "qwen4_moe_text"
            or vision["model_type"] != "qwen4_moe_vision"
            or config.get("language_model_only", False)):
        raise ValueError("Expected the released multimodal Qwen4 MoE architecture")
    quant = config["quantization_config"]
    groups = list(quant["config_groups"].values())
    if (quant["quant_method"] != "compressed-tensors" or quant["format"] != "pack-quantized"
            or len(groups) != 1 or groups[0].get("input_activations") is not None
            or groups[0]["targets"] != [r"re:.*\.experts\..*"]):
        raise ValueError("Expected compressed-tensors weight-only quantization")
    scheme = groups[0]["weights"]
    expected = {"type": "int", "num_bits": 4, "group_size": 32, "strategy": "group", "symmetric": True}
    if any(scheme.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected symmetric INT4 experts with 32-weight groups")
    if (text["ple_embedding_dtype"] != "float8_e4m3fn" or text["ple_layer_ids"] != [2]
            or text["num_hidden_layers"] != 40 or text["num_experts"] != 256
            or text["num_experts_per_tok"] != 8 or text["split_ngram_parts"] != 128):
        raise ValueError("Unexpected expert or FP8 PLE configuration")

    prefix = "model.language_model.layers."
    ple = prefix + "1.ple.ple_embedding.ngram_embedding."
    required = [ple + "weight_scale"]
    required.extend(f"{ple}shard_{i}.weight" for i in range(128))
    for i in range(40):
        layer = f"{prefix}{i}."
        for kind in ("attn", "mlp"):
            for proj in ("input_mix_weight_down", "block_inject_weight"):
                required.append(f"{layer}{kind}_hyper_connection.{proj}.weight")
        for expert in range(256):
            for proj in ("up_proj", "gate_proj", "down_proj"):
                for component in COMPONENTS:
                    required.append(f"{layer}mlp.experts.{expert}.{proj}.{component}")
    for name in required:
        if name not in weights:
            raise ValueError(f"Missing checkpoint tensor: {name}")
    if not any(name.startswith("model.visual.") for name in weights):
        raise ValueError("Missing vision weights")
    active_text = {**text, "model_type": "qwen4_exp_text", "mtp_num_hidden_layers": 0}
    active_text.pop("mtp", None)
    return {
        **config,
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": active_text,
        "vision_config": {**vision, "model_type": "qwen4_exp_vision"},
        "tech2wild_sm75": True,
    }


def prepare(checkpoint: Path, view: Path):
    """Build an ephemeral local view. All safetensors stay in the source directory."""
    checkpoint = checkpoint.resolve(strict=True)
    idx = read_json(checkpoint / "model.safetensors.index.json")
    config = runtime_config(read_json(checkpoint / "config.json"), idx["weight_map"])
    compat = checkpoint / "tokenizer-compat"
    tokens = read_json(compat / "tokenizer_config.json")["added_tokens_decoder"]
    for field, literal in (("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                           ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>")):
        if tokens[str(config[field])]["content"] != literal:
            raise ValueError(f"Token ID mismatch: {field}")
    by_shard = defaultdict(set)
    for key, name in idx["weight_map"].items():
        by_shard[name].add(key)
    for name, keys in by_shard.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid safetensors shard name: {name}")
        shard = (checkpoint / name).resolve(strict=True)
        if not shard.is_file():
            raise ValueError(f"Expected a regular safetensors file: {name}")
        validate_shard(shard, keys, config["text_config"])
        (view / name).symlink_to(shard)
    for name in ("model.safetensors.index.json", "generation_config.json"):
        (view / name).symlink_to((checkpoint / name).resolve(strict=True))
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        (view / name).symlink_to((compat / name).resolve(strict=True))
    for name in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        data = read_json(checkpoint / name)
        data.pop("auto_map", None)
        data["processor_class"] = "Qwen3VLProcessor"
        (view / name).write_text(json.dumps(data), encoding="utf-8")
    (view / "config.json").write_text(json.dumps(config), encoding="utf-8")


def validate_shard(path, keys, text):
    """Read tensor metadata without paging the checkpoint payload into memory."""
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as shard:
        if set(shard.keys()) != keys:
            raise ValueError(f"Index and safetensors header disagree: {path.name}")
        for key in keys:
            if not key.startswith("model.language_model.layers."):
                continue
            if ".mlp.experts." in key:
                proj, component = key.split(".")[-2:]
                out_size, in_size = text["moe_intermediate_size"], text["hidden_size"]
                if proj == "down_proj":
                    out_size, in_size = in_size, out_size
                dtype, shape = {
                    "weight_packed": ("I32", [out_size, in_size // 8]),
                    "weight_scale": ("BF16", [out_size, in_size // 32]),
                    "weight_shape": ("I64", [2]),
                }[component]
            elif ".ngram_embedding.shard_" in key:
                dtype, shape = "F8_E4M3", [1250028, 128]
            elif key.endswith(".ngram_embedding.weight_scale"):
                dtype, shape = "BF16", [1]
            else:
                continue
            tensor = shard.get_slice(key)
            if tensor.get_dtype() != dtype or tensor.get_shape() != shape:
                raise ValueError(f"Unexpected tensor dtype or shape: {key}")


def merged_hc_weights(weights, text):
    """Pack the two trained projections into the runtime's 16-row-aligned layout."""
    import torch
    pieces = {}
    down = ".input_mix_weight_down.weight"
    inject = ".block_inject_weight.weight"
    for name, weight in weights:
        if not (name.startswith("model.language_model.layers.")
                and "_hyper_connection." in name and name.endswith((down, inject))):
            yield name, weight
            continue
        suffix = down if name.endswith(down) else inject
        group = name.removesuffix(suffix)
        pair = pieces.setdefault(group, {})
        if suffix in pair:
            raise ValueError(f"Duplicate HC projection: {name}")
        pair[suffix] = weight
        if len(pair) == 2:
            a, b = pair[down], pair[inject]
            width = text.hidden_size * text.hc_count
            if (a.shape != (text.hc_lowrank, width) or b.shape != (text.hc_count, width)
                    or a.dtype != b.dtype):
                raise ValueError(f"Invalid HC projections: {group}")
            pad = a.new_zeros((-(a.shape[0] + b.shape[0]) % 16, width))
            yield group + ".input_mix_weight_down_block_inject.weight", torch.cat((a, b, pad))
            del pieces[group]
    if pieces:
        raise ValueError(f"Incomplete HC projection pairs: {sorted(pieces)}")
