#!/usr/bin/env python3
"""Merge a LoRA adapter into the base model one ~1 GB part at a time.

``merge_adapter.py`` and ``PeftModel.merge_and_unload`` load the whole fp16 7B
(~15 GB) into memory. GPUServer has 15 GB of RAM and is usually training at the
same time, so ``auto-export.sh`` uses this instead: it reads the base model's
safetensors tensor by tensor, adds ``scale * B @ A`` (computed in fp32) to every
LoRA-targeted weight, casts everything to fp16, and writes ~``--part-mb`` sized
safetensors parts plus a ``model.safetensors.index.json``. Peak RAM is about one
part plus one weight matrix in fp32. The output is a normal Hugging Face model
folder (config + tokenizer files copied from the base), ready for llama.cpp's
``convert_hf_to_gguf.py``.

Usage:
    python3 ml/models/stream_merge.py ADAPTER_DIR OUT_DIR [--base ID_OR_DIR] [--part-mb 1024]

ADAPTER_DIR is a PEFT adapter folder (``adapter_config.json`` +
``adapter_model.safetensors``), e.g. a ``checkpoint-*`` or ``final_adapter``.
OUT_DIR must not exist or be empty.
"""

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
OUT_DTYPE = torch.float16   # same as the old in-memory merge (fp16 keeps more of the small LoRA delta than bf16)

# PEFT saves "base_model.model.<module>.lora_A.weight" (older versions keep the adapter name: ".lora_A.default.weight")
_LORA_KEY = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")


def resolve_base(base):
    """Return a local folder with the base model's files: ``base`` itself if it is a folder, else the HF cache."""
    if Path(base).is_dir():
        return Path(base)
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(base, local_files_only=True))   # GPUServer already has it cached
    except Exception:
        return Path(snapshot_download(base))


def load_lora(adapter_dir):
    """Return ({module: (A, B)}, scale) from a PEFT adapter folder; refuse settings this merge doesn't handle."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    unsupported = [k for k in ("use_dora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern")
                   if cfg.get(k)]
    if unsupported:
        sys.exit(f"[stream-merge] adapter uses {unsupported}; merge it with merge_adapter.py instead")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    pairs = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as f:
        for key in f.keys():
            m = _LORA_KEY.match(key)
            if m is None:
                sys.exit(f"[stream-merge] unexpected tensor in adapter: {key}")
            pairs.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(key).float()
    broken = [mod for mod, ab in pairs.items() if set(ab) != {"A", "B"}]
    if broken:
        sys.exit(f"[stream-merge] lora_A/lora_B missing for: {broken[:5]}")
    return {mod: (ab["A"], ab["B"]) for mod, ab in pairs.items()}, scale


def plan_parts(shards, part_bytes):
    """Group every (shard, tensor name) into output parts of about ``part_bytes`` each (sizes at OUT_DTYPE)."""
    parts, current, size = [], [], 0
    elem = torch.tensor([], dtype=OUT_DTYPE).element_size()
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                n = math.prod(f.get_slice(name).get_shape()) * elem
                if current and size + n > part_bytes:
                    parts.append(current)
                    current, size = [], 0
                current.append((shard, name))
                size += n
    if current:
        parts.append(current)
    return parts


def stream_merge(adapter_dir, out_dir, base=BASE, part_mb=1024):
    """Write base + LoRA, merged and cast to fp16, into ``out_dir`` part by part."""
    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"[stream-merge] {out_dir} is not empty; remove it first (stale parts would be picked up)")
    base_dir = resolve_base(base)
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        sys.exit(f"[stream-merge] no .safetensors files in {base_dir}")
    lora, scale = load_lora(adapter_dir)

    parts = plan_parts(shards, part_mb * 1024 * 1024)
    names = {name for part in parts for _, name in part}
    missing = sorted(mod for mod in lora if f"{mod}.weight" not in names)
    if missing:   # catches a key-naming mismatch before anything is written
        sys.exit(f"[stream-merge] adapter modules not found in the base model: {missing[:5]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    weight_map, total, merged = {}, 0, 0
    for i, part in enumerate(parts, 1):
        fname = f"model-{i:05d}-of-{len(parts):05d}.safetensors"
        tensors = {}
        for shard, name in part:   # parts follow shard order, so reopening per tensor stays cheap (mmap)
            with safe_open(str(shard), framework="pt") as f:
                w = f.get_tensor(name)
            mod = name[:-len(".weight")] if name.endswith(".weight") else None
            if mod in lora:
                a, b = lora[mod]
                w = (w.float() + scale * (b @ a)).to(OUT_DTYPE)   # W + (alpha/r) * B @ A, in fp32
                merged += 1
            else:
                w = w.to(OUT_DTYPE)
            tensors[name] = w.contiguous()
            weight_map[name] = fname
            total += w.numel() * w.element_size()
        save_file(tensors, str(out_dir / fname), metadata={"format": "pt"})
        print(f"[stream-merge] wrote {fname} ({len(tensors)} tensors)", flush=True)
        del tensors

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    for src in base_dir.iterdir():   # config, generation config, tokenizer files
        if src.is_file() and not src.name.endswith(".safetensors") and src.name != "model.safetensors.index.json":
            shutil.copy(src, out_dir / src.name)
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():   # the weights are fp16 now, whatever the base was saved as
        cfg = json.loads(cfg_path.read_text())
        for key in ("torch_dtype", "dtype"):
            if key in cfg:
                cfg[key] = "float16"
        cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"[stream-merge] merged {merged} LoRA weights (scale {scale:g}) into {len(weight_map)} tensors -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("adapter_dir")
    p.add_argument("out_dir")
    p.add_argument("--base", default=BASE, help="base model id or local folder (default: %(default)s)")
    p.add_argument("--part-mb", type=int, default=1024, help="approximate size of each output part (default: %(default)s)")
    args = p.parse_args()
    stream_merge(args.adapter_dir, args.out_dir, args.base, args.part_mb)
