#!/usr/bin/env python3
###############################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
###############################################################################
"""Merge Open-Jev's LoRA adapter into its Qwen3.5 base: a plain safetensors model dir for qwen_convert.py.

    jev_merge.py <base_dir> <checkpoint_dir> <out_dir>

checkpoint_dir is Open-Jev's package/checkpoint (adapter/, head.pt, temperature.json, model.json). Every adapted
matrix W (in_proj_qkv, out_proj, q/k/v/o_proj of the decoder layers) becomes W + (alpha / r) * B @ A, computed
in fp32 and stored in the base dtype (bf16). The head and temperature are written to out_dir/jev_head.json
(4096 weights + bias + temperature) for the engine. Everything else is copied unchanged.
"""
import json
import pathlib
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ADAPTER_PREFIX = "base_model.model."
BASE_PREFIX = "model.language_model."


def load_adapter(ckpt):
    cfg = json.loads((ckpt / "adapter/adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs = {}
    with safe_open(str(ckpt / "adapter/adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            stem, part = k.split(".lora_")
            name = BASE_PREFIX + stem[len(ADAPTER_PREFIX):] + ".weight"
            pairs.setdefault(name, {})[part.split(".")[0]] = f.get_tensor(k).float()
    return {n: (p["B"] @ p["A"]) * scale for n, p in pairs.items()}, scale


def main():
    base, ckpt, out = (pathlib.Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    deltas, scale = load_adapter(ckpt)
    print(f"[jev_merge] {len(deltas)} adapted matrices, scale {scale}")
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    merged = set()
    for shard in sorted(set(idx["weight_map"].values())):
        tensors = {}
        with safe_open(str(base / shard), "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    assert tuple(t.shape) == tuple(deltas[k].shape), (k, t.shape, deltas[k].shape)
                    t = (t.float() + deltas[k]).to(t.dtype)
                    merged.add(k)
                tensors[k] = t
        save_file(tensors, str(out / shard), metadata=meta)
        print(f"[jev_merge] {shard}: {len(tensors)} tensors")
    missing = set(deltas) - merged
    if missing:
        sys.exit(f"adapter tensors without a base weight: {sorted(missing)[:4]}")
    for p in base.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out / p.name)
    head = torch.load(ckpt / "head.pt", map_location="cpu", weights_only=True)
    temp = json.loads((ckpt / "temperature.json").read_text())["temperature"]
    (out / "jev_head.json").write_text(json.dumps({"weight": head["weight"].float().flatten().tolist(),
                                                   "bias": float(head["bias"].float().item()),
                                                   "temperature": temp}))
    print(f"[jev_merge] merged {len(merged)} matrices -> {out}; head {tuple(head['weight'].shape)} temperature {temp}")


if __name__ == "__main__":
    main()
