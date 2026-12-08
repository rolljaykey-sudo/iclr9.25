"""Trusted local QWenModel, loaded decoder-only from the fused-QKV checkpoint."""
import json

import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_utils import no_init_weights

from ..lora import QVProjection


class Qwen18(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder.requires_grad_(False)
        self.width = decoder.config.hidden_size

    @property
    def layers(self):
        return self.decoder.h

    def add_adapter(self, layer, rank, split):
        base = layer.attn.c_attn
        if (base.in_features, base.out_features, layer.attn.split_size) != (2048, 6144, 2048):
            raise ValueError("Unexpected QWen-1.8B fused QKV layout")
        layer.attn.c_attn = QVProjection(base, rank, split, fused=True)

    def embed(self, ids):
        return self.decoder.drop(self.decoder.wte(ids))

    def norm(self, x):
        return self.decoder.ln_f(x)

    def prepare(self, real, dtype):
        # Native QWen builds the triangular boolean mask inside attention. All
        # valid sequences are contiguous starting at 0, so native RoPE is exact.
        length = real.shape[1]
        if length > self.decoder.seq_length:
            raise ValueError("Stage 3 compact sequences exceed the native NTK base length")
        mask = (~real)[:, None, None, :].to(dtype) * torch.finfo(dtype).min
        # Native QWen keeps this cache across calls. A validation forward may
        # precede another training epoch, whose backward saves the rotary values.
        with torch.inference_mode(False), torch.no_grad():
            rotary = self.decoder.rotary_emb(length, ntk_alpha=1.0)
        return mask, [rotary]

    def run_layer(self, layer, x, mask, positions):
        return layer(x, rotary_pos_emb_list=positions, attention_mask=mask, use_cache=False)[0]


def load(directory, device):
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=True)
    cfg.bf16, cfg.fp32, cfg.fp16 = True, False, False
    cfg.use_flash_attn = cfg.use_cache = False
    decoder_type = get_class_from_dynamic_module("modeling_qwen.QWenModel", str(directory),
                                                 local_files_only=True)
    # Empty CPU nn.Linear allocations reserve virtual addresses without
    # touching the pages. Replace them individually with BF16 device tensors.
    with no_init_weights():
        decoder = decoder_type(cfg)
    if len(decoder.h) != 24:
        raise ValueError("Expected 24 QWen-1.8B blocks")
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    for name, original in list(decoder.named_parameters()):
        key = "transformer." + name
        filename = directory / index[key]
        if filename.parent != directory:
            raise ValueError("Invalid decoder shard path")
        with safe_open(str(filename), framework="pt", device="cpu") as file:
            view = file.get_slice(key)
            if tuple(view.get_shape()) != tuple(original.shape):
                raise ValueError(f"Shape mismatch for {key}")
            target = torch.empty_like(original, device=device, dtype=torch.bfloat16)
            rows = max(1, (4 * 1024**2) // max(1, original.numel() // original.shape[0]))
            for start in range(0, original.shape[0], rows):
                target[start:start + rows].copy_(view[start:start + rows])
        parent, leaf = name.rsplit(".", 1)
        setattr(decoder.get_submodule(parent), leaf, nn.Parameter(target, requires_grad=False))
    return Qwen18(decoder.to(device=device))
