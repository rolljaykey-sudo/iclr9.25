"""Native transformers 4.44 Qwen2 decoder and its GQA projection widths."""
from types import MethodType

from torch import nn
from ...model import _fp32_qk_forward, build_4d_causal_mask
from ...stage2.experts import stream_backbone
from ..lora import QVProjection


class Qwen25(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder.requires_grad_(False)
        decoder.config.use_cache = False
        self.width = decoder.config.hidden_size
        for layer in self.layers:
            layer.self_attn.forward = MethodType(_fp32_qk_forward, layer.self_attn)

    @property
    def layers(self):
        return self.decoder.layers

    def add_adapter(self, layer, rank, split):
        attn = layer.self_attn
        if (attn.q_proj.out_features, attn.v_proj.out_features) != (3584, 512):
            raise ValueError("Unexpected Qwen2.5-7B Q/V widths")
        attn.q_proj = QVProjection(attn.q_proj, rank, split)
        attn.v_proj = QVProjection(attn.v_proj, rank, split)

    def embed(self, ids):
        return self.decoder.embed_tokens(ids)

    def norm(self, x):
        return self.decoder.norm(x)

    def prepare(self, real, dtype):
        positions = (real.long().cumsum(-1) - 1).clamp_min(0)
        return build_4d_causal_mask(real, dtype), positions

    def run_layer(self, layer, x, mask, positions):
        return layer(x, attention_mask=mask, position_ids=positions, use_cache=False)[0]


def load(directory, device):
    decoder = stream_backbone(directory, device)
    if len(decoder.layers) != 28:
        raise ValueError("Expected 28 Qwen2.5-7B decoder blocks")
    return Qwen25(decoder)
