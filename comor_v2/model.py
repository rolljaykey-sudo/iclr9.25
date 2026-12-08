"""CoMoR 2.0 student. Inputs contain diagnostics from the independent probe."""

import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


VARIANTS = {
    "T": "text_only",
    "G": "global_gate",
    "P": "pairwise_gate",
    "C": "comor_full",
    "C_post": "comor_full_post_av",
}


def canonical_variant(name):
    for key, description in VARIANTS.items():
        if name in (key, description):
            return key
    raise ValueError(f"Unsupported CoMoR variant: {name}")


class LoRALinear(nn.Module):
    """Frozen linear map plus a low-rank update with FP32 master parameters."""

    def __init__(self, base, r=8, alpha=16, dropout=0.05):
        super().__init__()
        if not isinstance(base, nn.Linear) or r < 1:
            raise ValueError("LoRALinear needs an nn.Linear and a positive rank")
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / r
        kwargs = {"dtype": torch.float32, "device": base.weight.device}
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, **kwargs))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, **kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        low_rank = F.linear(self.dropout(x), self.lora_A.to(dtype=x.dtype))
        update = F.linear(low_rank, self.lora_B.to(dtype=x.dtype))
        return base + (self.scaling * update).to(dtype=base.dtype)


def inject_qv_lora(backbone, layers=None, r=8, alpha=16, dropout=0.05):
    indices = list(range(len(backbone.layers))) if layers is None else list(layers)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("LoRA layer indices must be distinct and nonempty")
    if any(not isinstance(i, int) or i < 0 or i >= len(backbone.layers) for i in indices):
        raise ValueError("LoRA layer index outside the Qwen decoder")
    for i in sorted(indices):
        attn = backbone.layers[i].self_attn
        for name in ("q_proj", "v_proj"):
            setattr(attn, name, LoRALinear(getattr(attn, name), r, alpha, dropout))


def _fp32_qk_forward(self, hidden_states, attention_mask=None, position_ids=None,
                     past_key_value=None, output_attentions=False, use_cache=False,
                     cache_position=None):
    """Cache-free Transformers 4.44 Qwen2 attention, promoting before the QK product."""
    if past_key_value is not None or use_cache or attention_mask is None or attention_mask.ndim != 4:
        raise ValueError("Expected an explicit causal mask and a cache-free forward")
    b, n, _ = hidden_states.shape
    query = self.q_proj(hidden_states).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
    key = self.k_proj(hidden_states).view(b, n, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value = self.v_proj(hidden_states).view(b, n, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(value, seq_len=n)
    query, key = apply_rotary_pos_emb(query, key, cos, sin, position_ids)
    key = repeat_kv(key, self.num_key_value_groups)
    value = repeat_kv(value, self.num_key_value_groups)
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-2, -1) / math.sqrt(self.head_dim)
        probs = torch.softmax(scores + attention_mask[..., :n].float(), dim=-1)
    probs = F.dropout(probs.to(value.dtype), self.attention_dropout, self.training)
    hidden = (probs @ value).transpose(1, 2).reshape(b, n, self.hidden_size)
    return self.o_proj(hidden), probs if output_attentions else None, None


def compact_left_padding(embeddings, mask):
    """Move all holes to the left without reordering valid positions; final READ stays last."""
    mask = mask.bool()
    positions = torch.arange(mask.shape[1], device=mask.device)[None, :]
    order = (positions + mask.long() * mask.shape[1]).argsort(dim=1)
    embeddings = embeddings.gather(1, order[..., None].expand_as(embeddings))
    mask = mask.gather(1, order)
    position_ids = (mask.long().cumsum(1) - 1).clamp_min(0)
    return embeddings, mask.long(), position_ids


def build_4d_causal_mask(mask, dtype):
    """Build exact HF inverted 4D causal+padding mask in FP32 (PyTorch 2.0 CUDA lacks BF16 triu)."""
    b, s = mask.shape
    min_val = torch.finfo(dtype).min
    causal = torch.full((s, s), fill_value=min_val, dtype=torch.float32, device=mask.device)
    if s != 1:
        causal = torch.triu(causal, diagonal=1)
    causal = causal[None, None, :, :].expand(b, 1, s, s).clone()
    pad_mask = (causal + mask[:, None, None, :].to(torch.float32)) == 0
    causal = causal.masked_fill(pad_mask, min_val)
    return causal.to(dtype)


def routing_features(probabilities, quality, presence, pairwise=False):
    """Return [batch, A/V, 10]; every input from an unavailable modality is suppressed."""
    with torch.autocast(device_type=probabilities.device.type, enabled=False):
        prob = probabilities.float()
        valid = presence.bool()
        anchors = torch.linspace(-1, 1, 7, device=prob.device, dtype=torch.float32)
        mu = (prob * anchors).sum(-1)
        ambiguity = 2 * torch.minimum(prob[..., :3].sum(-1), prob[..., 4:].sum(-1))
        delta = ((mu[:, 1:] - mu[:, :1]) / 2).masked_fill(~valid, 0)
        local_u = ambiguity[:, 1:].masked_fill(~valid, 0)
        local_q = quality.float().masked_fill(~valid, 0)
        # For seven equally spaced anchors on [-1,1], W1/2 is the mean CDF gap.
        cdf = prob[:, 1:].cumsum(-1)[..., :-1]
        distance = (cdf[:, 0] - cdf[:, 1]).abs().mean(-1)
        coalition = (delta.prod(-1) * (1 - distance))[:, None].expand_as(delta)
        features = torch.stack((
            mu[:, :1].expand_as(delta), delta, delta.flip([1]), coalition,
            ambiguity[:, :1].expand_as(delta), local_u, local_u.flip([1]),
            local_q, local_q.flip([1]), valid.float().flip([1]),
        ), dim=-1)
        if pairwise:
            features[..., [2, 3, 6, 8, 9]] = 0
        return features


class WindowEncoder(nn.Module):
    """Encode real time steps, then attend separately to four relative time windows."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, 64)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.queries = nn.Parameter(torch.empty(4, 128))
        nn.init.normal_(self.queries, std=1 / math.sqrt(128))
        self.norm = nn.LayerNorm(128)
        self.projection = nn.Linear(128, output_dim)
        self.output_norm = nn.LayerNorm(output_dim, elementwise_affine=False)

    def forward(self, frames, lengths):
        b, n, _ = frames.shape
        if n < 1:
            raise ValueError("Pad missing streams to at least one frame")
        length = lengths.reshape(b).to(device=frames.device, dtype=torch.long)
        if ((length < 0) | (length > n)).any():
            raise ValueError("Length outside padded frame tensor")
        inputs = self.input_projection(frames.float())
        packed = pack_padded_sequence(inputs, length.clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        states, _ = self.gru(packed)
        states, _ = pad_packed_sequence(states, batch_first=True, total_length=n)
        step = torch.arange(n, device=frames.device)[None, None, :]
        window = torch.arange(4, device=frames.device)[None, :, None]
        span = length[:, None, None]
        start = window * span // 4
        # Very short clips reuse real frames for otherwise empty windows.
        stop = torch.maximum((window + 1) * span // 4, start + 1)
        valid = (step >= start) & (step < stop) & (step < span)
        scores = torch.einsum("blh,kh->bkl", states, self.queries).float()
        attention = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1)
        pooled = torch.bmm((attention * valid).to(states.dtype), states)
        return self.output_norm(self.projection(self.norm(pooled)))


@torch.no_grad()
def mean_embedding_rms(embedding):
    """Average of per-token RMS values; chunk to avoid a FP32 copy of the vocabulary."""
    weight = embedding.weight.detach()
    total = torch.zeros((), device=weight.device, dtype=torch.float64)
    for chunk in weight.split(1024):
        row_rms = chunk.float().norm(dim=-1) / math.sqrt(weight.shape[1])
        total += row_rms.sum(dtype=torch.float64)
    return (total / weight.shape[0]).float()


class CoMoRModel(nn.Module):
    def __init__(self, backbone, audio_dim, vision_dim, variant="C", backbone_mode="lora",
                 lora_layers=None, r=8, alpha=16, dropout=0.05, checkpointing=True, fp32_qk=False):
        super().__init__()
        self.variant = canonical_variant(variant)
        if backbone_mode not in ("lora", "frozen"):
            raise ValueError(f"Unknown backbone_mode: {backbone_mode}")
        self.backbone_mode = backbone_mode
        self.backbone = backbone.requires_grad_(False)
        # The eager mask path supplies the additive causal + key-padding mask to each layer.
        backbone.config.use_cache = False
        if fp32_qk:
            backbone.config._attn_implementation = "eager"
            for layer in backbone.layers:
                attn = layer.self_attn
                attn.forward = MethodType(_fp32_qk_forward, attn)
        if checkpointing:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            backbone.gradient_checkpointing_disable()
        embedding = backbone.get_input_embeddings()
        hidden = backbone.config.hidden_size
        device = embedding.weight.device
        rng_devices = [device.index] if device.type == "cuda" else []
        # Keep shared initialization and the caller's training RNG aligned across ablations.
        with torch.random.fork_rng(devices=rng_devices):
            if backbone_mode == "lora":
                inject_qv_lora(backbone, lora_layers, r, alpha, dropout)
        self.readout = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.GELU(),
                                     nn.Dropout(0.1), nn.Linear(128, 2))
        if self.variant != "T":
            with torch.random.fork_rng(devices=rng_devices):
                self.audio_encoder = WindowEncoder(audio_dim, hidden)
                self.vision_encoder = WindowEncoder(vision_dim, hidden)
                rms = mean_embedding_rms(embedding)
                self.register_buffer("embedding_rms", rms, persistent=False)
                self.null_anchors = nn.Parameter(torch.empty(2, 4, hidden, device=device))
                with torch.no_grad():
                    nn.init.normal_(self.null_anchors)
                    self.null_anchors.copy_(F.layer_norm(self.null_anchors, (hidden,)) * rms)
                if self.variant == "G":
                    self.global_logits = nn.Parameter(torch.zeros(2))
                else:
                    self.router = nn.Sequential(nn.Linear(10, 16), nn.GELU(), nn.Linear(16, 1))
                    nn.init.normal_(self.router[-1].weight, std=0.01)
                    nn.init.zeros_(self.router[-1].bias)
                    self.modality_bias = nn.Parameter(torch.zeros(2))
        # Move new modules to a possibly already resident backbone without altering dtype.
        self.to(device=device)

    def _presence(self, batch, presence):
        available = batch["presence"].bool()
        if self.variant == "T":
            return torch.zeros_like(available)
        return available if presence is None else available & presence.bool()

    def _gate_logits(self, batch, available):
        if self.variant == "T":
            return torch.zeros_like(available, dtype=torch.float32)
        if self.variant == "G":
            return self.global_logits[None, :].expand(available.shape[0], -1)
        features = routing_features(batch["probabilities"], batch["quality"], available,
                                    pairwise=self.variant == "P")
        with torch.autocast(device_type=available.device.type, enabled=False):
            return self.router(features).squeeze(-1) + self.modality_bias

    def compute_gates(self, batch, presence=None):
        available = self._presence(batch, presence)
        return self._gate_logits(batch, available).sigmoid() * available

    def _evidence(self, batch):
        audio = self.audio_encoder(batch["audio"], batch["audio_lengths"])
        vision = self.vision_encoder(batch["vision"], batch["vision_lengths"])
        return torch.stack([audio, vision], dim=1).float() * self.embedding_rms

    def _interpolate(self, evidence, gates):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            null = self.null_anchors[None, ...]
            return null + gates.float()[:, :, None, None] * (evidence.float() - null)

    def _sequence(self, batch, available, gates):
        """Construct [B,S,H], [B,S] and continuous per-example RoPE positions."""
        token_ids = batch["token_ids"]
        b = token_ids.shape[0]
        embed = self.backbone.get_input_embeddings()
        text = embed(token_ids)
        prompt_ids = torch.as_tensor(batch["prompt_ids"], device=text.device, dtype=torch.long)
        if prompt_ids.ndim != 1 or prompt_ids.numel() == 0:
            raise ValueError("prompt_ids must be a shared 1D suffix ending in a READ token")
        bos_id = torch.as_tensor(batch["bos_id"], device=text.device, dtype=torch.long)
        bos = embed(bos_id.reshape(1, 1)).expand(b, -1, -1)
        prompt = embed(prompt_ids[None, :]).expand(b, -1, -1)
        parts = [(bos, torch.ones(b, 1, device=text.device, dtype=torch.bool))]
        text_part = (text, batch["token_mask"].bool())
        if self.variant == "T":
            parts.append(text_part)
        else:
            av = self._interpolate(self._evidence(batch), gates).to(text.dtype)
            av_part = (av.flatten(1, 2), available.repeat_interleave(4, dim=1))
            parts.extend((text_part, av_part) if self.variant == "C_post" else (av_part, text_part))
        parts.append((prompt, torch.ones(b, len(prompt_ids), device=text.device, dtype=torch.bool)))
        return compact_left_padding(torch.cat([p[0] for p in parts], dim=1),
                                    torch.cat([p[1] for p in parts], dim=1))

    def forward(self, batch, presence=None, gate_override=None):
        available = self._presence(batch, presence)
        logits = self._gate_logits(batch, available)
        gates = logits.sigmoid() * available
        if gate_override is not None:
            override = torch.as_tensor(gate_override, device=gates.device, dtype=torch.float32)
            gates = torch.broadcast_to(override, gates.shape) * available
        embeddings, mask, positions = self._sequence(batch, available, gates)
        causal_mask = build_4d_causal_mask(mask, embeddings.dtype)
        out = self.backbone(inputs_embeds=embeddings, attention_mask=causal_mask, position_ids=positions,
                            use_cache=False, return_dict=True)
        with torch.autocast(device_type=gates.device.type, enabled=False):
            scores = self.readout(out.last_hidden_state[:, -1].float())
        return {"z_hat": scores[:, 0], "polarity": scores[:, 1],
                "gates": gates, "gate_logits": logits}

    @torch.no_grad()
    def tangent_audit(self, batch):
        if self.variant == "T":
            raise ValueError("A multimodal variant is required for the tangent audit")
        evidence = self._evidence(batch)
        available = batch["presence"].bool()
        if not available.any():
            raise ValueError("A real A/V observation is required for the tangent audit")
        dtype = self.backbone.get_input_embeddings().weight.dtype
        norm = self.backbone.layers[0].input_layernorm
        low = self._interpolate(evidence, torch.full_like(available, 0.1, dtype=torch.float32))
        high = self._interpolate(evidence, torch.full_like(available, 0.9, dtype=torch.float32))
        low, high = norm(low.to(dtype)).float(), norm(high.to(dtype)).float()
        change = (high-low).norm(dim=-1) / low.norm(dim=-1).clamp_min(1e-12)
        change = change[available].flatten()
        # Measure direction separately: a pure rescaling has zero unit-vector distance.
        directions = (F.normalize(high, dim=-1) - F.normalize(low, dim=-1)).norm(dim=-1)
        directions = directions[available].flatten()
        return {"slots": change.numel(), "median_relative_change": change.median().item(),
                "fraction_above_1e-3": (change > 1e-3).float().mean().item(),
                "median_unit_direction_change": directions.median().item(),
                "direction_fraction_above_1e-3": (directions > 1e-3).float().mean().item(),
                "min_relative_change": change.min().item()}
