"""Two-zone Qwen2.5 decoder with four private, single-pass readouts."""
from contextvars import ContextVar
from functools import partial
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from ..model import mean_embedding_rms
from ..stage2.data import collate_batch
from ..stage3.backends import load_backend, load_tokenizer
from ..stage3.backends.qwen25 import Qwen25
from ..stage3.data import START, TEXT_PROMPTS
from ..stage3.model import FRAME_WIDTHS, MODALITIES
from ..stage3_pure.model import PureOutputHead
from . import ROLES
from .encoder import SiteRefresh, TemporalEncoder


BACKBONE = "qwen25_7b"
# Re-established for every native block call, including checkpoint recomputation.
_block_context = ContextVar("onepass_v3_block_context")


def make_collator(tokenizer, profile):
    profile = {"mosei": "mosi", "simsv2": "sims"}.get(profile, profile)
    prompt = list(tokenizer.encode(TEXT_PROMPTS[profile], add_special_tokens=False))
    if len(prompt) < 2:
        raise ValueError("The text prompt must contain at least two tokens")
    beginning = getattr(tokenizer, "eos_token_id", None)
    if beginning is None:
        beginning = START[BACKBONE]

    def collate(rows):
        batch = collate_batch(rows)
        words = tokenizer(batch["raw_text"], add_special_tokens=False, truncation=True,
                          max_length=128)["input_ids"]
        n = torch.tensor([len(w) for w in words], dtype=torch.long)
        r = n.clamp_max(32)
        clean = [[beginning] + w + prompt for w in words]
        cmax = max(map(len, clean))
        rmax = min(32, max(map(len, words)))
        input_ids = []
        for prefix, w in zip(clean, words):
            tail = w[-32:]
            # The first 13 multimodal positions are B_M, two banks and two cue pairs.
            input_ids.append(prefix + [beginning] * (cmax-len(prefix) + 13)
                             + tail + [beginning] * (rmax-len(tail) + 2))
        batch.update(input_ids=torch.tensor(input_ids), n_words=n, n_replay=r,
                     t_idx=n + len(prompt), clean_width=cmax)
        return batch
    return collate


def effective_presence(batch, actions=None):
    present = batch["presence"].bool()
    lengths = torch.stack([batch[m + "_lengths"].to(present.device) for m in MODALITIES], -1)
    present = present & (lengths > 0)
    if actions is None:
        return present
    actions = torch.as_tensor(actions, device=present.device)
    if actions.ndim == 0:
        actions = actions.expand(len(present))
    if actions.dtype != torch.long or actions.shape != (len(present),):
        raise ValueError("Expected one integer SSD action per row")
    codes = present.new_tensor([[1, 1], [1, 1], [1, 0], [0, 1], [0, 0]])
    return present & codes.index_select(0, actions)


def build_geometry(batch, present):
    """Return a boolean [batch,1,query,key] permission matrix and absolute RoPE IDs."""
    b, length = batch["input_ids"].shape
    c = batch["clean_width"]
    dev = present.device
    seq = torch.arange(length, device=dev)
    n, r, t = (batch[k] for k in ("n_words", "n_replay", "t_idx"))
    a, v = present.unbind(-1)
    both = a & v
    causal = seq[:, None] >= seq[None, :]
    allowed = torch.eye(length, dtype=torch.bool, device=dev).expand(b, -1, -1).clone()
    clean = seq[:c] <= t[:, None]
    allowed[:, :c, :c] |= clean[:, :, None] & causal[:c, :c]
    positions = torch.zeros((b, length), dtype=torch.long, device=dev)
    positions[:, :c] = (seq[:c]+8) * clean

    for j, enabled in enumerate((a, v)):
        bank = slice(c + 1 + 4*j, c + 5 + 4*j)
        cue = slice(c + 9 + 2*j, c + 11 + 2*j)
        allowed[:, bank, c] |= enabled[:, None]
        allowed[:, bank, bank] |= enabled[:, None, None] & causal[bank, bank]
        allowed[:, cue, c] |= enabled[:, None]
        allowed[:, cue, 1:c] |= enabled[:, None, None] & clean[:, None, 1:]
        allowed[:, cue, bank] |= enabled[:, None, None]
        allowed[:, cue, cue] |= enabled[:, None, None] & causal[cue, cue]
        positions[:, bank] = torch.arange(1+4*j, 5+4*j, device=dev) * enabled[:, None]
        positions[:, cue] = (t[:, None]+torch.arange(9, 11, device=dev)) * enabled[:, None]

    suffix = slice(c + 13, length)
    replay = slice(c + 13, length - 2)
    offsets = seq[suffix] - (c + 13)
    # TAV's own valid span includes the two final cues beyond replay padding.
    active = both[:, None] & ((offsets < r[:, None]) | (seq[suffix] >= length-2))
    original = (seq[1:c] <= (n-r)[:, None])
    allowed[:, suffix, 1:c] |= active[:, :, None] & original[:, None, :]
    allowed[:, suffix, c:c+9] |= active[:, :, None]
    allowed[:, suffix, suffix] |= (active[:, :, None] & active[:, None, :]
                                   & causal[suffix, suffix])
    positions[:, replay] = ((9 + (n-r)[:, None] + seq[replay] - (c+13))
                            * active[:, :-2])
    positions[:, -2:] = (n[:, None]+torch.arange(9, 11, device=dev)) * both[:, None]
    return allowed[:, None], positions


class FastLowRank(nn.Module):
    """FP32 master LoRA weights executed in activation dtype without full-span FP32 casts."""
    def __init__(self, inputs, outputs, rank=8):
        super().__init__()
        self.down = nn.Linear(inputs, rank, bias=False)
        self.up = nn.Linear(rank, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        if self.training:
            x = F.dropout(x, .05, True)
        dt = x.dtype
        low = F.linear(x, self.down.weight if dt == torch.float32 else self.down.weight.to(dt))
        up = F.linear(low, self.up.weight if dt == torch.float32 else self.up.weight.to(dt))
        return up * 2.


class SpanProjection(nn.Module):
    def __init__(self, base, upper):
        super().__init__()
        self.base = base
        roles = ("T", "Mbank", "TA", "TV", "TAV") if upper else ("T", "M")
        self.adapters = nn.ModuleDict({role: FastLowRank(base.in_features, base.out_features, 8)
                                       for role in roles})

    def forward(self, hidden):
        c, frozen = _block_context.get()
        ends = ([c, c+9, c+11, c+13, hidden.shape[1]] if "TA" in self.adapters
                else [c, hidden.shape[1]])
        start, deltas = 0, []
        for (role, adapter), end in zip(self.adapters.items(), ends):
            span = hidden[:, start:end]
            if role == "T" and frozen:
                span = span.detach()
            deltas.append(adapter(span))
            start = end
        return self.base(hidden) + torch.cat(deltas, dim=1)


def _attend(query, key, value, allowed, dropout, training):
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-1, -2) / math.sqrt(query.shape[-1])
        probs = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
    probs = F.dropout(probs.to(value.dtype), dropout, training)
    return probs @ value


def _attention(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
               output_attentions=False, use_cache=False, cache_position=None, **kwargs):
    if past_key_value is not None or use_cache or output_attentions:
        raise ValueError("One-pass attention requires cache-free hidden-state output")
    b, length, _ = hidden_states.shape
    def project(linear, heads):
        return linear(hidden_states).view(b, length, heads, self.head_dim).transpose(1, 2)
    q = project(self.q_proj, self.num_heads)
    k = project(self.k_proj, self.num_key_value_heads)
    v = project(self.v_proj, self.num_key_value_heads)
    # Absolute positions can exceed the physical clean prefix; the complete graph
    # includes 15 extra positions and always bounds the largest absolute ID.
    cos, sin = self.rotary_emb(v, seq_len=length)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)
    if self.training:
        c, frozen = _block_context.get()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
            clean = _attend(q[:, :, :c], k[:, :, :c], v[:, :, :c],
                            attention_mask[:, :, :c, :c], self.attention_dropout, not frozen)
        mk = torch.cat((k[:, :, :c].detach(), k[:, :, c:]), dim=2)
        mv = torch.cat((v[:, :, :c].detach(), v[:, :, c:]), dim=2)
        multi = _attend(q[:, :, c:], mk, mv, attention_mask[:, :, c:],
                        self.attention_dropout, True)
        out = torch.cat((clean, multi), dim=2)
    else:
        out = _attend(q, k, v, attention_mask, self.attention_dropout, False)
    out = out.transpose(1, 2).reshape(b, length, self.hidden_size)
    return self.o_proj(out), None, None


def _phase_aware_mlp(self, hidden):
    c, frozen = _block_context.get()
    native = type(self).forward
    if not (frozen and self.training and torch.is_grad_enabled()):
        return native(self, hidden)
    # Phase II needs the frozen text activations as next-layer K/V, but
    # backward only needs the much shorter multimodal panel of the Qwen MLP.
    with torch.no_grad():
        clean = native(self, hidden[:, :c])
    return torch.cat((clean, native(self, hidden[:, c:])), dim=1)


class OnePassModelV3(nn.Module):
    def __init__(self, backend, dataset, *, prompt_ids=None, checkpointing=True,
                 split_at=24, refresh_at=14):
        super().__init__()
        if dataset not in FRAME_WIDTHS:
            raise ValueError(f"Unregistered dataset {dataset!r}")
        if not isinstance(backend, Qwen25):
            backend = Qwen25(backend)
        self.backend = backend.requires_grad_(False)
        self.dataset = dataset
        self.checkpointing = checkpointing
        self.refresh_at = refresh_at
        self.text_frozen = False
        hidden = backend.width
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            for name in ("q_proj", "v_proj"):
                setattr(attn, name, SpanProjection(getattr(attn, name), i >= split_at))
            attn.forward = MethodType(_attention, attn)
            layer.mlp.forward = MethodType(_phase_aware_mlp, layer.mlp)
        widths = (96, 192)
        self.encoders = nn.ModuleList([TemporalEncoder(d, w)
                                      for d, w in zip(FRAME_WIDTHS[dataset], widths)])
        self.bank = nn.ModuleList(nn.Linear(w, hidden, bias=False) for w in widths)
        self.refresh = nn.ModuleList(
            SiteRefresh(hidden, widths)
            for _ in range(min(4, max(0, len(self.layers) - refresh_at)))
        )
        chinese = dataset in ("sims", "simsv2")
        self.outputs = nn.ModuleDict({role: PureOutputHead(hidden, chinese) for role in ROLES})
        embedding = self.backend.decoder.embed_tokens
        if prompt_ids is None:
            prompt_ids = load_tokenizer(BACKBONE).encode(
                TEXT_PROMPTS["sims" if chinese else "mosi"], add_special_tokens=False)
        if len(prompt_ids) < 2:
            raise ValueError("Need the final two base text prompt IDs to initialize the cues")
        with torch.no_grad():
            self.register_buffer("embedding_rms", mean_embedding_rms(embedding), persistent=False)
            pair = embedding(torch.as_tensor(prompt_ids[-2:], device=embedding.weight.device)).float()
            self.cues = nn.Parameter(pair.repeat(3, 1, 1))
        self._fit_names = frozenset(name for name, p in self.named_parameters() if p.requires_grad)

    @property
    def layers(self):
        return self.backend.layers

    def text_parameter_names(self):
        return {n for n in self._fit_names if ".adapters.T." in n or n.startswith("outputs.T.")}

    def cue_parameter_names(self):
        return {"cues"}

    def named_fit_parameters(self):
        text = self.text_parameter_names()
        for name, param in self.named_parameters():
            if name not in self._fit_names:
                continue
            role = "T" if name in text else "M"
            category = "lora" if ".adapters." in name else ("cue" if name == "cues" else "main")
            decay = param.ndim > 1 and category != "cue" and not name.endswith(".bias")
            yield role, category, decay, name, param

    def parameter_groups(self):
        groups = {"lora": [], "encoder": [], "head": []}
        for _, category, _, name, param in self.named_fit_parameters():
            group = "lora" if category == "lora" else ("head" if name.startswith("outputs.") else "encoder")
            if param.requires_grad:
                groups[group].append(param)
        return groups

    def _fix_text_dropout(self):
        self.outputs["T"].eval()
        for layer in self.layers:
            for linear in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                linear.adapters["T"].eval()

    def freeze_text(self):
        self.text_frozen = True
        for role, _, _, _, param in self.named_fit_parameters():
            if role == "T":
                param.requires_grad_(False)
                param.grad = None
        self._fix_text_dropout()

    def train(self, mode=True):
        super().train(mode)
        if self.text_frozen:
            self._fix_text_dropout()
        return self

    def _block(self, layer, allowed, positions, c, hidden):
        token = _block_context.set((c, self.text_frozen))
        try:
            out = self.backend.run_layer(layer, hidden, allowed, positions)
            if self.text_frozen and self.training:
                out = torch.cat((out[:, :c].detach(), out[:, c:]), dim=1)
            return out
        finally:
            _block_context.reset(token)

    def _readout_refresh(self, x, c, slots, present, site_module):
        idx = (c + 10, c + 12, x.shape[1] - 1)
        receivers = torch.stack((x[:, idx[0]], x[:, idx[1]], x[:, idx[2]]), dim=1)
        updated = site_module(receivers, slots, present)
        out = x.clone() if torch.is_grad_enabled() else x
        out[:, idx[0]] = updated[:, 0]
        out[:, idx[1]] = updated[:, 1]
        out[:, idx[2]] = updated[:, 2]
        return out

    def forward(self, batch, ssd_actions=None):
        present = effective_presence(batch, ssd_actions)
        allowed, positions = build_geometry(batch, present)
        c = batch["clean_width"]
        embedded = self.backend.embed(batch["input_ids"])
        slots, banks = [], []
        for j, name in enumerate(MODALITIES):
            lengths = batch[name + "_lengths"].to(present.device).masked_fill(~present[:, j], 0)
            sensor = self.encoders[j](batch[name], lengths)
            slots.append(sensor)
            banks.append(self.bank[j](sensor) * self.embedding_rms)
        # Unused bank slots are exactly zero. Masked cue/replay states have
        # self-only rows and cannot be read by an active token.
        b = len(embedded)
        cues = self.cues.to(embedded.dtype).expand(b, -1, -1, -1)
        x = torch.cat((embedded[:, :c+1], *(bank.to(embedded.dtype) for bank in banks),
                       cues[:, :2].reshape(b, 4, -1), embedded[:, c+13:-2], cues[:, 2]), dim=1)
        for i, layer in enumerate(self.layers):
            if self.refresh_at <= i < self.refresh_at + len(self.refresh):
                x = self._readout_refresh(x, c, slots, present, self.refresh[i-self.refresh_at])
            block = partial(self._block, layer, allowed, positions, c)
            if self.training and self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        row = torch.arange(b, device=x.device)
        terminals = (x[row, batch["t_idx"]], x[:, c+10], x[:, c+12], x[:, -1])
        result = {role: self.outputs[role](self.backend.norm(state)) for role, state in zip(ROLES, terminals)}
        a, v = present.unbind(-1)
        for name in result["T"]:
            text = result["T"][name].detach()
            audio, video = (result[role][name] for role in ("TA", "TV"))
            full = result["TAV"][name]
            ma, mv = (mask[:, None] if text.ndim == 2 else mask for mask in (a, v))
            result["TA"][name] = torch.where(ma, audio, text)
            result["TV"][name] = torch.where(mv, video, text)
            result["TAV"][name] = torch.where(ma, torch.where(mv, full, audio), torch.where(mv, video, text))
        result["presence"] = present
        return result


def build_model(dataset, device):
    device = torch.device(device)
    return OnePassModelV3(load_backend(BACKBONE, device), dataset).to(device)
