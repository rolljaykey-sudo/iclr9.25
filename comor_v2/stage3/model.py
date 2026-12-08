"""Single-decoder causal T/G estimator with four upper evidence-injection sites."""
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint

from .backends import load_backend, load_tokenizer
from .lora import LowRank, projection_roles


# Native normalized frame widths, in audio/vision order.
FRAME_WIDTHS = {"mosi": (5, 20), "mosei": (74, 35), "sims": (33, 709), "simsv2": (25, 177)}
MODALITIES = ("audio", "vision")


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class Evidence(nn.Module):
    def __init__(self, inputs, hidden, conditioned):
        super().__init__()
        self.frame = nn.Linear(inputs, 64)
        self.encoder = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.frame_key = nn.Linear(128, 64, bias=False)
        self.quarter_query = nn.Parameter(torch.empty(4, 64))
        nn.init.normal_(self.quarter_query, std=1 / math.sqrt(64))
        self.condition = nn.Linear(hidden, 64, bias=False) if conditioned else None
        self.slot_key = nn.Linear(128, 64, bias=False)
        self.slot_value = nn.Linear(128, 64, bias=False)
        self.token_query = nn.Linear(hidden, 64, bias=False)
        self.output = nn.Linear(64, hidden, bias=False)
        self.bias = nn.Parameter(torch.zeros(4))
        self.slopes = nn.Parameter(torch.zeros(4)) if conditioned else None

    def prepare(self, frames, lengths, text, query_off):
        """A short nonempty clip reuses real frames for otherwise empty quarters."""
        n = frames.shape[1]
        if n == 0:
            frames = F.pad(frames, (0, 0, 0, 1))
            n = 1
        length = lengths.to(device=frames.device, dtype=torch.long)
        packed = pack_padded_sequence(self.frame(frames.float()), length.clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        states, _ = pad_packed_sequence(encoded, batch_first=True, total_length=n)
        step = torch.arange(n, device=frames.device)[None, None, :]
        span = length[:, None, None]
        k = torch.arange(4, device=frames.device)[None, :, None]
        start = k * span // 4
        stop = torch.maximum((k + 1) * span // 4, start + 1)
        valid = (step >= start) & (step < stop) & (step < span)
        query = self.quarter_query.expand(len(length), -1, -1)
        if self.condition is not None and not query_off:
            query = query + self.condition(text)[:, None]
        scores = (query @ self.frame_key(states).transpose(-1, -2)) / 8
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1) * valid
        pooled = weights @ states
        real = (step[:, 0] < length[:, None]).unsqueeze(-1)
        mean = (states * real).sum(1) / length.clamp_min(1)[:, None]
        return self.slot_key(pooled), self.slot_value(pooled), mean

    def inject(self, hidden, kv, own, prompt, present, quality, signed, upper, override):
        key, values = kv
        token_query = self.token_query(rms(hidden))
        prompt_weights = ((token_query @ key.transpose(1, 2)) / 8).softmax(-1)
        # own[b,i,k] selects that carrier's single slot. A prompt token
        # reads a separate content-weighted mixture for each available stream.
        weights = torch.where(prompt[:, :, None], prompt_weights, own.to(prompt_weights.dtype))
        value = weights @ values
        eligible = (prompt | own.any(-1)) & present[:, None]
        if override is not None:
            gate = override
        elif self.slopes is None:
            gate = self.bias[upper].sigmoid()
        else:
            text_sign, modality_sign = signed
            cosine = F.cosine_similarity(token_query, value, dim=-1)
            other = torch.stack(((text_sign - modality_sign).abs(),
                                 (-text_sign * modality_sign).clamp_min(0),
                                 2 * quality - 1), dim=-1)
            logit = self.bias[upper] + self.slopes[0] * cosine + (other @ self.slopes[1:])[:, None]
            gate = logit.sigmoid()
        gate = gate * eligible
        return self.output(value) * gate.unsqueeze(-1), gate


def head_trunk(hidden, dropout):
    layers = [nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.GELU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class OutputHead(nn.Module):
    def __init__(self, hidden, chinese):
        super().__init__()
        self.trunk = head_trunk(hidden, 0.1)
        self.polarity = nn.Linear(128, 1)
        self.value = nn.Linear(128, 31 if chinese else 1)
        self.chinese = chinese
        self.register_buffer("anchors", torch.arange(-15, 16).float() / 15, persistent=False)

    def forward(self, hidden, private_histogram):
        features = self.trunk(hidden.float())
        value = self.value(features)
        if self.chinese:
            logits = value
            score = logits.softmax(-1) @ self.anchors
        else:
            score = value.squeeze(-1)
            logits = private_histogram(hidden.detach().float())
        return dict(score=score, polarity=self.polarity(features).squeeze(-1), logits=logits)


class Stage3Model(nn.Module):
    def __init__(self, backend, variant, dataset):
        super().__init__()
        if variant not in ("Shared", "Split", "Full"):
            raise ValueError(f"Unknown Stage 3 variant {variant!r}")
        self.variant, self.dataset = variant, dataset
        self.backend = backend
        self.checkpointing = True
        self.split_at = len(self.layers) - 4
        if self.split_at < 1:
            raise ValueError("The decoder requires a lower stack and four upper blocks")
        for i, layer in enumerate(self.layers):
            upper = i >= self.split_at
            rank = 16 if upper and variant == "Shared" else 8
            backend.add_adapter(layer, rank, upper and variant != "Shared")

        width = backend.width
        self.carriers = nn.Parameter(torch.empty(2, 4, width))
        nn.init.normal_(self.carriers, std=0.02)
        self.evidence = nn.ModuleList(Evidence(d, width, variant == "Full") for d in FRAME_WIDTHS[dataset])
        chinese = dataset in ("sims", "simsv2")
        self.outputs = nn.ModuleDict({role: OutputHead(width, chinese) for role in ("T", "G")})
        # Private auxiliary modules consume no main-stream initialization or dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.signed_heads = nn.ModuleList(nn.Linear(d, 1) for d in (width, 128, 128))
            self.private_histograms = nn.ModuleDict()
            if not chinese:
                for role in ("T", "G"):
                    self.private_histograms[role] = nn.Sequential(head_trunk(width, 0), nn.Linear(128, 31))

    @property
    def layers(self):
        return self.backend.layers

    def named_parameter_partitions(self):
        adapter_ids = {id(p) for mod in self.modules() if isinstance(mod, LowRank) for p in mod.parameters()}
        groups = {key: [] for key in ("lora", "main", "carrier", "aux")}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in adapter_ids:
                key = "lora"
            elif name == "carriers":
                key = "carrier"
            elif name.startswith(("signed_heads.", "private_histograms.")):
                key = "aux"
            else:
                key = "main"
            groups[key].append((name, p))
        return groups

    def _block(self, layer, mask, positions, x, text, multimodal):
        with projection_roles(text, multimodal):
            return self.backend.run_layer(layer, x, mask, positions)

    def _run(self, layer, context, x, text, multimodal):
        call = partial(self._block, layer, *context)
        if self.training and self.checkpointing and torch.is_grad_enabled():
            return checkpoint(call, x, text, multimodal, use_reentrant=False, preserve_rng_state=True)
        return call(x, text, multimodal)

    def forward(self, batch, *, gamma_override=None, return_gamma=False, query_off=False):
        real = batch["attention_mask"].bool()
        text, multimodal = batch["role_t_mask"].bool() & real, batch["role_m_mask"].bool() & real
        ids = batch["input_ids"]
        # All eight learned carriers replace token embeddings before block zero.
        x = self.backend.embed(ids)
        n, _, hidden = x.shape
        slots = batch["slot_indices"].long()
        slot_pos = slots.reshape(n, 8, 1).expand(-1, -1, hidden)
        x = x.scatter(1, slot_pos, self.carriers.reshape(1, 8, hidden).expand(n, -1, -1).to(x.dtype))
        context = self.backend.prepare(real, x.dtype)
        for i in range(self.split_at):
            x = self._run(self.layers[i], context, x, text, multimodal)

        row = torch.arange(n, device=x.device)
        t_idx, m_idx = batch["t_idx"].long(), batch["m_idx"].long()
        u = rms(x[row, t_idx])
        present = batch["presence"].bool()
        quality = batch["quality"].float()
        evidence, signs, avail = [], [], []
        signs.append(self.signed_heads[0](u.detach()).squeeze(-1).tanh())
        for j, (name, module) in enumerate(zip(MODALITIES, self.evidence)):
            lengths = batch[name + "_lengths"]
            ok = present[:, j] & (lengths.to(x.device) > 0)
            effective = torch.where(ok, lengths.to(x.device), 0)
            keys, values, mean = module.prepare(batch[name], effective, u, query_off)
            evidence.append((keys, values))
            signs.append(self.signed_heads[j + 1](mean.detach()).squeeze(-1).tanh() * ok)
            avail.append(ok)
        signed = torch.stack(signs, dim=1)
        detached = signed.detach()

        # The entire M suffix is fixed within a backbone/dataset, even with
        # absent streams. Relative suffix indices align cross-batch interventions.
        suffix_len = int((m_idx[0] - t_idx[0]).item())
        suffix = t_idx[:, None] + 1 + torch.arange(suffix_len, device=x.device)[None, :]
        suffix_pos = suffix.unsqueeze(-1).expand(-1, -1, hidden)
        own = suffix[:, None, :, None] == slots[:, :, None, :]
        prompt = batch["prompt_m_mask"].bool().gather(1, suffix)
        override = None
        if gamma_override is not None:
            override = torch.as_tensor(gamma_override, dtype=torch.float32, device=x.device)
            if override.ndim and override.shape != (n, 4, suffix_len, 2):
                raise ValueError("Gamma override must be scalar or [batch,4,M suffix,2]")
        gamma = []
        for upper in range(4):
            current = x.gather(1, suffix_pos)
            updates, gates = [], []
            for j, module in enumerate(self.evidence):
                forced = override[:, upper, :, j] if override is not None and override.ndim else override
                delta, gate = module.inject(current, evidence[j], own[:, j], prompt, avail[j],
                                            quality[:, j], (detached[:, 0], detached[:, j + 1]), upper, forced)
                updates.append(delta)
                if return_gamma:
                    gates.append(gate)
            residual = updates[0] + updates[1]
            x = x.scatter(1, suffix_pos, (current.float() + residual).to(x.dtype))
            if return_gamma:
                gamma.append(torch.stack(gates, dim=-1))
            x = self._run(self.layers[self.split_at + upper], context, x, text, multimodal)
        result = {"signed": signed}
        for role, pos in (("T", t_idx), ("G", m_idx)):
            state = self.backend.norm(x[row, pos])
            private = self.private_histograms[role] if role in self.private_histograms else None
            result[role] = self.outputs[role](state, private)
        if return_gamma:
            result["gamma"] = torch.stack(gamma, dim=1)
        return result


def build_model(backbone, variant, dataset, device):
    device = torch.device(device)
    backend = load_backend(backbone, device)
    return Stage3Model(backend, variant, dataset).to(device)
