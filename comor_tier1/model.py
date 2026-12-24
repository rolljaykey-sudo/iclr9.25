"""Four views through one frozen ChatGLM3. Only evidence tokens are gated."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import CheckpointBlock, RoutedCoreAttention
from .data import encode, SENSORS
from .math_utils import (ATTENTION_ARCHES, DIAG_LOSSES, PREFIX_ARCHES, alternative_conflicts, diagnostics,
                         loss_terms, resolve_diag_loss)

PROJECTORS = ("independent", "shared_basis")
GATE_MODES = ("log", "qr")
CONTROLS = ("none", "independent_heads", "cosine_conflict", "js_conflict", "feature_router")
VARIANTS = ("full", "no_conflict", "no_uncertainty", "no_cu", "uniform", "global")
PROMPTS = {
    "en": ("\nPredict the sentiment intensity:", "\nPredict the multimodal sentiment intensity:"),
    "cn": ("\n请预测情感强度：", "\n请预测多模态情感强度："),
}


def validate_control(control, arch, gate_mode, variant, projector, diag_loss, sensor_dropout,
                     av_dropout=0.):
    if control not in CONTROLS:
        raise ValueError(f"Unknown control {control!r}")
    if control != "none" and (arch, gate_mode, variant, projector, diag_loss, sensor_dropout, av_dropout) != (
            "v2_2", "log", "full", "independent", "hybrid", .2, 0.):
        raise ValueError(f"{control} requires v2_2 log full, independent projectors, hybrid loss, "
                         "sensor_dropout=0.2 and av_dropout=0")


def saved_control(config):
    """Missing controls identify pre-Stage-3C runs. New controls require the locked recipe."""
    control = config.get("control", "none")
    validate_control(control, config.get("arch"), config.get("gate_mode"), config.get("variant"),
                     config.get("projector"), config.get("diag_loss"), config.get("sensor_dropout"),
                     config.get("av_dropout"))
    return control


def range_query(lang, scale):
    if (lang, scale) not in (("en", 3.), ("cn", 1.)):
        raise ValueError(f"Unexpected language and sentiment scale {lang}, {scale}")
    s = int(scale)
    if lang == "en":
        return (f"\nPredict the sentiment intensity from -{s} (very negative) to +{s} (very positive), "
                "with 0 meaning neutral.\nSentiment score:")
    return f"\n请预测情感强度，范围为-{s}（非常消极）到+{s}（非常积极），0表示中性。\n情感分数："


def resolve_options(arch, diag_loss=None, projector="independent"):
    diag_loss = resolve_diag_loss(arch, diag_loss)
    if projector not in PROJECTORS:
        raise ValueError(f"Unknown projector {projector}")
    if arch == "tier1" and (diag_loss != "hybrid" or projector != "independent"):
        raise ValueError("Tier 1 requires hybrid diagnosis and independent projectors")
    if arch in PREFIX_ARCHES and projector != "independent":
        raise ValueError(f"{arch} requires independent projectors")
    return diag_loss, projector


def resolve_gate_mode(arch, gate_mode=None):
    if gate_mode is None:
        return "log" if arch in ATTENTION_ARCHES else None
    if (gate_mode not in GATE_MODES or arch not in ATTENTION_ARCHES
            or (gate_mode == "qr" and arch != "v2_2")):
        raise ValueError(f"Unsupported gate_mode {gate_mode!r} for {arch}")
    return gate_mode


def resolve_sensor_dropout(arch, sensor_dropout):
    if sensor_dropout is None:
        return .2 if arch in PREFIX_ARCHES else 0.
    if not 0 <= sensor_dropout < 1:
        raise ValueError("Sensor dropout must be in [0, 1)")
    if arch not in PREFIX_ARCHES and sensor_dropout:
        raise ValueError(f"{arch} does not support post-pooling sensor dropout")
    return float(sensor_dropout)


def compact_left_padding(x, mask):
    # Stable partition puts padding first, retaining the order of all real tokens.
    order = mask.long().argsort(dim=1, stable=True)
    mask = mask.gather(1, order)
    x = x.gather(1, order.unsqueeze(-1).expand_as(x))
    x = x.masked_fill(~mask[..., None], 0)
    return x, mask, (mask.long().cumsum(1) - 1).clamp_min(0)


class ExactGELU(nn.Module):
    """Avoid intermittent NaNs in the torch 2.0.1 CPU GELU backward kernel."""
    def forward(self, x):
        if x.device.type == "cpu":
            return .5 * x * (1 + torch.erf(x / math.sqrt(2)))
        return F.gelu(x)


class TemporalModalityEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, num_tokens=4, dropout=.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), ExactGELU(), nn.Dropout(dropout))
        self.conv = nn.Sequential(nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
                                  ExactGELU(), nn.Dropout(dropout))
        self.queries = nn.Parameter(torch.randn(num_tokens, hidden_dim))
        self.out = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

    def forward(self, sequence, mask):
        padding = ~mask[..., None]
        x = self.stem(sequence.float()).masked_fill(padding, 0)
        x = (x + self.conv(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()).masked_fill(padding, 0)
        scores = F.linear(x, self.queries).transpose(1, 2) / math.sqrt(x.size(-1))
        attn = scores.masked_fill(~mask[:, None], -1e30).softmax(-1)
        pooled = attn @ x
        count = mask.sum(1)[:, None].clamp_min(1)
        mean = x.sum(1) / count
        var = (x - mean[:, None]).square().masked_fill(padding, 0).sum(1) / count
        stats = torch.cat((mean, (var + 1e-8).sqrt()), dim=-1)
        return self.out(torch.cat((pooled, stats[:, None].expand(-1, pooled.size(1), -1)), -1))


def normalize_tokens(z, rho):
    rms = torch.linalg.vector_norm(z, dim=-1, keepdim=True) / math.sqrt(z.size(-1))
    return rho * z / (rms + 1e-6)


class FullRankTokenProjector(nn.Module):
    def __init__(self, in_dim=64, hidden_size=4096, num_tokens=4):
        super().__init__()
        self.slots = nn.ModuleList(nn.Linear(in_dim, hidden_size, bias=False) for _ in range(num_tokens))

    def forward(self, x, rho):
        z = torch.stack([linear(x[:, j]) for j, linear in enumerate(self.slots)], 1)
        return normalize_tokens(z, rho)


class SharedBasisTokenProjector(nn.Module):
    """Each slot mixes features independently in one modality-specific basis."""
    def __init__(self, in_dim=64, hidden_size=4096, num_tokens=4):
        super().__init__()
        self.slots = nn.ModuleList(nn.Linear(in_dim, in_dim, bias=False) for _ in range(num_tokens))
        self.basis = nn.Linear(in_dim, hidden_size, bias=False)

    def forward(self, x, rho):
        mixed = torch.stack([slot(x[:, j]) for j, slot in enumerate(self.slots)], 1)
        return normalize_tokens(self.basis(mixed), rho)


class SharedReadout(nn.Module):
    def __init__(self, hidden, bottleneck=256, input_dropout=0., hidden_dropout=.1):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3))
        self.beta = nn.Parameter(torch.zeros(3))
        self.input_dropout = input_dropout
        self.head = nn.Sequential(nn.Linear(hidden, bottleneck), ExactGELU(),
                                  nn.Dropout(hidden_dropout), nn.Linear(bottleneck, 31))

    def mix(self, states):
        return sum(w * norm(x.float()) for w, norm, x in zip(self.beta.softmax(0), self.norms, states))

    def forward(self, states, deterministic=False):
        mixed = self.mix(states)
        if deterministic:
            return self.head[3](self.head[1](self.head[0](mixed)))
        return self.head(F.dropout(mixed, self.input_dropout, self.training))


class Router(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant == "global":
            self.global_logits = nn.Parameter(torch.zeros(3))
        elif variant != "uniform":
            self.net = nn.Sequential(nn.Linear(102, 64), ExactGELU(), nn.Dropout(.1), nn.Linear(64, 3))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def features(self, p, c, u, presence):
        if self.variant in ("no_conflict", "no_cu"):
            c = torch.zeros_like(c)
        if self.variant in ("no_uncertainty", "no_cu"):
            u = torch.zeros_like(u)
        return torch.cat((p.flatten(1), c, u, presence.float()), -1).detach()

    def forward(self, p, c, u, presence, weights_override=None):
        if not presence.any(dim=1).all():
            raise ValueError("Each clip needs at least one modality")
        if weights_override is not None:
            w = weights_override.to(p).detach()
            if (w.shape != presence.shape or (w < 0).any() or (w[~presence] != 0).any()
                    or not torch.allclose(w.sum(-1), torch.ones_like(w[:, 0]), atol=1e-5)):
                raise ValueError("Override must be a presence-compatible probability vector")
            return w
        if self.variant == "uniform":
            logits = torch.zeros_like(u)
        elif self.variant == "global":
            logits = self.global_logits.expand_as(u)
        else:
            logits = self.net(self.features(p, c, u, presence))
        return logits.masked_fill(~presence, -torch.inf).softmax(-1)


class PairwiseRouter(nn.Module):
    """Two text-relative logistic gates. Only the trainer commits moment updates."""
    WIDTH = 8
    DISABLED = {"no_conflict": (5, 6, 7), "no_uncertainty": (3, 4, 7),
                "no_cu": (3, 4, 5, 6, 7)}

    def __init__(self, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        b = torch.full((2,), -math.log(2), dtype=torch.float32)
        theta = b.new_zeros(2, self.WIDTH)
        if variant == "uniform":
            self.register_buffer("b", b)
        else:
            self.b = nn.Parameter(b)
        if variant in ("uniform", "global"):
            self.register_buffer("theta", theta)
        else:
            self.theta = nn.Parameter(theta)
        self.register_buffer("ema_mean", torch.zeros_like(theta))
        self.register_buffer("ema_sq", torch.ones_like(theta))
        self.register_buffer("ema_init", torch.zeros_like(theta, dtype=torch.bool))

    @staticmethod
    @torch.no_grad()
    def features(p, c, u, presence, anchors):
        mu = p.float() @ anchors.float()
        mt = mu[:, :1].expand(-1, 2)
        ut = u[:, :1].float().expand(-1, 2)
        um, ct = u[:, 1:].float(), c[:, :2].float()
        phi = torch.stack((mt, mu[:, 1:], mt.abs(), ut, um, ct,
                           c[:, 2:].float().expand(-1, 2), ct * (ut - um)), -1)
        valid = (presence[:, :1] & presence[:, 1:]).unsqueeze(-1).expand_as(phi).clone()
        valid[:, :, 6] = presence[:, 1:].all(1, keepdim=True)
        return phi, valid

    def standardize(self, phi, valid):
        # EMA buffers are constants. Feature projections need the derivative through phi.
        mean = torch.where(self.ema_init, self.ema_mean, 0.)
        var = torch.where(self.ema_init, self.ema_sq - mean.square(), 1.)
        x = ((phi - mean) / var.clamp_min(.05**2).sqrt()).masked_fill(~valid, 0.)
        if self.variant in self.DISABLED:
            x[..., self.DISABLED[self.variant]] = 0.
        return x

    @torch.no_grad()
    def update_stats(self, sum_x, sum_x2, count):
        if not self.training:
            return
        first = ~self.ema_init & (count >= 2)
        active = self.ema_init & (count > 0)
        for buf, total in ((self.ema_mean, sum_x), (self.ema_sq, sum_x2)):
            observed = (total / count.clamp_min(1)).float()
            buf.copy_(torch.where(first, observed, torch.where(active, .95 * buf + .05 * observed, buf)))
        self.ema_init.logical_or_(first)

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, p, c, u, presence, anchors, gates_override=None):
        phi, valid = self.features(p, c, u, presence, anchors)
        return self.route(phi, valid, presence, gates_override)

    def route(self, phi, valid, presence, gates_override):
        if not presence.any(1).all():
            raise ValueError("Each clip needs at least one modality")
        x = self.standardize(phi, valid)
        masked = phi.detach().masked_fill(~valid, 0.)
        stats = (masked.sum(0), masked.square().sum(0), valid.sum(0))
        r = self.b + (self.theta * x).sum(-1)
        g = r.sigmoid() * presence[:, 1:]
        if gates_override is not None:
            g = gates_override.detach().to(r)
            if (g.shape != r.shape or not torch.isfinite(g).all() or (g < 0).any()
                    or (g > 1).any() or (g[~presence[:, 1:]] != 0).any()):
                raise ValueError("Expected two gates in [0, 1] with zero for absent sensors")
        # Logging only. The fused pass always uses g directly.
        logits = torch.cat((torch.zeros_like(r[:, :1]), r), 1)
        w = logits.masked_fill(~presence, -torch.inf).softmax(-1)
        return w, g, r, stats


class FeatureRouter(PairwiseRouter):
    """Three learned projections of detached modality summaries."""
    WIDTH = 30

    def __init__(self):
        super().__init__("full")
        with torch.random.fork_rng(devices=[]):
            self.projections = nn.ModuleList(nn.Linear(256, 10) for _ in range(3))

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, summaries, presence, gates_override=None):
        f = torch.cat([layer(summaries[:, i].detach().float())
                       for i, layer in enumerate(self.projections)], dim=-1)
        valid = presence[:, 1:, None] & presence.repeat_interleave(10, dim=1)[:, None, :]
        return self.route(f[:, None, :].expand(-1, 2, -1), valid, presence, gates_override)


class ComparativeRouter(PairwiseRouter):
    """Use only inter-modality conflicts and relative uncertainty."""
    WIDTH = 4
    DISABLED = {"no_conflict": (0, 1, 3), "no_uncertainty": (2, 3), "no_cu": (0, 1, 2, 3)}

    @staticmethod
    @torch.no_grad()
    def features(p, c, u, presence, anchors):
        ct = c[:, :2].float()
        du = u[:, :1].float() - u[:, 1:].float()
        phi = torch.stack((ct, c[:, 2:].float().expand_as(ct), du, ct * du), -1)
        valid = (presence[:, :1] & presence[:, 1:]).unsqueeze(-1).expand_as(phi).clone()
        valid[:, :, 1] = presence[:, 1:].all(1, keepdim=True)
        return phi, valid

    def forward(self, p, c, u, presence, anchors, gates_override=None):
        w, g, r, stats = super().forward(p, c, u, presence, anchors, gates_override)
        log_g = F.logsigmoid(r.float()) if gates_override is None else g.float().clamp_min(1e-7).log()
        return w, g, r, log_g, stats


def routed_mask(valid, query_length, log_g, active_av):
    """Fixed suffix [A x 4, V x 4, query]. Only query rows can read both streams."""
    length = valid.size(1)
    index = torch.arange(length, device=valid.device)[None, :]
    query = length - query_length
    audio = (index >= query - 8) & (index < query - 4)
    vision = (index >= query - 4) & (index < query)
    return _evidence_mask(valid, audio, vision, index >= query, log_g, active_av)


def routed_prefix_mask(valid, log_g, active_av):
    """Locate both evidence banks relative to each clip's first unpadded token."""
    padding = (~valid).sum(1, keepdim=True)
    local = torch.arange(valid.size(1), device=valid.device)[None, :] - padding
    audio = (local >= 2) & (local < 6)
    vision = (local >= 6) & (local < 10)
    return _evidence_mask(valid, audio, vision, local >= 10, log_g, active_av)


def _evidence_mask(valid, audio, vision, read, log_g, active_av):
    """Keep each bank causal and isolated. Bias only edges to downstream readers."""
    length = valid.size(1)
    index = torch.arange(length, device=valid.device)
    causal = index[:, None] >= index[None, :]
    allow = causal[None] & valid[:, None, :]
    allow &= ~(vision[:, :, None] & audio[:, None, :])
    allow = torch.where(valid[:, :, None], allow, torch.eye(length, device=valid.device, dtype=torch.bool))
    bias = log_g.new_zeros((), dtype=torch.float32)
    for m, keys in enumerate((audio, vision)):
        edges = read[:, :, None] & keys[:, None, :]
        allow &= ~(edges & ~active_av[:, m, None, None])
        bias = torch.where(edges, log_g[:, m, None, None].float(), bias)
    return bias.masked_fill(~allow, -torch.inf)[:, None]


def null_directions(hidden):
    generator = torch.Generator().manual_seed(20261213)
    q, _ = torch.linalg.qr(torch.randn(hidden, 8, generator=generator))
    return q.T.reshape(2, 4, hidden).contiguous()


def rotate(z, g, null_dirs, rho):
    """z is [B, 2, 4, H]. Keep an orthogonal fallback for exactly zero evidence."""
    with torch.cuda.amp.autocast(enabled=False):
        z = z.float()
        n = null_dirs.float()
        u = z - (z * n).sum(-1, keepdim=True) * n
        norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        v = torch.where(norm > 1e-6, u / (norm + 1e-6), n.roll(1, dims=1))
        if g.shape == (len(z), 3):  # legacy callers supplied the full simplex
            g = g[:, 1:]
        theta = g[:, :, None, None].float().clamp(0, 1) * (math.pi / 2)
        return rho * math.sqrt(z.size(-1)) * (theta.cos() * n + theta.sin() * v)


class CoMoR(nn.Module):
    def __init__(self, llm, tokenizer, dims, scale, lang, variant="full", rho=.0175, arch="tier1",
                 projector="independent", diag_loss=None, sensor_dropout=None, gate_mode=None,
                 control="none"):
        super().__init__()
        self.diag_loss, self.projector_type = resolve_options(arch, diag_loss, projector)
        self.sensor_dropout = resolve_sensor_dropout(arch, sensor_dropout)
        self.gate_mode = resolve_gate_mode(arch, gate_mode)
        validate_control(control, arch, self.gate_mode, variant, projector, self.diag_loss,
                         self.sensor_dropout)
        self.control = control
        self.arch = arch
        self.llm = llm.requires_grad_(False).eval()
        self.scale = scale
        hidden = llm.config.hidden_size
        enc = llm.transformer.encoder
        for i, block in enumerate(enc.layers):
            if not isinstance(block, CheckpointBlock):
                enc.layers[i] = CheckpointBlock(block)
            if arch in ATTENTION_ARCHES:
                attention = enc.layers[i].block.self_attention
                if not isinstance(attention.core_attention, RoutedCoreAttention):
                    attention.core_attention = RoutedCoreAttention(attention.core_attention)
        self.encoders = nn.ModuleList(TemporalModalityEncoder(d) for d in dims)
        project = SharedBasisTokenProjector if projector == "shared_basis" else FullRankTokenProjector
        self.projectors = nn.ModuleList(project(hidden_size=hidden) for _ in dims)
        if projector == "shared_basis":
            # Match the independent projectors' CPU initialization draws so the
            # readout and subsequent training order stay paired at the same seed.
            draws = len(dims) * 4 * 64 * hidden - sum(p.numel() for p in self.projectors.parameters())
            if draws > 0:
                torch.empty(draws).uniform_()
        if arch == "v2_2":
            self.readout = SharedReadout(hidden)
            self.router = FeatureRouter() if control == "feature_router" else PairwiseRouter(variant)
            if control == "independent_heads":
                self.diag_heads = nn.ModuleList(copy.deepcopy(self.readout.head) for _ in range(3))
            if self.gate_mode == "qr":
                self.register_buffer("null_dirs", null_directions(hidden))
        elif arch in ATTENTION_ARCHES:
            self.readout = SharedReadout(hidden, bottleneck=128, input_dropout=.2, hidden_dropout=0.)
            self.router = ComparativeRouter(variant)
        else:
            self.readout = SharedReadout(hidden)
            self.router = PairwiseRouter(variant) if arch == "tier1_1" else Router(variant)
            self.register_buffer("null_dirs", null_directions(hidden))
        self.register_buffer("anchors", torch.linspace(-1., 1., 31))
        self.register_buffer("rho", torch.tensor(rho, dtype=torch.float32))
        prefix = [tokenizer.get_command("[gMASK]"), tokenizer.get_command("sop")]
        if prefix != [64790, 64792]:
            raise ValueError(f"Unexpected native special tokens {prefix}")
        self.register_buffer("prefix", torch.tensor(prefix))
        if arch in ATTENTION_ARCHES:
            query = PROMPTS[lang][0] if arch == "v2_2" else range_query(lang, scale)
            prompts = (("diag_prompt", query),)
        else:
            diag, fused = PROMPTS[lang]
            prompts = (("start", "<Multimodal>"), ("end", "</Multimodal>"),
                       ("newline", "\n"), ("diag_prompt", diag), ("fused_prompt", fused))
        for key, text in prompts:
            self.register_buffer(key, torch.tensor(encode(tokenizer, text), dtype=torch.long))
        self.train()

    def train(self, mode=True):
        # Avoid even a transient recursive llm.train(True).
        self.training = mode
        for name, module in self.named_children():
            module.train(mode if name != "llm" else False)
        encoder = self.llm.transformer.encoder
        encoder.gradient_checkpointing = mode
        for layer in encoder.layers:
            layer.enabled = mode
        return self

    def _pack(self, b, *parts):
        embed = self.llm.transformer.get_input_embeddings()
        vectors, masks = [], []
        for part in parts:
            if isinstance(part, tuple):
                x, valid = part
            else:
                x = part[None].expand(b, -1)
                valid = torch.ones_like(x, dtype=torch.bool)
            vectors.append(embed(x) if x.ndim == 2 else x.to(embed.weight.dtype))
            masks.append(valid)
        return compact_left_padding(torch.cat(vectors, 1), torch.cat(masks, 1))

    def _last(self, out):
        i, j = (19, 26) if self.arch in PREFIX_ARCHES else (14, 21)
        return tuple(t[-1].float() for t in (out.hidden_states[i], out.hidden_states[j],
                                             out.last_hidden_state))

    def _states(self, b, *parts, reserve=0):
        x, valid, pos = self._pack(b, *parts)
        if reserve:
            pos[:, -len(self.diag_prompt):] += reserve
        out = self.llm.transformer(
            input_ids=torch.zeros_like(pos), position_ids=pos, attention_mask=valid.long(),
            inputs_embeds=x.transpose(0, 1).contiguous(), use_cache=False,
            output_hidden_states=True, return_dict=True)
        return self._last(out)

    @torch.no_grad()
    def text_states(self, batch, presence):
        text = (batch["text_ids"], batch["text_mask"] & presence[:, :1])
        return self._states(len(presence), self.prefix, text, self.diag_prompt,
                            reserve=8 if self.arch == "v2" else 0)

    def _independent_logits(self, states, heads, clean):
        # Flatten in clip-major order so A0,V0,A1,V1 share one dropout draw as before.
        mixed = self.readout.mix(states).view(-1, len(heads), self.llm.config.hidden_size)
        hidden = torch.stack([head[1](head[0](mixed[:, i])) for i, head in enumerate(heads)], 1)

        def classify(x):
            return torch.stack([head[3](x[:, i]) for i, head in enumerate(heads)], 1)

        dropped = heads[0][2](hidden.flatten(0, 1)).view_as(hidden)
        logits = classify(dropped)
        with torch.no_grad():
            return logits, classify(hidden) if clean else logits

    def diagnose(self, batch, presence, *, clean=False):
        diag, z, routing_logits, _ = self._diagnose(batch, presence, clean)
        return (diag, z, routing_logits) if clean else (diag, z)

    def _diagnose(self, batch, presence, clean):
        b = len(presence)
        states = self.text_states(batch, presence)
        independent = self.control == "independent_heads"
        if independent:
            t, clean_t = self._independent_logits(states, self.diag_heads[:1], clean)
        else:
            t = self.readout(states)
        tokens = []
        summaries = []
        for name, encoder, proj in zip(SENSORS, self.encoders, self.projectors):
            e = encoder(batch[name], batch[name + "_mask"])
            if self.sensor_dropout:
                # One channel mask per clip and sensor, shared across all four slots.
                e = F.dropout1d(e.transpose(1, 2), p=self.sensor_dropout, training=self.training).transpose(1, 2)
            if self.control == "feature_router":
                summaries.append(e.detach().flatten(1))
            tokens.append(proj(e, self.rho))
        z = torch.stack(tokens, 1)
        av_mask = presence[:, 1:].reshape(2 * b, 1).expand(-1, 4)
        av_tokens = (z.flatten(0, 1), av_mask)
        parts = (av_tokens,) if self.arch in ATTENTION_ARCHES else (self.start, av_tokens, self.end)
        av_states = self._states(2 * b, self.prefix, *parts, self.diag_prompt)
        if independent:
            av, clean_av = self._independent_logits(av_states, self.diag_heads[1:], clean)
            diag = torch.cat((t, av), 1)
            routing = torch.cat((clean_t, clean_av), 1) if clean else diag
            return diag, z, routing, None

        av = self.readout(av_states)
        diag = torch.cat((t[:, None], av.view(b, 2, -1)), dim=1)
        routing, features = diag, None
        # Reuse the same GLM states. Head dropout belongs only to the supervised loss.
        with torch.no_grad():
            if clean:
                t = self.readout(states, deterministic=True)
                av = self.readout(av_states, deterministic=True)
                routing = torch.cat((t[:, None], av.view(b, 2, -1)), dim=1)
            if self.control == "cosine_conflict":
                features = torch.cat((self.readout.mix(states)[:, None],
                                      self.readout.mix(av_states).view(b, 2, -1)), 1)
            elif self.control == "feature_router":
                head = self.readout.head
                text = head[1](head[0](self.readout.mix(states)))
                features = torch.stack((text, *summaries), 1)
        return diag, z, routing, features

    def fuse_v2(self, batch, z, presence, log_g, active_av, *, return_states=False):
        text = (batch["text_ids"], batch["text_mask"] & presence[:, :1])
        # Even absent sensors reserve their four positions. Their keys cannot
        # reach the query directly or via the other stream.
        slots = torch.ones(len(z), 8, dtype=torch.bool, device=z.device)
        x, valid, pos = self._pack(len(z), self.prefix, text, (z.flatten(1, 2), slots), self.diag_prompt)
        mask = routed_mask(valid, len(self.diag_prompt), log_g, active_av & presence[:, 1:])
        return self._routed_readout(x, valid, pos, mask, return_states)

    def fuse_v2_1(self, batch, z, presence, log_g, active_av, *, return_states=False):
        text = (batch["text_ids"], batch["text_mask"] & presence[:, :1])
        slots = torch.ones(len(z), 8, dtype=torch.bool, device=z.device)
        x, valid, local = self._pack(len(z), self.prefix, (z.flatten(1, 2), slots), text, self.diag_prompt)
        # local is the physical offset after left padding. Both banks and the
        # transcript start at logical position 2, just as in their diagnoses.
        pos = local - 4 * (local >= 6).long() - 4 * (local >= 10).long()
        mask = routed_prefix_mask(valid, log_g, active_av & presence[:, 1:])
        return self._routed_readout(x, valid, pos, mask, return_states)

    def fuse_v2_2(self, batch, z, presence, gates, *, log_odds=None, return_states=False):
        """Both arms use the same prefix layout, positions and attention backend."""
        if self.gate_mode == "qr":
            z = rotate(z, gates, self.null_dirs, self.rho)
            # A muted but present sensor contributes fixed null directions.
            log_g, active = torch.zeros_like(gates), presence[:, 1:]
        elif log_odds is None:
            # Overrides can request a hard zero, unlike learned sigmoid gates.
            log_g, active = gates.float().clamp_min(1e-7).log(), gates > 0
        else:
            log_g, active = F.logsigmoid(log_odds.float()), presence[:, 1:]
        return self.fuse_v2_1(batch, z, presence, log_g, active, return_states=return_states)

    def _routed_readout(self, x, valid, pos, mask, return_states):
        out = self.llm.transformer(
            input_ids=torch.zeros_like(pos), position_ids=pos, full_attention_mask=mask,
            inputs_embeds=x.transpose(0, 1).contiguous(), use_cache=False,
            output_hidden_states=True, return_dict=True)
        logits = self.readout(self._last(out))
        if return_states:
            return logits, out.hidden_states, valid
        return logits

    def _fuse_attention(self, batch, z, presence, log_g, active):
        fuse = self.fuse_v2_1 if self.arch in PREFIX_ARCHES else self.fuse_v2
        return fuse(batch, z, presence, log_g, active)

    def fuse(self, batch, z, presence, gates):
        if self.arch == "v2_2":
            return self.fuse_v2_2(batch, z, presence, gates)
        if self.arch in ATTENTION_ARCHES:
            return self._fuse_attention(batch, z, presence, gates.float().clamp_min(1e-7).log(), gates > 0)
        routed = rotate(z, gates, self.null_dirs, self.rho).flatten(1, 2)
        av_mask = presence[:, 1:].repeat_interleave(4, dim=1)
        text = (batch["text_ids"], batch["text_mask"] & presence[:, :1])
        return self.readout(self._states(len(z), self.prefix, self.start, (routed, av_mask),
                                         self.end, self.newline, text, self.fused_prompt))

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, batch, weights_override=None, presence=None, gates_override=None):
        if presence is None:
            presence = batch.get("presence")
        if presence is None:
            presence = torch.ones((len(batch["text_ids"]), 3), device=self.rho.device, dtype=torch.bool)
        presence = presence.bool()
        diag, z, clean, features = self._diagnose(
            batch, presence, self.arch in ATTENTION_ARCHES and self.training)
        p, c, u = diagnostics(clean, presence)
        if self.control in ("cosine_conflict", "js_conflict"):
            c = alternative_conflicts(self.control, p, features, presence)
        if self.arch == "tier1":
            if gates_override is not None:
                raise ValueError("Tier 1 interventions require weights_override")
            w = self.router(p, c, u, presence, weights_override)
            g, stats = w[:, 1:], None
            log_w = w.clamp_min(1e-38).log()
            r = log_w[:, 1:] - log_w[:, :1]
            fused = self.fuse(batch, z, presence, g)
        else:
            if weights_override is not None:
                raise ValueError("Pairwise interventions require gates_override")
            if self.control == "feature_router":
                routed = self.router(features, presence, gates_override)
            else:
                routed = self.router(p, c, u, presence, self.anchors, gates_override)
            if self.arch == "v2_2":
                w, g, r, stats = routed
                fused = self.fuse_v2_2(batch, z, presence, g,
                                       log_odds=r if gates_override is None else None)
            elif self.arch in ATTENTION_ARCHES:
                w, g, r, log_g, stats = routed
                active = presence[:, 1:] if gates_override is None else g > 0
                fused = self._fuse_attention(batch, z, presence, log_g, active)
            else:
                w, g, r, stats = routed
                fused = self.fuse(batch, z, presence, g)
        pf = fused.softmax(-1)
        z_hat = pf @ self.anchors
        result = dict(logits=fused, logits_diag=diag, p=p, p_fused=pf, conflicts=c,
                      entropy=u, weights=w, gates=g, log_odds=r, phi_stats=stats, tokens=z, presence=presence,
                      z_hat=z_hat, y_hat=self.scale * z_hat)
        if "labels" in batch:
            vec, mat = loss_terms(fused, diag, batch["labels"], presence, self.anchors, self.scale,
                                  self.arch, diag_loss=self.diag_loss)
            main = vec.mean()
            aux = (mat * presence).sum() / presence.sum().clamp_min(1)
            result.update(loss=main + .3 * aux, fused_loss=main, diagnostic_loss=aux,
                          fused_loss_vec=vec, diag_loss_mat=mat)
        return result
