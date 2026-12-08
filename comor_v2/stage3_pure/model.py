"""One causal Qwen2.5 pass with conditioned evidence at blocks 14 through 17."""
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..stage3.backends import load_backend
from ..stage3.lora import QVProjection, RoleUpdate, _roles
from ..stage3.model import Evidence, FRAME_WIDTHS, MODALITIES, Stage3Model, head_trunk, rms


_BACKBONE = "qwen25_7b"
_ROLE_BOUNDS = ContextVar("pure_contiguous_role_bounds", default=None)


def scalar_rms(value):
    """FP32 magnitude per token, retaining a singleton hidden dimension."""
    return (value.float().square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()


class PureRoleUpdate(RoleUpdate):
    """Keep dense training dropout; evaluate each split adapter only on its own tokens."""
    def __init__(self, inputs, outputs, rank=8, split=True):
        super().__init__(inputs, outputs, rank, split)
        self.sliced_eval = True

    def forward(self, x):
        if self.training or self.shared is not None or not self.sliced_eval:
            return super().forward(x)
        bounds = _ROLE_BOUNDS.get()
        if bounds is not None:
            prefix, end = bounds
            text = self.text(x[:, :prefix])
            multimodal = self.multimodal(x[:, prefix:end])
            delta = torch.cat((text, multimodal), dim=1)
            return delta if end == x.shape[1] else F.pad(delta, (0, 0, 0, x.shape[1] - end))
        text_mask, multimodal_mask = _roles.get()
        # A mixed-length batch can have different prefix ends in every row.
        text = self.text(x[text_mask])
        delta = text.new_zeros((*x.shape[:2], text.shape[-1]))
        delta[text_mask] = text
        delta[multimodal_mask] = self.multimodal(x[multimodal_mask])
        return delta


class _PureProjection(QVProjection):
    def __init__(self, base, split):
        nn.Module.__init__(self)
        self.base = base.requires_grad_(False)
        self.adapter = PureRoleUpdate(base.in_features, base.out_features, 8, split).to(base.weight.device)
        self.fused = False


class PureEvidence(Evidence):
    """Four text-conditioned temporal quarters per stream and four injection strengths."""
    def __init__(self, inputs, hidden):
        super().__init__(inputs, hidden, conditioned=True)
        self.slopes = nn.Parameter(torch.zeros(2))
        # Natural gate starts at sigmoid(0) = 0.5, hence 0.05 after gating.
        self.log_scale = nn.Parameter(torch.full((4,), math.log(math.expm1(.1))))

    def inject(self, current_unit, current_rms, kv, own, prompt, enabled, quality, site, forced):
        keys, values = kv
        query = self.token_query(current_unit)
        mixture = ((query @ keys.transpose(-1, -2)) / 8).softmax(-1)
        weights = torch.where(prompt.unsqueeze(-1), mixture, own.to(mixture.dtype))
        value = weights @ values
        eligible = (own.any(-1) | prompt) & enabled[:, None]
        cosine = F.cosine_similarity(query, value, dim=-1)
        logits = self.bias[site] + self.slopes[0] * cosine + self.slopes[1] * (2 * quality[:, None] - 1)
        natural = logits.sigmoid()
        gate = natural if forced is None else torch.where(forced[:, None], 1., natural)
        gate = gate * eligible
        projected = self.output(value).float()
        unit_delta = projected / scalar_rms(projected)
        return unit_delta * (current_rms * F.softplus(self.log_scale[site]) * gate.unsqueeze(-1)), gate, eligible


class PureOutputHead(nn.Module):
    def __init__(self, hidden, chinese):
        super().__init__()
        self.trunk = head_trunk(hidden, .1)
        self.polarity = nn.Linear(128, 1)
        self.histogram = nn.Linear(128, 31)
        self.regression = None if chinese else nn.Linear(128, 1)
        self.register_buffer("anchors", torch.arange(-15, 16).float() / 15, persistent=False)

    def forward(self, x):
        features = self.trunk(x.float())
        logits = self.histogram(features)
        score = (logits.softmax(-1) @ self.anchors if self.regression is None
                 else self.regression(features).squeeze(-1))
        return dict(score=score, logits=logits, polarity=self.polarity(features).squeeze(-1))


def effective_presence(batch, actions):
    present = batch["presence"].bool()
    lengths = torch.stack([batch[m + "_lengths"] for m in MODALITIES], dim=-1).to(present.device)
    available = present & (lengths > 0)
    if actions is None:
        return available
    # Row order is natural, 11, 10, 01, 00. Index selection rejects invalid codes.
    table = torch.tensor([[1, 1], [1, 1], [1, 0], [0, 1], [0, 0]],
                         dtype=torch.bool, device=present.device)
    if actions.shape != (len(present),) or actions.dtype != torch.long:
        raise ValueError("Expected one integer SSD action per sample")
    return available & table.index_select(0, actions.to(present.device))


class PureOnePassModel(Stage3Model):
    inject_at = 14
    split_at = 24

    def __init__(self, backend, dataset):
        nn.Module.__init__(self)
        if dataset not in FRAME_WIDTHS or len(backend.layers) != 28:
            raise ValueError("Expected a registered dataset and 28 Qwen2.5 blocks")
        self.dataset = dataset
        self.backend = backend.requires_grad_(False)
        self.checkpointing = True
        for i, layer in enumerate(self.layers):
            for name in ("q_proj", "v_proj"):
                base = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, _PureProjection(base, i >= self.split_at))
        hidden = backend.width
        self.carriers = nn.Parameter(torch.empty(2, 4, hidden))
        nn.init.normal_(self.carriers, std=.02)
        self.evidence = nn.ModuleList(PureEvidence(d, hidden) for d in FRAME_WIDTHS[dataset])
        self.outputs = nn.ModuleDict({role: PureOutputHead(hidden, dataset in ("sims", "simsv2"))
                                      for role in ("T", "G")})

    def _block(self, layer, mask, positions, bounds, x, text, multimodal):
        token = _ROLE_BOUNDS.set(bounds)
        try:
            return super()._block(layer, mask, positions, x, text, multimodal)
        finally:
            _ROLE_BOUNDS.reset(token)

    def forward(self, batch, *, ssd_actions=None, query_off=False, return_diagnostics=False):
        real = batch["attention_mask"].bool()
        text = batch["role_t_mask"].bool() & real
        multimodal = batch["role_m_mask"].bool() & real
        x = self.backend.embed(batch["input_ids"])
        n, _, width = x.shape
        slots = batch["slot_indices"].long()
        carrier_pos = slots.reshape(n, 8, 1).expand(-1, -1, width)
        x = x.scatter(1, carrier_pos, self.carriers.reshape(1, 8, width).expand(n, -1, -1).to(x.dtype))
        t_idx, m_idx = batch["t_idx"].long(), batch["m_idx"].long()
        # Share these two host indices across all four upper blocks. The collator
        # guarantees compact T then M spans, with a fixed M suffix length.
        t0, m0 = torch.stack((t_idx[0], m_idx[0])).tolist()
        bounds = (t0 + 1, m0 + 1) if n == 1 and not self.training else None
        context = (*self.backend.prepare(real, x.dtype), bounds)
        for layer in self.layers[:self.inject_at]:
            x = self._run(layer, context, x, text, multimodal)

        row = torch.arange(n, device=x.device)
        u = rms(x[row, t_idx])
        if ssd_actions is not None:
            ssd_actions = torch.as_tensor(ssd_actions, device=x.device)
            if ssd_actions.ndim == 0:
                ssd_actions = ssd_actions.expand(n)
        enabled = effective_presence(batch, ssd_actions)
        forced = ssd_actions != 0 if ssd_actions is not None else None
        kv = []
        for j, (name, stream) in enumerate(zip(MODALITIES, self.evidence)):
            lengths = torch.where(enabled[:, j], batch[name + "_lengths"].to(x.device), 0)
            keys, values, _ = stream.prepare(batch[name], lengths, u, query_off)
            kv.append((keys, values))

        suffix = t_idx[:, None] + 1 + torch.arange(m0 - t0, device=x.device)
        suffix_pos = suffix.unsqueeze(-1).expand(-1, -1, width)
        own = suffix[:, None, :, None] == slots[:, :, None, :]
        prompt = batch["prompt_m_mask"].gather(1, suffix).bool()
        gates, ratios = [], []
        for site, layer in enumerate(self.layers[self.inject_at:self.inject_at + 4]):
            current = x.gather(1, suffix_pos).float()
            magnitude = scalar_rms(current)
            current_rms = magnitude.detach()
            current_unit = current / magnitude
            streams = [module.inject(current_unit, current_rms, kv[j], own[:, j], prompt, enabled[:, j],
                                     batch["quality"][:, j].float(), site, forced)
                       for j, module in enumerate(self.evidence)]
            # Scale the sum for the number of available contributions to this token.
            # Both independent streams then have the same joint initial RMS in expectation.
            count = (streams[0][2].float() + streams[1][2].float()).clamp_min(1)
            delta = (streams[0][0] + streams[1][0]) * count.rsqrt().unsqueeze(-1)
            x = x.scatter(1, suffix_pos, (current + delta).to(x.dtype))
            if return_diagnostics:
                gates.append(torch.stack([s[1] for s in streams], dim=-1))
                ratios.append(delta.square().mean(dim=-1).sqrt() / current_rms.squeeze(-1))
            x = self._run(layer, context, x, text, multimodal)
        for layer in self.layers[self.inject_at + 4:]:
            x = self._run(layer, context, x, text, multimodal)
        result = {role: self.outputs[role](self.backend.norm(x[row, pos]))
                  for role, pos in (("T", t_idx), ("G", m_idx))}
        result["effective_is_00"] = ~enabled.any(-1)
        if return_diagnostics:
            result.update(gamma=torch.stack(gates, dim=1), residual_ratio=torch.stack(ratios, dim=1),
                          effective_presence=enabled)
        return result


def build_model(dataset, device):
    device = torch.device(device)
    return PureOnePassModel(load_backend(_BACKBONE, device), dataset).to(device)
