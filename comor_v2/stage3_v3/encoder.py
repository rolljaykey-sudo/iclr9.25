"""Temporal features and private readout refreshes for one-pass v3."""
import torch
from torch import nn
from torch.nn import functional as F


def _interval_mean(values, starts, ends):
    """Average half-open intervals; an empty interval has mean zero."""
    prefix = F.pad(values.cumsum(dim=1), (0, 0, 1, 0))
    def gather(index):
        return prefix.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))
    return (gather(ends) - gather(starts)) / (ends - starts).clamp_min(1)[..., None]


def _quarters(length):
    quarter = torch.arange(4, device=length.device)
    starts = length[:, None] * quarter // 4
    ends = length[:, None] * (quarter + 1) // 4
    # A nonempty clip with fewer than four points reuses a point in empty quarters.
    return starts, torch.minimum(torch.maximum(ends, starts + 1), length[:, None])


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, 5, padding=2 * dilation,
                                   dilation=dilation, groups=width)
        self.mix = nn.Linear(width, width)

    def forward(self, x, valid):
        normalized = self.norm(x).masked_fill(~valid, 0)
        local = self.depthwise(normalized.transpose(1, 2)).transpose(1, 2)
        return (x + self.mix(F.gelu(local))).masked_fill(~valid, 0)


class TemporalEncoder(nn.Module):
    """Four ordered slots from all valid native frames after fit-only normalization."""
    def __init__(self, input_width, width):
        super().__init__()
        self.patch = nn.Linear(input_width * 3, width)
        self.blocks = nn.ModuleList([TemporalBlock(width, dilation) for dilation in (1, 4)])
        self.queries = nn.Parameter(torch.randn(4, width) / width ** .5)
        self.skip = nn.Linear(input_width, width, bias=False)

    def forward(self, frames, lengths):
        lengths = lengths.to(frames.device)
        size = min(96, max(1, frames.shape[1]))
        n_patch = lengths.clamp_max(size)
        edges = torch.arange(size + 1, device=frames.device)
        boundaries = ((edges * lengths[:, None]) // n_patch.clamp_min(1)[:, None])
        boundaries = torch.minimum(boundaries, lengths[:, None])
        starts, ends = boundaries[:, :-1], boundaries[:, 1:]
        # Zero padding and unavailable streams before aggregation, even for NaN sentinels.
        t = torch.arange(frames.shape[1], device=frames.device)
        frames = frames.float().masked_fill(t[None, :, None] >= lengths[:, None, None], 0)
        features = [_interval_mean(frames, starts, ends)]
        for lag in (1, 4):
            # Differences live at their later frame. Exclude the first lag frames
            # from the denominator, and preserve cross-patch temporal changes.
            delta = frames[:, lag:] - frames[:, :-lag]
            difference = _interval_mean(delta.square(), (starts - lag).clamp_min(0),
                                        (ends - lag).clamp_min(0))
            rms = difference.clamp_min(torch.finfo(difference.dtype).tiny).sqrt()
            features.append(rms.masked_fill(difference <= 0, 0))
        valid = torch.arange(size, device=frames.device)[None, :] < n_patch[:, None]
        states = self.patch(torch.cat(features, dim=-1)).masked_fill(~valid[..., None], 0)
        for block in self.blocks:
            states = block(states, valid[..., None])

        starts, ends = _quarters(n_patch)
        patch_idx = torch.arange(size, device=frames.device)
        in_quarter = (patch_idx >= starts[..., None]) & (patch_idx < ends[..., None])
        scores = (self.queries @ states.transpose(1, 2)) / states.shape[-1] ** .5
        weights = scores.masked_fill(~in_quarter, torch.finfo(scores.dtype).min).softmax(-1)
        pooled = weights.masked_fill(~in_quarter, 0) @ states
        return pooled + self.skip(_interval_mean(frames, *_quarters(lengths)))


class SiteRefresh(nn.Module):
    """Vectorized cross-attention refresh for private (TA, TV, TAV) readouts in one block."""
    def __init__(self, hidden, widths):
        super().__init__()
        w_a, w_v = widths
        scale = 1. / (hidden ** .5)
        self.queries = nn.Parameter(torch.empty(3, 64, hidden).uniform_(-scale, scale))
        self.a_key = nn.Linear(w_a, 64, bias=False)
        self.a_val = nn.Linear(w_a, w_a, bias=False)
        self.v_key = nn.Linear(w_v, 64, bias=False)
        self.v_val = nn.Linear(w_v, w_v, bias=False)
        self.ta_proj = nn.Linear(w_a, hidden, bias=False)
        self.tv_proj = nn.Linear(w_v, hidden, bias=False)
        self.tav_a_proj = nn.Linear(w_a, hidden, bias=False)
        self.tav_v_proj = nn.Linear(w_v, hidden, bias=False)
        self.gains = nn.Parameter(torch.full((3,), .5))

    def forward(self, receivers, slots, present):
        dt = receivers.dtype
        x = receivers.float()
        mag = (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        unit = (x / mag).to(dt)
        qw = self.queries if dt == torch.float32 else self.queries.to(dt)
        q = torch.bmm(unit.transpose(0, 1), qw.transpose(1, 2)).transpose(0, 1)
        a_slot, v_slot = slots[0].to(dt), slots[1].to(dt)

        def lin(layer, inp):
            w = layer.weight if dt == torch.float32 else layer.weight.to(dt)
            return F.linear(inp, w)

        qa = q[:, [0, 2]]
        pa = ((qa @ lin(self.a_key, a_slot).transpose(1, 2)).float() / 8.).softmax(-1).to(dt) @ lin(self.a_val, a_slot)
        qv = q[:, [1, 2]]
        pv = ((qv @ lin(self.v_key, v_slot).transpose(1, 2)).float() / 8.).softmax(-1).to(dt) @ lin(self.v_val, v_slot)

        u_ta = lin(self.ta_proj, pa[:, 0])
        u_tv = lin(self.tv_proj, pv[:, 0])
        u_tav = (lin(self.tav_a_proj, pa[:, 1]) + lin(self.tav_v_proj, pv[:, 1])) * (2. ** -.5)
        updates = torch.stack((u_ta, u_tv, u_tav), dim=1).float()

        a, v = present.unbind(-1)
        feasible = torch.stack((a, v, a & v), dim=1)
        delta = self.gains[None, :, None] * mag.detach() * updates
        return receivers + delta.masked_fill(~feasible[..., None], 0.).to(dt)
