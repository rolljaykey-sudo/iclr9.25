"""Role-indexed Q/V updates for the two native decoder layouts."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn


# Native decoder linears do not accept role arguments. Each native block call
# (including every checkpoint replay) gets a fresh, exception-safe scope.
_roles = ContextVar("stage3_block_roles")


@contextmanager
def projection_roles(text, multimodal):
    token = _roles.set((text, multimodal))
    try:
        yield
    finally:
        _roles.reset(token)


class LowRank(nn.Module):
    def __init__(self, inputs, outputs, rank):
        super().__init__()
        self.down = nn.Linear(inputs, rank, bias=False)
        self.up = nn.Linear(rank, outputs, bias=False)
        self.dropout = nn.Dropout(0.05)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(self.dropout(x.float()))) * 2.0


class RoleUpdate(nn.Module):
    def __init__(self, inputs, outputs, rank, split):
        super().__init__()
        self.shared = None if split else LowRank(inputs, outputs, rank)
        self.text = LowRank(inputs, outputs, rank) if split else None
        self.multimodal = LowRank(inputs, outputs, rank) if split else None

    def forward(self, x):
        text, multimodal = _roles.get()
        if self.shared is not None:
            return self.shared(x) * (text | multimodal).unsqueeze(-1)
        return (self.text(x) * text.unsqueeze(-1)
                + self.multimodal(x) * multimodal.unsqueeze(-1))


class QVProjection(nn.Module):
    """Independent Q and V low-rank matrices, including for the fused layout."""
    def __init__(self, base, rank, split, *, fused=False):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.fused = fused
        width = base.out_features // 3 if fused else base.out_features
        if fused and width * 3 != base.out_features:
            raise ValueError("Fused QKV must contain three equal contiguous slices")
        self.adapter = RoleUpdate(base.in_features, width, rank, split)
        self.value_adapter = RoleUpdate(base.in_features, width, rank, split) if fused else None
        self.adapter.to(base.weight.device)
        if fused:
            self.value_adapter.to(base.weight.device)

    def forward(self, x):
        base = self.base(x)
        delta = self.adapter(x).to(base.dtype)
        if self.fused:
            q, k, v = base.chunk(3, dim=-1)
            return torch.cat((q + delta, k, v + self.value_adapter(x).to(base.dtype)), dim=-1)
        return base + delta
