"""Matched V3 attention and training controls. Only alter the named edges or gradient paths."""
from types import MethodType
from contextlib import contextmanager
from unittest.mock import patch
import torch
from torch.nn import functional as F
from comor_v2.stage3_v3 import model as base
from comor_v2.stage3_v3 import training as train
from comor_v2.stage3_v3 import ROLES

ARCH = ('D3','C3','B3','D1','D2','C1','C2','B4','B1','B2')
GEOMETRY = base.build_geometry


def geometry(arm, batch, present):
    allowed, pos = GEOMETRY(batch, present)
    if arm not in ('C1', 'C2', 'C3'):
        return allowed, pos
    mask = allowed[:, 0]
    c, n = batch['clean_width'], pos.shape[1]
    active = pos.ne(0)
    active[:, c] = True  # BOS of the multimodal block
    if arm == 'C1':
        # Plain causal order over nonpadding positions. Clean text comes first.
        mask |= torch.ones(n, n, dtype=torch.bool, device=pos.device).tril()[None] & active[:, None, :] & active[:, :, None]
        pos = (active.long().cumsum(-1) - 1).clamp_min(0) * active
    elif arm == 'C2':
        # Retain V3 text edges, native rotary IDs and open the causal lower triangle in M.
        live = active[:, c:]
        mask[:, c:, c:] |= (live[:, :, None] & live[:, None, :]).tril()
    else:
        # Allow both pairs of cue tokens to read BOTH input banks. Change nothing else.
        mask[:, c+9:c+13, c+1:c+9] |= active[:, c+9:c+13, None] & active[:, None, c+1:c+9]
    return allowed, pos


def connected(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
              output_attentions=False, use_cache=False, **kwargs):
    # This is V3 attention with the same two numerical paths and no K/V detach in phase I.
    if not self.training or base._block_context.get()[1]:
        return base._attention(self, hidden_states, attention_mask, position_ids,
                               past_key_value, output_attentions, use_cache, **kwargs)
    assert past_key_value is None and not (use_cache or output_attentions)
    b, length, _ = hidden_states.shape
    def project(linear, heads):
        return linear(hidden_states).view(b, length, heads, self.head_dim).transpose(1, 2)
    q = project(self.q_proj, self.num_heads)
    k = project(self.k_proj, self.num_key_value_heads)
    v = project(self.v_proj, self.num_key_value_heads)
    cos, sin = self.rotary_emb(v, seq_len=length)
    q, k = base.apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    k, v = [base.repeat_kv(t, self.num_key_value_groups) for t in (k, v)]
    c, _ = base._block_context.get()
    clean = base._attend(q[:, :, :c], k[:, :, :c], v[:, :, :c],
                         attention_mask[:, :, :c, :c], self.attention_dropout, True)
    multi = base._attend(q[:, :, c:], k, v, attention_mask[:, :, c:], self.attention_dropout, True)
    return self.o_proj(torch.cat((clean, multi), 2).transpose(1, 2).reshape(b, length, self.hidden_size)), None, None


def configure(m, arm):
    assert arm in ARCH or arm == 'V3'
    m.arm = arm
    if arm.startswith('B'):
        from .ensemble import setup
        setup(m)
    if arm in ('D1', 'D3'):
        for layer in m.layers:
            layer.self_attn.forward = MethodType(connected, layer.self_attn)
    if arm.startswith('C'):
        def forward(self, batch, ssd_actions=None):
            with patch.object(base, 'build_geometry', lambda b, p: geometry(arm, b, p)):
                return base.OnePassModelV3.forward(self, batch, ssd_actions)
        m.forward = MethodType(forward, m)
    return m


def model(ds, device, arm):
    return configure(base.build_model(ds, device), arm)


def eligible_freeze(arm):
    return arm not in ('D1', 'D2', 'B1', 'B2', 'B3')


def step(m, window, ds, clocks, ssd, joint):
    # Disabling recomputation on short sequences preserves microbatch size, RNG and weights.
    m.checkpointing = max(x['input_ids'].shape[1] for x in window) > 136
    if m.arm.startswith('B'):
        from .ensemble import ensemble_step
        return ensemble_step(m, window, ds, clocks, ssd, joint)
    return train._window(m, window, ds, clocks, ssd, joint)
