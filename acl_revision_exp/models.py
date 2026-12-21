"""Small architectural changes on top of the frozen V3 and P0 constructors."""
from types import MethodType

import torch
from torch import nn

from acl_p0 import models as acl, train as at
from comor_v2.stage3_v3 import model as base
from p0v3 import controls, ensemble
from .common import RECOVERY


def direct(self, batch, ssd_actions=None):
    # B1.full reads positions 1..(n_words-n_replay), then places its pair
    # at n_words+(9,10). The MCA layout has no replay and includes the prompt.
    c = batch['clean_width']
    t = batch['t_idx']
    panel = dict(batch, input_ids=batch['input_ids'][:, :c+15],
                 n_words=t, n_replay=torch.zeros_like(t))
    return ensemble.full(self, panel, ssd_actions)


def scalar(self, x):
    features = self.trunk(x.float())
    score = self.regression(features).squeeze(-1)
    # Zero-width column keeps V3's prediction serializer without a histogram.
    return dict(score=score, logits=features[:, :0], polarity=self.polarity(features).squeeze(-1))


def configure(m, arm):
    if arm in RECOVERY:
        return controls.configure(m, arm)
    if arm == 'NoRefresh':
        m.refresh = nn.ModuleList()
    elif arm.endswith('_NoSSD'):
        controls.configure(m, 'B1')
        if arm == 'B1_Direct_NoSSD':
            m.forward = MethodType(direct, m)
        elif arm == 'B1_Large_NoSSD':
            for layer in m.layers:
                att = layer.self_attn
                for proj in (att.q_proj, att.v_proj):
                    for role in list(proj.adapters):
                        if role != 'T':
                            linear = proj.base
                            proj.adapters[role] = base.FastLowRank(
                                linear.in_features, linear.out_features, 30 if role == 'M' else 32)
        else:
            raise ValueError(arm)
    elif arm == 'Scalar_L1':
        for head in m.outputs.values():
            del head.histogram, head.anchors
            if head.regression is None:
                head.regression = nn.Linear(head.polarity.in_features, 1)
            head.forward = MethodType(scalar, head)
    elif arm not in ('NoPolarity', 'NoSoftmin'):
        raise ValueError(arm)
    m._fit_names = frozenset(k for k, p in m.named_parameters() if p.requires_grad)
    return m


def recipe(cell):
    track, arm, ds = cell
    if track == 'text_cap12':
        return arm, 'text'
    return 'qwen', 'pair' if arm == 'Train2' else 'v3'


def tokenizer(cell):
    bb, name = recipe(cell)
    return acl.tokenizer(bb) if name != 'v3' else base.load_tokenizer(base.BACKBONE)


def build(cell, tok, device):
    _, arm, ds = cell
    bb, name = recipe(cell)
    if name != 'v3':
        m = acl.build(bb, name, ds, tok, device)
        m.register_forward_pre_hook(at.recompute)
        return m
    return configure(base.build_model(ds, device), arm).to(device)
