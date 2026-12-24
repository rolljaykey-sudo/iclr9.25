"""FP32 ordinal distributions. The last CDF component is always one."""
import math

import torch
from torch.nn import functional as F

DIAG_LOSSES = ("hybrid", "ce_av")
PREFIX_ARCHES = ("v2_1", "v2_2")
ATTENTION_ARCHES = ("v2", *PREFIX_ARCHES)
ARCHES = ("tier1", "tier1_1", *ATTENTION_ARCHES)


def resolve_diag_loss(arch, diag_loss):
    if arch not in ARCHES:
        raise ValueError(f"Unknown architecture {arch}")
    if diag_loss is None:
        return "ce_av" if arch == "tier1_1" else "hybrid"
    if diag_loss not in DIAG_LOSSES:
        raise ValueError(f"Unknown diagnostic loss {diag_loss}")
    if arch in ATTENTION_ARCHES and diag_loss != "hybrid":
        raise ValueError(f"{arch} uses the unified hybrid diagnostic loss")
    return diag_loss


def hl_gauss(z, anchors, sigma=.05):
    edges = torch.cat((anchors[:1], (anchors[1:] + anchors[:-1]) / 2, anchors[-1:]))
    x = (edges - z.float().clamp(-1, 1).unsqueeze(-1)) / (sigma * math.sqrt(2))
    mass = torch.erf(x).diff(dim=-1).clamp_min(0)
    return mass / mass.sum(-1, keepdim=True)


def branch_loss(logits, z, targets, anchors):
    logits = logits.float()
    mu = logits.softmax(-1) @ anchors
    ce = -(targets * logits.log_softmax(-1)).sum(-1)
    return F.smooth_l1_loss(mu, z, beta=.1, reduction="none") + .2 * ce


def loss_terms(fused, diag, labels, presence, anchors, scale, arch="tier1", diag_loss=None):
    diag_loss = resolve_diag_loss(arch, diag_loss)
    z = labels.float() / scale
    q = hl_gauss(z, anchors)
    main = branch_loss(fused, z, q, anchors)
    if diag_loss == "ce_av":
        text = branch_loss(diag[:, 0], z, q, anchors)
        av = -.2 * (q[:, None] * diag[:, 1:].float().log_softmax(-1)).sum(-1)
        auxiliary = torch.cat((text[:, None], av), dim=1)
    else:
        auxiliary = branch_loss(diag, z[:, None].expand_as(presence), q[:, None], anchors)
    return main, auxiliary


def losses(fused, diag, labels, presence, anchors, scale, arch="tier1", diag_loss=None):
    main, auxiliary = loss_terms(fused, diag, labels, presence, anchors, scale, arch, diag_loss)
    return main.mean(), (auxiliary * presence).sum() / presence.sum().clamp_min(1)


def wasserstein(p, q):
    return (p.cumsum(-1)[..., :-1] - q.cumsum(-1)[..., :-1]).abs().mean(-1)


@torch.no_grad()
def alternative_conflicts(control, p, hidden, presence):
    """Replacement TA, TV, AV coordinates from the same clean diagnostic pass."""
    if control not in ("cosine_conflict", "js_conflict"):
        raise ValueError(f"Unsupported conflict control {control}")
    values = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if control == "cosine_conflict":
            sim = F.cosine_similarity(hidden[:, i].float(), hidden[:, j].float(), dim=-1, eps=1e-8)
            c = (1. - sim) * .5
        else:
            a, b = p[:, i].float(), p[:, j].float()
            log_mid = ((a + b) * .5).clamp_min(1e-38).log()
            kl_a = (a * (a.clamp_min(1e-38).log() - log_mid)).sum(-1)
            kl_b = (b * (b.clamp_min(1e-38).log() - log_mid)).sum(-1)
            c = (kl_a + kl_b) / (2 * math.log(2))
        values.append(c.clamp(0., 1.).masked_fill(~(presence[:, i] & presence[:, j]), 0.))
    return torch.stack(values, -1)


def diagnostics(logits, presence):
    p = logits.float().softmax(-1)
    p = torch.where(presence[..., None], p, 1 / p.shape[-1])
    pairs = ((0, 1), (0, 2), (1, 2))
    c = torch.stack([wasserstein(p[:, i], p[:, j]) * (presence[:, i] & presence[:, j])
                     for i, j in pairs], -1)
    entropy = -(p * p.clamp_min(1e-38).log()).sum(-1) / math.log(p.shape[-1])
    return p, c, entropy * presence
