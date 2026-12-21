"""V3 window normalization with isolated objective switches."""
import torch
from torch.nn import functional as F

from acl_p0 import loss
from comor_v2.stage3_v3 import training as vt
from comor_v2.stage3_v3.training import (DATASETS, M_ROLES, _feasible, effective_presence,
                                        _on_device, sample_ssd, histogram_targets)
from no_ssd_ablation.train_step import window_b1_nossd
from p0v3 import controls
from .common import RECOVERY


def step(cell, m, window, clocks, ssd, joint):
    track, arm, ds = cell
    if track == 'text_cap12' or arm == 'Train2':
        name = 'pair' if arm == 'Train2' else 'text'
        return loss.step(m, window, ds, clocks, ssd, joint, name)
    if arm in RECOVERY:
        return controls.step(m, window, ds, clocks, ssd, joint)
    if arm.endswith('_NoSSD'):
        m.checkpointing = max(b['input_ids'].shape[1] for b in window) > 136
        return window_b1_nossd(m, window, ds, clocks)
    if arm == 'NoRefresh':
        return vt._window(m, window, ds, clocks, ssd, joint)
    return ablated_window(m, window, ds, clocks, ssd, joint, arm)


def terms(head, z, target, english, arm):
    if arm == 'NoSoftmin':
        return vt._endpoint_terms(head, z, target, english)
    score = head['score'].float()
    error = F.smooth_l1_loss(score, z, beta=.1, reduction='none')
    if arm == 'NoPolarity':
        ce = -(target * head['logits'].float().log_softmax(-1)).sum(-1)
        return error + (.10 if english else .20) * ce, torch.zeros_like(error)
    if arm != 'Scalar_L1':
        raise ValueError(arm)
    positive = (z > 0).float()
    pol = .05 * F.binary_cross_entropy_with_logits(head['polarity'].float(), positive, reduction='none')
    pol += .02 * F.binary_cross_entropy_with_logits(score / .1, positive, reduction='none')
    return error, pol


def ablated_window(model, window, ds, roles, ssd, joint, arm):
    """Use whole-window recipient counts, even for partial accumulation windows."""
    english = DATASETS[ds]["profile"] == "mosi"
    actions = [sample_ssd(batch["labels"].numel(), ssd) for batch in window]
    masks = [effective_presence(batch, act).any(-1) for batch, act in zip(window, actions)]
    n = sum(mask.numel() for mask in masks)
    nm = sum(int(mask.sum()) for mask in masks)
    signs = [(b["labels"].reshape(-1) != 0) if english else torch.ones_like(mask)
             for b, mask in zip(window, masks)]
    nt_sign = sum(int(sign.sum()) for sign in signs)
    nm_sign = sum(int((mask & sign).sum()) for mask, sign in zip(masks, signs))
    device = next(model.parameters()).device
    active = ("T", "M") if joint else ("M",)
    for role in active:
        roles[role].optimizer.zero_grad(set_to_none=True)
    total = 0.
    for raw, act, has_m in zip(window, actions, masks):
        if not joint and not has_m.any():
            continue
        batch = _on_device(raw, device)
        out = model(batch, ssd_actions=act.to(device))
        z = batch["labels"].reshape(-1).float() / DATASETS[ds]["scale"]
        target = None if arm == 'Scalar_L1' else histogram_targets(z)
        valid = (z != 0) if english else torch.ones_like(z, dtype=torch.bool)
        loss = z.new_zeros(())
        if joint:
            endpoint, polarity = terms(out["T"], z, target, english, arm)
            loss = .35 * (endpoint.sum() / n + polarity[valid].sum() / max(1, nt_sign))
        if has_m.any():
            feasible = _feasible(out["presence"])
            enabled = feasible.any(-1)
            # Select eligible clips before logsumexp to keep empty-set rows
            # out of both its forward and backward passes.
            mask = feasible[enabled]
            count = mask.sum(-1).float()
            pairs = [terms(out[r], z, target, english, arm) for r in M_ROLES]
            def clip_mean(vectors):
                values = torch.stack(vectors, dim=-1)[enabled]
                return values.masked_fill(~mask, 0.).sum(-1) / count
            mean_endpoint = clip_mean([pair[0] for pair in pairs])
            mean_polarity = clip_mean([pair[1] for pair in pairs])
            if arm == 'NoSoftmin':
                lm = mean_endpoint.sum() / nm
            else:
                errors = torch.stack([(out[r]["score"].float() - z).abs() for r in M_ROLES], dim=-1)[enabled]
                log_weights = (-errors / .05).masked_fill(~mask, -torch.inf)
                softmin = -.05 * (torch.logsumexp(log_weights, dim=-1) - count.log())
                lm = (mean_endpoint + .1 * softmin).sum() / nm
            lm = lm + mean_polarity[valid[enabled]].sum() / max(1, nm_sign)
            loss = loss + .65 * lm
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite V3 training loss")
        loss.backward()
        total += float(loss.detach())

    for role in active:
        roles[role].step()
    return total, n, n - nm
