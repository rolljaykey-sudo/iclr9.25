"""V3 and P0 B1 optimizer windows with natural sensor availability throughout."""
import torch

from comor_v2.stage3_v3.training import (DATASETS, M_ROLES, _endpoint_terms, _feasible,
                                        _on_device, effective_presence, histogram_targets)


def window_op_nossd(m, window, ds, clocks, joint):
    """Use whole-window recipient counts, even for partial accumulation windows."""
    english = DATASETS[ds]["profile"] == "mosi"
    masks = [effective_presence(batch, None).any(-1) for batch in window]
    n = sum(mask.numel() for mask in masks)
    nm = sum(int(mask.sum()) for mask in masks)
    signs = [(b["labels"].reshape(-1) != 0) if english else torch.ones_like(mask)
             for b, mask in zip(window, masks)]
    nt_sign = sum(int(sign.sum()) for sign in signs)
    nm_sign = sum(int((mask & sign).sum()) for mask, sign in zip(masks, signs))
    device = next(m.parameters()).device
    active = ("T", "M") if joint else ("M",)
    for role in active:
        clocks[role].optimizer.zero_grad(set_to_none=True)
    total = 0.
    for raw, has_m in zip(window, masks):
        if not joint and not has_m.any():
            continue
        batch = _on_device(raw, device)
        out = m(batch, ssd_actions=None)
        z = batch["labels"].reshape(-1).float() / DATASETS[ds]["scale"]
        target = histogram_targets(z)
        valid = (z != 0) if english else torch.ones_like(z, dtype=torch.bool)
        loss = z.new_zeros(())
        if joint:
            endpoint, polarity = _endpoint_terms(out["T"], z, target, english)
            loss = .35 * (endpoint.sum() / n + polarity[valid].sum() / max(1, nt_sign))
        if has_m.any():
            feasible = _feasible(out["presence"])
            enabled = feasible.any(-1)
            # Select eligible clips before logsumexp to keep empty-set rows
            # out of both its forward and backward passes.
            mask = feasible[enabled]
            count = mask.sum(-1).float()
            terms = [_endpoint_terms(out[r], z, target, english) for r in M_ROLES]
            def clip_mean(vectors):
                values = torch.stack(vectors, dim=-1)[enabled]
                return values.masked_fill(~mask, 0.).sum(-1) / count
            mean_endpoint = clip_mean([pair[0] for pair in terms])
            mean_polarity = clip_mean([pair[1] for pair in terms])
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
        clocks[role].step()
    return total, n, n - nm


def window_b1_nossd(m, window, ds, clocks):
    """Specialize ensemble_step to its one TAV endpoint, including natural 00 rows."""
    device = next(m.parameters()).device
    english = ds in ('mosi', 'mosei')
    n = sum(len(b['labels']) for b in window)
    nt = sum(int((b['labels'] != 0).sum()) for b in window) if english else n
    for role in ('T', 'M'):
        clocks[role].optimizer.zero_grad(set_to_none=True)
    total = 0.
    empty = 0
    for raw in window:
        batch = _on_device(raw, device)
        y = batch['labels'].reshape(-1).float() / DATASETS[ds]['scale']
        target = histogram_targets(y)
        out = m(batch, ssd_actions=None)
        empty += int((~out['presence'].any(-1)).sum())
        keep = y != 0 if english else torch.ones_like(y, dtype=torch.bool)
        val, pol = _endpoint_terms(out['TAV'], y, target, english)
        loss = val.sum() / n + pol[keep].sum() / max(1, nt)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        total += float(loss.detach())
    for role in ('T', 'M'):
        clocks[role].step()
    return total, n, empty


def step_nossd(m, window, ds, clocks, joint, arm):
    m.checkpointing = max(x['input_ids'].shape[1] for x in window) > 136
    if arm == 'OP_NoSSD':
        return window_op_nossd(m, window, ds, clocks, joint)
    if arm == 'B1_NoSSD' and joint and m.arm == 'B1':
        return window_b1_nossd(m, window, ds, clocks)
    raise ValueError(f'Invalid arm or clock phase {arm}, joint={joint}')
