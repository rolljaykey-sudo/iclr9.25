"""Replay the corresponding frozen V3 fit plan, including both scheduler horizons."""
from itertools import islice
import math
from time import perf_counter

import numpy as np
import torch

from comor_v2.stage3 import data as dat, training as tr
from comor_v2.stage3_v3 import (model as base, training as train, prepared,
                               grouped_plan, fit_role_statistics)
from .common import pr, save, sha, folder, identity
from p0v3 import controls
from .train_step import step_nossd


def build(arm, ds, device):
    if arm == 'OP_NoSSD':
        return base.build_model(ds, device)
    if arm == 'B1_NoSSD':
        return controls.model(ds, device, 'B1')
    raise ValueError(arm)


def loader(tokenizer, ds, stats, source, seed, indices=None, learn=False):
    profile = pr.DATASETS[ds]['profile']
    return dat.make_loader(source, stats, indices, tokenizer, base.BACKBONE, profile,
                           seed=seed, labels=learn, shuffle=learn, batch_size=4,
                           collator=base.make_collator(tokenizer, profile))


def fit(key, device):
    arm, ds, kind, index = key
    dest = folder(key)
    dest.mkdir(exist_ok=True, parents=True)
    ident = identity(key)
    k_t, k_m = ident['clocks']
    seed = ident['seed']
    source = prepared(ds, 'train')
    ids = np.asarray(source.ids)
    if kind == 'oof':
        part = grouped_plan(ids)[index]
        fit_ix, held = part['refit'], part['outer_held']
        assert pr.fingerprint(ids[held].tolist()) == ident['held']
    else:
        fit_ix, held = np.arange(len(ids)), None
    assert pr.fingerprint(ids[fit_ix].tolist()) == ident['fit']
    stats = fit_role_statistics(source, fit_ix)
    tokenizer = base.load_tokenizer(base.BACKBONE)
    tr._seed(seed)
    m = build(arm, ds, device)
    params = {k: p for k, p in m.named_parameters() if p.requires_grad}
    learn = loader(tokenizer, ds, stats, source, seed, fit_ix, True)
    steps = math.ceil(len(learn) / 4)
    clocks = train._make_clocks(m, steps, {'T': 6, 'M': 12})
    freeze = arm == 'OP_NoSSD'
    resume = dest / 'last.pt'
    hist = []
    if resume.exists():
        state = tr._load(resume)
        if state['identity'] != ident:
            raise ValueError(f'Mismatched recovery {dest}')
        for role, clock in clocks.items():
            clock.restore(state['clocks'][role])
        tr._restore_rng(state['rng'], device, dict(fit=learn))
        hist = state['history']
        del state
    gpu = device.type == 'cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    if freeze and len(hist) >= k_t:
        clocks['T'].install_ema()
        m.freeze_text()
    for ep in range(len(hist) + 1, k_m + 1):
        start = perf_counter()
        joint = ep <= k_t or not freeze
        m.train()
        it = iter(learn)
        count = empty = 0
        loss = 0.
        while window := list(islice(it, 4)):
            value, n, n00 = step_nossd(m, window, ds, clocks, joint, arm)
            count += n
            empty += n00
            loss += n * value
        assert count == len(fit_ix)
        for role, clock in clocks.items():
            assert clock.scheduler.last_epoch == steps * (min(k_t, ep) if role == 'T' and freeze else ep)
        if freeze and ep == k_t:
            clocks['T'].install_ema()
            clocks['T'].optimizer.zero_grad(set_to_none=True)
            m.freeze_text()
        hist.append(dict(epoch=ep, joint=joint, loss=loss/count, n=count, empty=empty,
                         seconds=perf_counter()-start))
        dat.save_torch(resume, dict(identity=ident, history=hist,
                       rng=tr._rng(device, dict(fit=learn)),
                       clocks={r: c.snapshot() for r, c in clocks.items()}))
        save(dest / 'progress.json', dict(identity=ident, history=hist))
        print(key, 'epoch', ep, '/', k_m, 'loss', loss/count, flush=True)
    for clock in clocks.values():
        clock.install_ema()
    cp = dest / 'checkpoint.pt'
    dat.save_torch(cp, dict(identity=ident, statistics=stats,
                   weights={n: p.detach().cpu() for n, p in params.items()}))
    target = source if kind == 'oof' else prepared(ds, 'valid')
    rows = train.predict_rows(m, loader(tokenizer, ds, stats, target, seed, held))
    assert np.array_equal(rows['ids'], ids[held] if kind == 'oof' else target.ids)
    output = dest / ('held.npz' if kind == 'oof' else 'valid.npz')
    dat.save_npz(output, **rows)
    save(dest / 'fit.json', dict(identity=ident, history=hist, n_fit=len(fit_ix),
         trainable=sum(p.numel() for p in params.values()),
         gpu=torch.cuda.get_device_name(device) if gpu else 'cpu',
         peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else 0,
         sha256={p.name: sha(p) for p in (cp, output)}))
    resume.unlink(missing_ok=True)
