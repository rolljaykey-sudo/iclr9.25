"""Seeded V3 refits and independent text selection with atomic epoch recovery."""
from itertools import islice
import math
from time import monotonic

import numpy as np
import torch

from acl_p0 import loss, train as at
from comor_v2.stage3 import data as dat, training as tr
from comor_v2.stage3_v3 import grouped_plan, fit_role_statistics, training as vt
from p0v3 import controls, fit as p0
from . import common as c, models, objective


class Pause(Exception):
    """Stop at a recoverable boundary and release the worker claim."""


def check_time(deadline):
    if monotonic() >= deadline:
        raise Pause()


def loader(cell, tok, stats, src, seed, ix=None, labels=False, shuffle=False):
    bb, name = models.recipe(cell)
    ds = cell[2]
    if name == 'v3':
        return p0.loader(tok, ds, stats, src, seed, ix, shuffle)
    return models.acl.loader(bb, name, ds, tok, src, stats, ix, seed, labels, shuffle)


def indices(ids, ident):
    held = stop = None
    kind = ident['kind']
    if kind == 'deploy':
        ix = np.arange(len(ids))
    else:
        part = grouped_plan(ids)[ident['index']]
        if kind == 'pilot':
            ix, stop = part['fit'], part['early_stop']
        else:
            ix, held = part['refit'], part['outer_held']
    for name, rows in [('fit', ix), ('held', held), ('stop', stop)]:
        digest = None if rows is None else c.pr.fingerprint(ids[rows].tolist())
        if digest != ident[name]:
            raise ValueError(f'Changed {name} split')
    return ix, held, stop


def make_clocks(m, ident, steps):
    if ident['track'] == 'text_cap12':
        return {'T': vt._Clock(list(m.records()), steps, ident['clocks'][0])}
    return vt._make_clocks(m, steps, loss.caps(ident['dataset']))


def train_epochs(m, loaders, ident, dest, n_fit, device, deadline):
    cell = ident['track'], ident['arm'], ident['dataset']
    kt, km = ident['clocks']
    limit = km or kt
    accum = ident['accumulation']
    learn = loaders['fit']
    steps = math.ceil(len(learn) / accum)
    if learn.batch_size != ident['microbatch'] or not steps:
        raise ValueError('Invalid microbatch or empty split')
    clocks = make_clocks(m, ident, steps)
    freeze = km is not None and controls.eligible_freeze(cell[1]) and ident['ssd']
    ssd = torch.Generator().manual_seed(ident['seed'] + 104729)

    def check_clocks(ep):
        for r, role in clocks.items():
            expected = min(kt, ep) if r == 'T' and freeze else ep
            if role.scheduler.last_epoch != steps * expected:
                raise ValueError(f'Wrong {r} optimizer clock at epoch {ep}')

    def freeze_text():
        clocks['T'].install_ema()
        clocks['T'].optimizer.zero_grad(set_to_none=True)
        m.freeze_text()

    resume = dest / 'last.pt'
    hist = []
    if resume.exists():
        state = tr._load(resume)
        hist = state['history']
        if (state['identity'] != ident or not 1 <= len(hist) <= limit or
                [h['epoch'] for h in hist] != list(range(1, len(hist)+1))):
            raise ValueError(f'Mismatched recovery {dest}')
        for r, role in clocks.items():
            role.restore(state['clocks'][r])
        check_clocks(len(hist))
        tr._restore_rng(state['rng'], device, loaders)
        ssd.set_state(state['ssd'])
        del state
        if freeze and len(hist) >= kt:
            freeze_text()
    for ep in range(len(hist)+1, limit+1):
        check_time(deadline)
        start = monotonic()
        joint = ep <= kt or not freeze
        m.train()
        it = iter(learn)
        n = empty = 0
        total = 0.
        while window := list(islice(it, accum)):
            check_time(deadline)
            val, count, missing = objective.step(cell, m, window, clocks, ssd, joint)
            n += count
            empty += missing
            total += val * count
        if n != n_fit:
            raise ValueError('Unexpected training row count')
        check_clocks(ep)
        if freeze and ep == kt:
            freeze_text()
        error = None
        if 'inner' in loaders:
            with clocks['T'].evaluating():
                error = vt._inner_error(m, loaders['inner'], cell[2], 'T')
        hist.append(dict(epoch=ep, joint=joint, n=n, empty=empty, loss=total/n,
                         inner_mae=error, seconds=monotonic()-start))
        dat.save_torch(resume, dict(identity=ident, history=hist, ssd=ssd.get_state(),
                       rng=tr._rng(device, loaders), clocks={r: v.snapshot() for r, v in clocks.items()}))
        c.save(dest / 'progress.json', dict(identity=ident, history=hist))
        print(cell, ident['kind'], ident['index'], ep, '/', limit, hist[-1], flush=True)
    for role in clocks.values():
        role.install_ema()
    return hist, {r: v.horizon for r, v in clocks.items()}


def fit(key, device, deadline=math.inf):
    cell, kind = key[:3], key[3]
    ds = cell[2]
    name = models.recipe(cell)[1]
    dest = c.folder(key)
    if c.archived(key) or (dest/'fit.json').exists():
        raise ValueError(f'Already sealed {key}')
    dest.mkdir(exist_ok=True, parents=True)
    ident = c.identity(key)
    src = at.source(ds, name, 'train')
    ids = np.asarray(src.ids)
    ix, held, stop = indices(ids, ident)
    seed = ident['seed']
    tok = models.tokenizer(cell)
    stats = None if name == 'text' else fit_role_statistics(src, ix)
    loaders = dict(fit=loader(cell, tok, stats, src, seed, ix, True, True))
    if stop is not None:
        loaders['inner'] = loader(cell, tok, stats, src, seed, stop, True)
    tr._seed(seed)
    m = models.build(cell, tok, device)
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    gpu = device.type == 'cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    hist, horizons = train_epochs(m, loaders, ident, dest, len(ix), device, deadline)
    check_time(deadline)
    kt, km = ident['clocks']
    files = []
    if kind == 'pilot':
        kt = c.selected(hist)
        # A restart can land between the last epoch snapshot and its progress record.
        files.append(dest / 'progress.json')
        c.save(files[-1], dict(identity=ident, history=hist))
    else:
        if kind == 'deploy':
            files.append(dest / 'checkpoint.pt')
            dat.save_torch(files[-1], dict(identity=ident, statistics=stats,
                           weights={n: p.detach().cpu() for n, p in params.items()}))
        target = src if held is not None else at.source(ds, name, 'valid')
        rows = at.predict(m, name, loader(cell, tok, stats, target, seed, held))
        np.testing.assert_array_equal(rows['ids'], ids[held] if held is not None else target.ids)
        files.append(dest / ('held.npz' if held is not None else 'valid.npz'))
        dat.save_npz(files[-1], **rows)
    c.save(dest / 'fit.json', dict(identity=ident, history=hist, k_t=kt, k_m=km, n_fit=len(ix),
           at_cap=kt == c.TEXT_CAP if kind == 'pilot' else None, scheduler_horizon_steps=horizons,
           trainable=sum(p.numel() for p in params.values()),
           gpu=torch.cuda.get_device_name(device) if gpu else 'cpu',
           peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else 0,
           sha256={p.name: c.sha(p) for p in files}))
    (dest / 'last.pt').unlink(missing_ok=True)
