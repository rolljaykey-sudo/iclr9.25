"""Matched replacements, zero references and native sensor removal. Inference only."""
import gc
import os
from pathlib import Path

import numpy as np
import torch
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3_v3 import model as base
from p0v3 import controls
from . import common as c, llama_swaps, locked_swaps as locked

DEST = c.OUT/'interventions'
CROSS, WITHIN, ZERO, REMOVE = ('cross_source', 'within_source', 'fixed_zeros', 'availability_removal')
MODES = ('clean', *locked.MODES)
REMOVAL_CODES = dict(clean=3, A=2, V=1, AV=0)


def eligible(ids):
    groups = c.sc.rr._groups(ids)
    return np.bincount(groups)[groups] >= 2


def derangement(ids, seed):
    """Permute each source into a random cycle on the eligible recipient index."""
    groups = c.sc.rr._groups(ids)
    rng = np.random.default_rng(20261213 + seed)
    d = np.empty(len(ids), dtype=np.int64)
    for g in np.unique(groups):
        ix = rng.permutation(np.flatnonzero(groups == g))
        c.require(len(ix) >= 2, 'Singleton in within-source recipient set')
        d[ix] = np.roll(ix, 1)
    c.require(np.all(d != np.arange(len(d))) and np.all(groups[d] == groups), 'Invalid derangement')
    np.testing.assert_array_equal(np.sort(d), np.arange(len(d)))
    return d


def transform(row, condition, mode, other=None):
    """Operate on PreparedDataset outputs. Never mutate the clean recipient."""
    if mode == 'clean':
        return row
    c.require(mode in locked.MODES, mode)
    if condition == WITHIN:
        return llama_swaps.replace(row, other, mode)
    c.require(condition in (ZERO, REMOVE), condition)
    out = dict(row, presence=row['presence'].clone(), quality=row['quality'].clone())
    for j, name in enumerate(('audio','vision')):
        if 'AV'[j] in mode:
            out[name] = torch.zeros_like(row[name])
            if condition == REMOVE:
                out['presence'][j] = False
                out['quality'][j] = 0
                out[name+'_lengths'] = torch.zeros_like(row[name+'_lengths'])
    return out


def calibration(model, ds):
    if model == 'OnePass':
        path = c.verify(c.V3/ds/'readouts/fits.json')
        fit = c.read(path)
        c.require(fit['dataset']==ds and fit['routers']['R_CU']['alpha']==0, path)
        ctx = fit['preprocessing']
    else:
        c.require(model=='C3' and ds=='sims', (model, ds))
        root = c.P0/model/ds
        fit = c.readout(root)
        path = root/'assess/0/readout.json'
        ctx = dict(fit['preprocessing'], static_simplex=fit['weights'])
    w = np.asarray(ctx['static_simplex'])
    c.require(w.shape==(4,4) and np.min(w)>=0, path)
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-12)
    return ctx, c.sha(path)


def layout(rows, tok, model):
    # Reproduce the two archived inference layouts, including stable tie order.
    if model == 'OnePass':
        ids = tok([r['raw_text'] for r in rows], add_special_tokens=False,
                  truncation=True, max_length=128)['input_ids']
        lengths = np.array(list(map(len, ids)))
    else:
        lengths = np.array([len(r['raw_text']) for r in rows])
    order = np.argsort(lengths, kind='stable')
    batches = []
    start = 0
    while start < len(order):
        size = 16 if model=='C3' else (40 if lengths[order[start:start+40][-1]]<=64 else 20)
        batches.append(order[start:start+size])
        start += size
    return batches


@torch.inference_mode()
def forward(model, rows, batches, collate, ds, ctx, device):
    blocks = []
    for ix in batches:
        b = c.tr._on_device(collate([rows[i] for i in ix]), device)
        result = model(b)
        c.require(torch.equal(result['presence'], b['presence']), 'Native availability changed')
        blocks.append(torch.stack([torch.cat([result[r]['score'][:, None], result[r]['logits']], 1)
                                   for r in c.ROLES], 1).float().cpu().numpy())
    raw = np.concatenate(blocks)[np.argsort(np.concatenate(batches))]
    tab = {k: torch.stack([r[k] for r in rows]).numpy() for k in ('presence', 'quality')}
    for j, name in enumerate(c.ROLES):
        tab[name], tab['logits_'+name] = raw[:, j, 0], raw[:, j, 1:]
    scores, codes = c.sc.matrix(tab, ds, 'V3', ctx)
    w = np.asarray(ctx['static_simplex'])[codes]
    return np.column_stack((scores, (scores*w).sum(1))) * c.scale(ds), codes


def simulate(run, rows, clean, condition, keep, donor):
    positions = np.flatnonzero(keep)
    result = dict(clean=clean[keep])
    if condition == WITHIN:
        # Keep singleton rows as untouched batch padding. Never save or score them.
        pairs = dict(zip(positions, positions[donor], strict=True))
    for mode in locked.MODES:
        if condition == WITHIN:
            batch = [transform(r, condition, mode, rows[pairs[i]]) if i in pairs else r
                     for i, r in enumerate(rows)]
        else:
            batch = [transform(r, condition, mode) for r in rows]
        scores, codes = run(batch)
        expected = REMOVAL_CODES[mode] if condition == REMOVE else 3
        c.require(np.all(codes == expected), (condition, mode))
        result[mode] = scores[keep]
    return result


def cross_source(model, ds, seed, plan):
    if model=='OnePass':
        return {k: plan[k] for k in MODES}, c.sha(c.REPORT/f'{ds}_{seed}.npz')
    dest = c.P0/model/ds/'assess/0'
    path = c.verify(dest/f'swap_{seed}.npz')
    x = c.npz(path)
    for key in ('ids','donor','y'):
        np.testing.assert_array_equal(x[key], plan[key])
    # No upstream NPZ digest for C3. Check the local snapshot and every assessment statistic.
    refs = c.receipt(dest)['swaps'][str(seed)]
    for mode in locked.MODES:
        shifts = abs(x[mode]-x['clean'])
        delta = abs(x[mode]-x['y'][:, None])-abs(x['clean']-x['y'][:, None])
        for name, values in [('shift', shifts.mean(0)), ('max_shift', shifts.max(0)),
                             ('delta_mae', delta.mean(0))]:
            np.testing.assert_allclose(values, refs[mode][name], rtol=0, atol=1e-12)
    return {k: x[k] for k in MODES}, c.sha(path)


def differences(x):
    return x['clean'] - x['A'] - x['V'] + x['AV']


def validate(x, model, condition, weights):
    clean = x['clean']
    for mode in MODES:
        code = REMOVAL_CODES[mode] if condition == REMOVE else 3
        p = x[mode]
        c.require(p.shape==(len(x['ids']),5) and np.isfinite(p).all(), mode)
        np.testing.assert_allclose(p[:, :4] @ weights[code], p[:, 4], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(p[:, 0], clean[:, 0])
        if condition == REMOVE:
            np.testing.assert_array_equal(p[:, :4], p[:, np.arange(4) & code])
        if mode in ('A', 'V'):
            retained, excluded = (1,2) if mode=='A' else (2,1)
            c.require(abs(p[:, retained]-clean[:, retained]).mean()>0, (model, condition, mode))
            leak = abs(p[:, excluded]-clean[:, excluded]).max()
            if condition != REMOVE:
                c.require(leak==0 if model=='OnePass' else leak>0, (model, condition, mode, leak))
    if condition != REMOVE and model=='OnePass':
        mix = differences(x)
        c.require(abs(mix[:, 4]-weights[3,3]*mix[:, 3]).max()<1e-12, 'Proposition 2')


def collect_seed(model, ds, seed, plan, digest, ctx, fit_hash, make_run):
    """Verify cached units before reuse. Instantiate the GPU model only on a cache miss."""
    root = (c.V3 if model=='OnePass' else c.P0/model)/ds
    cp_hash = c.sha(c.artifact(root/'deploy'/str(seed), 'checkpoint.pt'))
    cross, cross_hash = cross_source(model, ds, seed, plan)
    mask = eligible(plan['ids'])
    c.require((len(mask), int(mask.sum())) == {'mosi':(685,685),'sims':(457,452)}[ds], ds)
    weights = np.asarray(ctx['static_simplex'])
    if model == 'OnePass':
        np.testing.assert_array_equal(weights[3], plan['weights'])
    blocks = {}
    run = None
    for condition in (CROSS, WITHIN, ZERO, REMOVE):
        if model=='C3' and condition==REMOVE:
            continue
        keep = mask if condition==WITHIN else np.ones(len(mask), bool)
        selected = {k:plan[k][keep] for k in ('ids','ix','y')}
        if condition==CROSS:
            selected['donor'] = plan['donor']
        elif condition==WITHIN:
            selected['donor'] = derangement(selected['ids'], seed)
        codes = np.array([REMOVAL_CODES[k] if condition==REMOVE else 3 for k in MODES])
        selected.update(paired=mask[keep], codes=codes, weights=weights[codes], modes=np.array(MODES))
        path = DEST/model/ds/condition/f'{seed}.npz'
        inputs = dict(model=model, dataset=ds, seed=seed, condition=condition, checkpoint=cp_hash,
                      readout=fit_hash, donor_sha256=digest, cross_sha256=cross_hash,
                      code=c.sha(Path(__file__)), replace_code=c.sha(Path(llama_swaps.__file__)))
        result = llama_swaps.resume(path, inputs)
        fresh = result is None
        if fresh:
            if condition==CROSS:
                scores = cross
            else:
                if run is None:
                    run, rows = make_run(root, seed, plan)
                    clean, code = run(rows)
                    c.require(np.all(code==3), 'Expected complete clean inputs')
                scores = simulate(run, rows, clean, condition, keep, selected.get('donor'))
            result = dict(**selected, **scores, **inputs, job=os.environ.get('SLURM_JOB_ID', 'local'))
        for k, v in selected.items():
            np.testing.assert_array_equal(result[k], v)
        validate(result, model, condition, weights)
        mix = differences(result)
        if fresh:
            result['mixed_F'] = mix[:,4]
            if condition!=REMOVE:
                result['interaction_residual'] = mix[:,4]-weights[3,3]*mix[:,3]
            c.data.save_npz(path, **result)
            c.save(path.with_suffix('.json'), dict(inputs=inputs, sha256=c.sha(path)))
        blocks[condition] = result
        print('Saved' if fresh else 'Verified', path, flush=True)
    return blocks


def summarize(model, ds, blocks, text):
    metrics, polarity = [], []
    ref = blocks[CROSS][0]
    ids = ref['ids'][ref['paired']]
    for condition, seeds in blocks.items():
        mask = seeds[0]['paired']
        for x in seeds:
            np.testing.assert_array_equal(x['ids'][x['paired']], ids)
            np.testing.assert_array_equal(x['paired'], mask)
        paired = list(locked.paired_rows('qwen', model, ds, seeds, text, mask, condition=condition))
        polarity.extend(paired)
        mix = np.stack([differences(x)[mask] for x in seeds])
        fixed = condition!=REMOVE
        w = seeds[0]['weights'][0,3]
        ri = abs(mix[:,:,4]-w*mix[:,:,3]).max() if fixed else None
        clean = np.stack([x['clean'][mask] for x in seeds])
        if model=='OnePass' and fixed:
            c.require(ri<1e-12, (condition, ri))
        for j, mode in enumerate(locked.MODES):
            row = paired[j]
            c.require(row['anchor']=='Indep_T' and row['mode']==mode, mode)
            shift = abs(np.stack([x[mode][mask] for x in seeds])-clean)
            excluded = [k for k, role in enumerate(c.ROLES) if not set(mode).intersection(role)]
            retained = [k for k, letter in enumerate('AV', 1) if letter in mode]
            maximum = shift[:,:,excluded].max()
            if mode!='AV' and fixed:
                c.require(maximum==0 if model=='OnePass' else maximum>0, 'Unexpected paired leakage')
            metrics.append(dict(model=model, dataset=ds, condition=condition, mode=mode,
                n_clips=len(ids), n_groups=row['n_groups'], code=int(seeds[0]['codes'][j+1]),
                max_excluded_shift=maximum, mean_retained_shift=shift[:,:,retained].mean(),
                mean_abs_delta_F=shift[:,:,4].mean(), clean_mae=row['free_clean_mae'],
                swap_mae=row['free_swap_mae'], delta_mae=row['delta_free_mae'],
                delta_mae_low=row['delta_free_mae_low'], delta_mae_high=row['delta_free_mae_high'],
                R_I=ri, w_TAV=w, mean_I_F=mix[:,:,4].mean() if fixed else None,
                mean_abs_I_F=abs(mix[:,:,4]).mean() if fixed else None,
                mean_removal_mixed=None if fixed else mix[:,:,4].mean(),
                mean_abs_removal_mixed=None if fixed else abs(mix[:,:,4]).mean()))
    return metrics, polarity


def report(metrics, polarity):
    detail = [dict(r, delta=locked.interval(r, 'delta_mae')) for r in metrics]
    mixed = [dict(r, **{k: '—' for k,v in r.items() if v is None}) for r in metrics if r['mode']=='AV']
    out = ['# Matched Qwen interventions',
           'All comparisons use the same 685 MOSI or 452 CH-SIMS recipients. The five singleton '
           'CH-SIMS sources are excluded from every table. Cross-source donors retain their original '
           'assignment. Within-source donors form one random cycle per source and seed. '
           'Zeroing preserves lengths and availability. Removal switches to the native fallback simplex.',
           '## Branch shifts and unrestricted MAE',
           'Retained shift uses TA for A, TV for V and their average for AV. Excluded shift is the '
           'maximum over excluded branches, recipients and seeds. For AV only T is excluded. '
           'Code is audio presence plus twice vision presence.',
           c.table(detail, 'model dataset condition mode n_clips code max_excluded_shift mean_retained_shift mean_abs_delta_F delta'),
           '## Mixed differences',
           'With fixed availability, I(F) is clean minus A minus V plus AV. R_I is the maximum '
           'absolute residual against w_TAV times I(p_TAV). With removal, the analogous difference '
           'is F11 − F10 − F01 + F00. It includes changed weights and head aliases, so Proposition 2 '
           'does not apply. Signed and absolute means pool the paired clips and seeds.',
           c.table(mixed, 'model dataset condition mean_I_F mean_abs_I_F R_I mean_removal_mixed mean_abs_removal_mixed'),
           '## Polarity and unrestricted error decomposition',
           'Positive Δ locked means higher error with the clean text sign held fixed. M and S '
           'decompose the unrestricted change. Intervals use 5,000 paired source-video draws after '
           'averaging the three seeds per clip (95%, seed 20261213).']
    for anchor in locked.ANCHORS:
        rows = [dict(r, delta=locked.interval(r,'delta_locked_mae'), M=locked.interval(r,'delta_M'),
                     S=locked.interval(r,'delta_S')) for r in polarity if r['anchor']==anchor]
        out.extend(['### '+anchor, c.table(rows, 'model dataset condition mode delta M S')])
    return '\n\n'.join(out)+'\n'


def dataset(model, ds, tok, device):
    ids, z, plans = locked.plans(ds)
    text = locked.independent('qwen', ds, ids, z)
    src = c.source(ds, 'test', 'G')
    np.testing.assert_array_equal(ids, src.ids)
    ctx, fit_hash = calibration(model, ds)
    collate = base.make_collator(tok, c.pr.DATASETS[ds]['profile'])
    network = None

    def make_run(root, seed, plan):
        nonlocal network
        c.tr._seed(seed)
        if network is None:
            network = controls.model(ds, device, 'V3' if model=='OnePass' else model).eval()
        cp = c.checkpoint(root, seed)
        c.tr._restore(network, cp['weights'])
        rows = list(PreparedDataset(src, cp['statistics'], plan['ix'], labels=False))
        np.testing.assert_array_equal([r['id'] for r in rows], plan['ids'])
        batches = layout(rows, tok, model)
        return lambda batch: forward(network, batch, batches, collate, ds, ctx, device), rows

    blocks = {}
    for seed, (plan, digest) in zip(c.SEEDS, plans, strict=True):
        result = collect_seed(model, ds, seed, plan, digest, ctx, fit_hash, make_run)
        for name, x in result.items():
            blocks.setdefault(name, []).append(x)
    return summarize(model, ds, blocks, text)


@torch.no_grad()
def main():
    device = c.gpu()
    c.protocol_check()
    c.backbone('qwen')
    tok = base.load_tokenizer(base.BACKBONE)
    metrics, polarity = [], []
    for model, ds in [('OnePass','mosi'), ('OnePass','sims'), ('C3','sims')]:
        m, p = dataset(model, ds, tok, device)
        metrics.extend(m)
        polarity.extend(p)
        gc.collect()
        torch.cuda.empty_cache()
    c.require(len(metrics)==33 and len(polarity)==66, 'Incomplete interventions')
    c.export('interventions/interventions', metrics)
    c.export('interventions/interventions_locked', polarity)
    c.write(DEST/'interventions_report.md', report(metrics, polarity))


if __name__ == '__main__':
    with c.claim('interventions'):
        main()
