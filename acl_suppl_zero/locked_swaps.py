"""Paired polarity-lock diagnostics on the archived cross-source experiments."""
import csv
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
from . import common as c, llama_swaps, swaps

MODES = ('A', 'V', 'AV')
ANCHORS = ('Indep_T', 'Internal_T')


def lock(t, f):
    """Same zero convention as supplementary_experiments/eval_polarity_lock.py."""
    return np.sign(t) * np.abs(f)


def components(f, y):
    magnitude = abs(abs(f) - abs(y))
    opposite = 2 * np.minimum(abs(f), abs(y)) * (f*y < 0)
    np.testing.assert_allclose(magnitude + opposite, abs(f-y), atol=1e-12, rtol=0)
    return magnitude, opposite


def metrics(ids, y, t, clean, swap):
    """Native scores in seed x clip order. All contrasts share bootstrap draws."""
    shape = (len(c.SEEDS), len(ids))
    c.require(y.shape == (len(ids),) and all(x.shape == shape and np.isfinite(x).all()
              for x in (t, clean, swap)), 'Unpaired or nonfinite scores')
    a = abs(t-y)
    lc, ls = (abs(lock(t, f)-y) for f in (clean, swap))
    fc, fs = abs(clean-y), abs(swap-y)
    mc, sc = components(clean, y)
    ms, ss = components(swap, y)
    contrasts = dict(delta_locked_mae=ls-lc, locked_gain_clean=a-lc, locked_gain_swap=a-ls,
                     delta_free_mae=fs-fc, delta_M=ms-mc, delta_S=ss-sc)
    diff = np.column_stack([x.mean(0) for x in contrasts.values()])
    lo, hi = c.sc.boot(ids, diff)
    row = dict(n_clips=len(ids), n_groups=len(np.unique(c.sc.rr._groups(ids))),
               anchor_mae=a.mean(), locked_clean_mae=lc.mean(), locked_swap_mae=ls.mean(),
               free_clean_mae=fc.mean(), free_swap_mae=fs.mean())
    for j, key in enumerate(contrasts):
        row[key] = diff[:, j].mean()
        row[key+'_low'], row[key+'_high'] = lo[j], hi[j]
    c.require(abs(row['delta_M']+row['delta_S']-row['delta_free_mae']) < 1e-12, 'M+S mismatch')
    return row


def independent(bb, ds, ids, z):
    path = c.artifact(c.ACL/bb/'text'/ds/'assess/0', 'test.npz')
    return c.align(c.npz(path), ids, z, seeds=True)['text'] * c.scale(ds)


def parity(bb, ds, ix, text):
    """Recover complete-case full-test values by removing incomplete clip errors."""
    path = (c.verify(c.ACL/'reference'/ds/'test.npz') if bb=='qwen'
            else c.artifact(c.ACL/bb/'v3'/ds/'assess/0', 'test.npz'))
    source = c.source(ds, 'test')
    ref = c.align(c.npz(path), source.ids, source.labels.astype(float)/c.scale(ds), seeds=True)
    y, f, internal = (ref[k]*c.scale(ds) for k in ('z', 'full', 'text'))
    incomplete = np.ones(len(y), bool)
    incomplete[ix] = False
    rows = []
    for name, t in [('T', text), ('internal_T', internal)]:
        errors = abs(lock(t, f)-y)
        expected = errors.mean(1)
        adjusted = (expected*len(y)-errors[:, incomplete].sum(1))/len(ix)
        actual = errors[:, ix].mean(1)
        np.testing.assert_allclose(actual, adjusted, atol=1e-14, rtol=0)
        np.testing.assert_allclose(errors.mean(), float(expected.mean()), atol=1e-14, rtol=0)
        rows.append(dict(backbone=bb, dataset=ds, anchor=name, full_n=len(y), complete_n=len(ix),
                         table_mae=float(expected.mean()), complete_mae=actual.mean(),
                         max_seed_error=abs(actual-adjusted).max()))
    return rows


def plans(ds, repeat=False):
    src = c.source(ds, 'test')
    ids, z = np.asarray(src.ids), src.labels.astype(float)/c.scale(ds)
    results = []
    for seed in c.SEEDS:
        ref = c.align(c.npz(c.verify(c.TEST/ds/'readouts'/f'test_{seed}.npz')), ids, z)
        primary, digest = c.donor(ds, seed, ids, z, ref['presence'])
        if results:
            for key in ('ids', 'ix', 'y'):
                np.testing.assert_array_equal(primary[key], results[0][0][key])
        if repeat:
            other, _ = c.donor(ds, seed, ids, z, ref['presence'], True)
            c.require(not np.array_equal(other['donor'], primary['donor']), 'Duplicate permutation')
            primary['AV2'] = other['AV']
        results.append((primary, digest))
    return ids, z, results


def archived(bb, model, ds, inputs):
    if bb == 'llama':
        root = c.ACL/'llama/v3'/ds
        dest = root/'assess/0'
        weights = c.readout(root)['context']['full']['static_simplex'][3]
    elif model == 'OnePass':
        weights = c.read(c.verify(c.V3/ds/'readouts/fits.json'))['preprocessing']['static_simplex'][3]
    else:
        dest = (c.DIRECT if model == 'OnePass-Direct' else c.NO/'OP_NoSSD')/ds/'assess/0'
        weights = c.read(c.artifact(dest, 'readout.json'))['weights'][3]
    blocks = []
    for seed, (plan, digest) in zip(c.SEEDS, inputs, strict=True):
        if bb == 'llama':
            path = llama_swaps.DEST/f'{ds}_{seed}.npz'
            expected = dict(ds=ds, seed=seed, donor_sha256=digest,
                            checkpoint=c.sha(c.artifact(root/'deploy'/str(seed), 'checkpoint.pt')),
                            readout=c.sha(c.artifact(dest, 'readout.json')),
                            test=c.sha(c.artifact(dest, 'test.npz')), code=c.sha(Path(llama_swaps.__file__)))
            x = llama_swaps.resume(path, expected)
            c.require(x is not None, path)
        elif model == 'OnePass':
            x = plan
        else:
            x = c.npz(c.artifact(dest, f'swap_{seed}.npz'))
        for key in ('ids','ix','y','donor'):
            np.testing.assert_array_equal(x[key], plan[key])
        if x is not plan:
            c.require(x['donor_sha256'].item() == digest, model)
        if 'weights' in x:
            np.testing.assert_allclose(x['weights'], weights, atol=1e-14, rtol=0)
        swaps.audit(x, weights, ds, seed, model, x.get('AV2'))
        blocks.append(x)
    return blocks


def paired_rows(bb, model, ds, blocks, text, mask, **meta):
    """Select recipients only. Donors can be outside the paired subset."""
    first = blocks[0]
    ids, y = first['ids'][mask], first['y'][mask]
    for b in blocks:
        for key in ('ids','ix','y'):
            np.testing.assert_array_equal(b[key], first[key])
    clean = np.stack([b['clean'][mask] for b in blocks])
    for anchor, t in zip(ANCHORS, [text[:, first['ix'][mask]], clean[:, :, 0]]):
        for mode in (*MODES, 'AV2') if 'AV2' in first else MODES:
            swapped = np.stack([b[mode][mask] for b in blocks])
            np.testing.assert_array_equal(clean[:, :, 0], swapped[:, :, 0])
            yield dict(backbone=bb, model=model, dataset=ds, **meta, anchor=anchor, mode=mode,
                       **metrics(ids, y, t, clean[:, :, -1], swapped[:, :, -1]))


def interval(r, key):
    return f"{r[key]:+.5f} [{r[key+'_low']:+.5f}, {r[key+'_high']:+.5f}]"


def report(rows, checks):
    lines = ['# Does the locked gain survive cross-source replacement?',
             'Positive Δ locked means replacement increased MAE with text polarity fixed. '
             'Positive gain means the locked score beats its text anchor. A negative swapped gain '
             'means replacement made it worse than text. These contrasts measure dependence on '
             'alignment across sources and can include source-specific cues.',
             'Native MAE over complete clips. Each interval averages three paired seeds per clip '
             'before 5,000 source-video bootstrap draws (95%, seed 20261213). Zero anchors stay zero. '
             'AV2 uses the second joint permutation and the first run’s clean predictions.']
    for anchor in ANCHORS:
        lines.append('## '+anchor+' paired gains and degradation')
        data = [dict(r, clean_gain=interval(r,'locked_gain_clean'), swapped_gain=interval(r,'locked_gain_swap'),
                     delta_locked=interval(r,'delta_locked_mae')) for r in rows if r['anchor']==anchor]
        lines.append(c.table(data, 'backbone model dataset mode n_clips n_groups clean_gain swapped_gain delta_locked'))
    lines += ['## Unrestricted degradation',
              'M is absolute magnitude error. S is the extra cost of opposite nonzero signs. '
              'Their changes sum to the unrestricted MAE change. Both anchors share these predictions.',
              c.table([dict(r, free=interval(r,'delta_free_mae'), M=interval(r,'delta_M'),
                            S=interval(r,'delta_S')) for r in rows if r['anchor']=='Indep_T'],
                      'backbone model dataset mode free M S'),
              '## full-test parity',
              'The local table uses full test predictions and its separately calibrated internal text. '
              'Complete MAE removes incomplete clips from those predictions. The maximum seed error '
              'compares direct selection with subtraction from the local full-test totals. The intervention '
              'tables use the matched swap runs’ clean F and first branch, which can differ from the local full-test scores.',
              c.table(checks, 'backbone dataset anchor full_n complete_n table_mae complete_mae max_seed_error'),
              'Direct uses its verified assessment readout and swaps.']
    return '\n\n'.join(lines)+'\n'


def main():
    c.protocol_check()
    rows, checks = [], []
    for ds in c.DS:
        ids, z, inputs = plans(ds, repeat=True)
        models = [('qwen','OnePass')]
        if ds in c.SMALL:
            models += [('llama','OnePass'), ('qwen','OnePass-Direct'), ('qwen','OP_NoSSD')]
        for bb, model in models:
            print('Checking', bb, ds, model, flush=True)
            text = independent(bb, ds, ids, z)
            blocks = archived(bb, model, ds, inputs)
            if model == 'OnePass':
                checks.extend(parity(bb, ds, blocks[0]['ix'], text))
            rows.extend(paired_rows(bb, model, ds, blocks, text, slice(None)))
    c.require(len(rows)==68 and len(checks)==12, 'Incomplete coverage')
    c.export('locked_swaps', rows)
    c.write('locked_swaps_report.md', report(rows, checks))
    c.save('locked_swaps_verification.json', dict(inputs=c.CHECKED, parity=checks,
           outputs={p: c.sha(c.OUT/p) for p in ('locked_swaps.csv','locked_swaps_report.md')}))
    print((c.OUT/'locked_swaps_report.md').read_text().split('## Unrestricted')[0])


if __name__ == '__main__':
    with c.claim('locked_swaps'):
        main()
