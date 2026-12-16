"""Recompute the aggregate MAE decomposition from the private OnePass run tree.

Usage: python decompose.py /path/to/project --out /path/to/output
Requires NumPy, SciPy and the frozen raw prediction and calibration artifacts.
The public summary tables alone are sufficient for check_release.py.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
SEEDS = (1111, 2222, 3333)
ROLES = ('T', 'TA', 'TV', 'TAV')
CASES = [('llama', 'mosi'), ('llama', 'sims'), ('qwen', 'mosi'),
         ('qwen', 'sims'), ('qwen', 'mosei'), ('qwen', 'simsv2')]
PAIRS = ('T-C', 'B1-C', 'A-B', 'B-C', 'A-C', 'internal_T-C', 'T-internal_T')


def read(file):
    with np.load(file, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def check(x, expected):
    np.testing.assert_allclose(x, expected, atol=1e-10, rtol=0)


def pair_heads(raw, cfg, fallback, scale):
    """Reproduce the *two-output* calibration, including its missing-view rule."""
    names = cfg['names']
    assert names == ['T', 'TAV']
    scores = np.column_stack([raw[r] for r in names]).astype(float)
    if scale == 1:
        scores = scores.clip(-1, 1)
    logits = np.stack([raw['logits_' + r] for r in names], axis=1).astype(float)
    probs = softmax(logits / np.asarray(cfg['temperatures'])[None, :, None], axis=2)
    cdf = probs.cumsum(2)
    pos = (cdf < .5).sum(2).clip(max=30)
    mass = np.take_along_axis(probs, pos[..., None], axis=2)[..., 0]
    high = np.take_along_axis(cdf, pos[..., None], axis=2)[..., 0]
    fraction = (1 - (high - .5) / mass).clip(0, 1)
    grid = np.linspace(-1., 1., 31)
    edges = np.r_[-1., .5 * (grid[1:] + grid[:-1]), 1.]
    median = edges[pos] + fraction * (edges[pos + 1] - edges[pos])
    heads = (1 - cfg['kappa']) * scores + cfg['kappa'] * median
    both = raw['presence'].all(1)
    heads[~both, :] = fallback[~both, None]
    w = cfg['tav_weight'] * both
    return heads, np.column_stack([1 - w, w])


def decompose(heads, weights, z, pred, scale):
    """Both arrays have shape (seed, clip, head). All losses use native units."""
    assert heads.shape == weights.shape
    assert np.isfinite(heads).all() and np.isfinite(weights).all() and weights.min() >= -1e-12
    check(weights.sum(2), 1.)
    check((heads * weights).sum(2), pred)
    errors = (heads - z[None, :, None]) * scale
    pos = (weights * np.maximum(errors, 0)).sum(2)
    neg = (weights * np.maximum(-errors, 0)).sum(2)
    q = (weights * np.abs(errors)).sum(2)
    j = 2 * np.minimum(pos, neg)
    risk = np.abs(pred - z) * scale
    check(q, pos + neg)
    check(q - j, risk)
    check(np.abs(pos - neg), risk)
    return q, j, risk


def case(project, bb, ds, split):
    root = project / 'outputs_acl_p0'
    scale = 1 if ds.startswith('sims') else 3
    def folder(arm):
        if arm == 'v3' and bb == 'qwen':
            return root / 'reference' / ds
        return root / bb / arm / ds / 'assess' / '0'

    base = read(folder('v3') / (split + '.npz'))
    ids, z = base['ids'], base['z']
    assert len(set(ids)) == len(z) == len(ids)
    components = {}

    def load_arm(arm):
        tab = read(folder(arm) / (split + '.npz'))
        np.testing.assert_array_equal(tab['ids'], ids)
        np.testing.assert_array_equal(tab['seeds'], SEEDS)
        check(z, tab['z'])
        return tab

    def single(label, value):
        components[label] = decompose(value[..., None], np.ones_like(value[..., None]),
                                      z, value, scale)

    single('T', load_arm('text')['text'])
    single('internal_T', base['text'])
    if ds in ('mosi', 'sims'):
        single('B1', (base if bb == 'qwen' else load_arm('single'))['single'])

    for arm, label in [('v3', 'B'), ('pair', 'A')]:
        if arm == 'pair' and ds not in ('mosi', 'sims'):
            continue
        here = folder(arm)
        tab = load_arm(arm)
        params = json.loads((here / 'readout.json').read_text())
        ctx = params.get('context', params)
        pair, weights, four_weights = [], [], []
        for i, seed in enumerate(SEEDS):
            if arm == 'v3' and bb == 'qwen':
                parent = project / 'outputs_stage3_v3'
                if split == 'test':
                    parent = parent / 'test_eval'
                raw_path = parent / 'onepass_v3' / ds / 'deploy' / str(seed) / (split + '.npz')
            elif split == 'test':
                raw_path = here / f'test_{seed}.npz'
            else:
                raw_path = here.parents[1] / 'deploy' / str(seed) / 'valid.npz'
            raw = read(raw_path)
            np.testing.assert_array_equal(raw['ids'], ids)
            heads, w = pair_heads(raw, ctx['two'], tab['text'][i], scale)
            pair.append(heads)
            weights.append(w)
            if arm == 'v3':
                code = raw['presence'].astype(int) @ np.array([1, 2])
                four_weights.append(np.asarray(ctx['full']['static_simplex'])[code])
        components[label] = decompose(np.stack(pair), np.stack(weights), z, tab['two'], scale)
        if arm == 'v3':
            heads = np.stack([tab['head_' + r] for r in ROLES], axis=2)
            components['C'] = decompose(heads, np.stack(four_weights), z, tab['full'], scale)
    return ids, components


def intervals(ids, quantities):
    """Resample source videos together, weighting clips equally in each draw."""
    assert all('$_$' in s for s in ids)
    groups, index = np.unique([s.partition('$_$')[0] for s in ids], return_inverse=True)
    sizes = np.bincount(index)
    sums = np.zeros((len(groups), len(quantities)))
    np.add.at(sums, index, np.column_stack([x.mean(0) for x in quantities]))
    rng = np.random.default_rng(20261213)
    draws = []
    for _ in range(50):
        take = rng.integers(len(groups), size=(100, len(groups)))
        counts = np.stack([np.bincount(row, minlength=len(groups)) for row in take]).astype(float)
        draws.append((counts @ sums) / (counts @ sizes)[:, None])
    return np.quantile(np.concatenate(draws), [.025, .975], axis=0)


def write(file, rows):
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(project, out):
    with (HERE / 'comparisons.csv').open() as f:
        refs = {(r['backbone'], r['ds'], r['split'], r['metric']): r for r in csv.DictReader(f)}
    levels, contrasts = [], []
    for bb, ds in CASES:
        for split in ('valid', 'test'):
            ids, parts = case(project, bb, ds, split)
            meta = dict(backbone=bb, ds=ds, split=split, clips=len(ids),
                        videos=len({s.partition('$_$')[0] for s in ids}))
            for label, (q, j, risk) in parts.items():
                for i, seed in enumerate(SEEDS):
                    levels.append(dict(**meta, model=label, seed=seed, Q=q[i].mean(),
                                       J=j[i].mean(), MAE=risk[i].mean(),
                                       cancellation_rate=(j[i] > 1e-12).mean()))
            items = {}
            for name in PAIRS:
                left, right = name.split('-')
                if left not in parts:
                    continue
                q0, j0, r0 = parts[left]
                q1, j1, r1 = parts[right]
                items[name, 'weighted_error_reduction'] = q0 - q1
                items[name, 'extra_cancellation'] = j1 - j0
                items[name, 'mae_reduction'] = r0 - r1
                check(q0 - q1 + j1 - j0, r0 - r1)
            lo, hi = intervals(ids, list(items.values()))
            for i, ((name, term), values) in enumerate(items.items()):
                row = dict(**meta, comparison=name, component=term, mean=values.mean(),
                           lo=lo[i], hi=hi[i], **dict(zip(map(str, SEEDS), values.mean(1))))
                if term == 'mae_reduction':
                    ref = refs[bb, ds, split, name]
                    for k in ('mean', 'lo', 'hi', '1111', '2222', '3333'):
                        check(row[k], float(ref[k]))
                contrasts.append(row)
            print(bb, ds, split, len(ids), 'clips checked', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'mae_components.csv', levels)
    write(out / 'mae_contrasts.csv', contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.project, args.out)
