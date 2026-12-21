"""OOF-only calibration, paired archived references and native-unit error components."""
import onepass_paths as paths
import numpy as np

from acl_p0 import assess as acl
from comor_v2.stage3 import evaluation
from comor_v2.stage3_v3 import prepared, grouped_plan
from p0v3 import scoring as sc
from . import common as c
from .models import recipe


def oof(ds, paths):
    src = prepared(ds, 'train', 'T')
    ids = np.asarray(src.ids)
    z = np.asarray(src.labels, dtype=float).reshape(-1) / c.pr.DATASETS[ds]['scale']
    parts = []
    for i, fold in enumerate(grouped_plan(ids)):
        tab = c.npz(c.verified(paths['oof', i], 'held.npz'))
        held = fold['outer_held']
        np.testing.assert_array_equal(tab['ids'], ids[held])
        parts.append(dict(tab, z=z[held]))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(set(out['ids'])) != len(ids) or len(out['ids']) != len(ids):
        raise ValueError('Expected exactly one OOF prediction per training clip')
    return out


def matrix(cell, tab, ctx):
    _, arm, ds = cell
    if arm != 'Scalar_L1':
        return sc.matrix(tab, ds, arm, ctx)
    # Keep the linear scores in both languages. Missing branches alias to
    # their feasible subcoalition just as in OnePass.
    x = np.column_stack([tab[r] for r in c.ROLES]).astype(float)
    code = tab['presence'].astype(int) @ np.array([1, 2])
    return np.take_along_axis(x, code[:, None] & np.arange(4), 1), code


def calibrate(cell, tab):
    _, arm, ds = cell
    name = recipe(cell)[1]
    if name != 'v3':
        return acl.calibrate(tab, ds, name, tab['z'])
    ctx = {} if arm == 'Scalar_L1' else sc.fit_context(tab, ds, arm)
    x, code = matrix(cell, tab, ctx)
    weights = sc.fit_mix(x, code, tab['z'], (0, 1, 2, 3), arm)
    return dict(preprocessing=ctx, weights=weights.tolist())


def predict(cell, tab, ctx):
    """Return calibrated heads, final prediction and per-clip mixture weights."""
    _, arm, ds = cell
    name = recipe(cell)[1]
    if name == 'v3':
        x, code = matrix(cell, tab, ctx['preprocessing'])
        w = np.asarray(ctx['weights'])[code]
        if arm.startswith('B1') and not (x == x[:, :1]).all():
            raise ValueError('B1 storage slots disagree')
        fused = (x * w).sum(1)
    else:
        out = acl.apply(tab, ds, ctx)
        if name == 'text':
            fused = out['text']
            x = fused[:, None]
            w = np.ones_like(x)
        else:
            params = ctx['two']
            raw, logits, ok = acl.extract(tab, ds, params['names'])
            k = params['kappa']
            x = (1-k)*raw + k*acl.medians(logits, params['temperatures'])
            x[~ok[:, 1]] = out['text'][~ok[:, 1], None]
            tav = params['tav_weight'] * ok[:, 1]
            w = np.column_stack([1-tav, tav])
            fused = out['two']
    return np.column_stack([x, fused]), w


def references(cell, split):
    bb, _ = recipe(cell)
    ds = cell[2]
    rows = [sc.archived(ds, split, seed) for seed in c.SEEDS]
    ids, z, presence = (rows[0][k] for k in ('ids', 'z', 'presence'))
    for row in rows[1:]:
        for key in ('ids', 'z', 'presence'):
            np.testing.assert_array_equal(row[key], rows[0][key])

    def aligned(tab):
        np.testing.assert_array_equal(tab['ids'], ids)
        np.testing.assert_array_equal(tab['seeds'], c.SEEDS)
        np.testing.assert_allclose(tab['z'], z, atol=1e-7)
        if 'presence' in tab:
            np.testing.assert_array_equal(tab['presence'], presence)
        return tab

    def acl_table(arm):
        root = c.ACL / bb / arm / ds / 'assess/0'
        return aligned(c.npz(c.verified(root, split + '.npz')))

    if bb == 'llama':
        v3 = acl_table('v3')
        refs = {'V3': v3['full'], 'Read-2': v3['two'], 'B1': acl_table('single')['single']}
    else:
        v3 = aligned(c.npz(c.ACL / 'reference' / ds / (split + '.npz')))
        frozen = np.stack([r['Static_Simplex'] for r in rows])
        np.testing.assert_allclose(v3['full'], frozen, atol=1e-9)
        refs = {'V3': frozen, 'Read-2': v3['two']}
        if ds in ('mosi', 'sims'):
            for arm in ('B1', 'B4'):
                root = c.P0 / arm / ds / 'assess/0'
                path = root / (split + '_results.npz')
                if split == 'test' and c.sha(path) != c.read(root/'fit.json')['results']:
                    raise ValueError(f'Invalid P0 result {path}')
                tab = aligned(c.npz(path))
                np.testing.assert_allclose(tab['reference'][:, :, -1], frozen)
                refs[arm] = tab['pred'][:, :, -1]
        if cell[1].endswith('_NoSSD'):
            for arm in ('OP_NoSSD', 'B1_NoSSD'):
                root = paths.OUTPUT / 'outputs_no_ssd_ablation' / arm / ds / 'assess/0'
                tab = aligned(c.npz(c.verified(root, split + '_results.npz')))
                np.testing.assert_allclose(tab['reference'][:, :, -1], frozen)
                refs[arm] = tab['pred'][:, :, -1]
    refs['T'] = acl_table('text')['text']
    for name, pred in refs.items():
        if pred.shape != (len(c.SEEDS), len(ids)) or not np.isfinite(pred).all():
            raise ValueError(f'Invalid {name} reference')
    return ids, z, presence, refs


def metrics(ds, ids, z, pred, weights, refs):
    scale = c.pr.DATASETS[ds]['scale']
    fused = pred[:, :, -1]
    np.testing.assert_allclose((weights * pred[:, :, :-1]).sum(-1), fused, atol=1e-12)
    errors = abs(pred - z[None, :, None]) * scale
    mae = errors[:, :, -1]
    q = (weights * errors[:, :, :-1]).sum(-1)
    mag = abs(abs(fused) - abs(z)) * scale
    sign = 2 * np.minimum(abs(fused), abs(z)) * (fused*z < 0) * scale
    np.testing.assert_allclose(mag + sign, mae, atol=1e-12)
    if (q < mae - 1e-10).any():
        raise ValueError('Negative cancellation')
    components = dict(Q=q, J=np.maximum(0, q-mae), M=mag, S=sign)
    other = {r: abs(p-z)*scale for r, p in refs.items()}
    # Pair seeds within each recipient, then resample complete source videos.
    diffs = {r: e-mae for r, e in other.items()}
    vectors = np.stack([v.mean(0) for v in (*diffs.values(), *components.values())], axis=1)
    lo, hi = sc.boot(ids, vectors)
    comparisons = {r: dict(mae=float(other[r].mean()), gain=float(d.mean()),
                           low=float(lo[j]), high=float(hi[j])) for j, (r, d) in enumerate(diffs.items())}
    diagnostics = {r: dict(estimate=float(x.mean()), low=float(lo[j]), high=float(hi[j]))
                   for j, (r, x) in enumerate(components.items(), start=len(diffs))}
    scores = [evaluation.scores(ds, z, p)['native_metrics'] for p in fused]
    acc, f1 = ('Non0_acc_2', 'Non0_F1_score') if scale == 3 else ('Mult_acc_2', 'F1_score')
    return dict(n=len(ids), mae=float(mae.mean()), mae_by_seed=mae.mean(1).tolist(),
                columns_mae=errors.mean((0, 1)).tolist(), comparisons=comparisons,
                diagnostics=diagnostics, Acc2=float(np.mean([s[acc] for s in scores])),
                F1=float(np.mean([s[f1] for s in scores])))
