"""OOF-only calibration, validation lock, paired evaluation and donor interventions."""
import onepass_paths as paths
import numpy as np
import torch

from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3 import training as tr, data as dat
from comor_v2.stage3_v3 import prepared, training as train, model as base
from p0v3 import scoring as sc
from .common import (pr, PKG, ROOT, P0, ARMS, DATA, FITS, SEEDS, ROLES, read, save, sha, npz,
                     verified, test_source, check_base, folder, identity, checkpoint)
from .fit import loader, build


# 'V3' would load the frozen SSD temperatures. Both arms need new OOF fits.
SCORER = {'OP_NoSSD': 'OP_NoSSD', 'B1_NoSSD': 'B1'}


def calibrate(tab, ds, arm):
    name = SCORER[arm]
    ctx = sc.fit_context(tab, ds, name)
    x, code = sc.matrix(tab, ds, name, ctx)
    return ctx, sc.fit_mix(x, code, tab['z'], (0, 1, 2, 3), name)


def predict(tab, ds, ctx, weights, arm):
    x, code = sc.matrix(tab, ds, SCORER[arm], ctx)
    if arm == 'B1_NoSSD' and not np.all(x == x[:, :1]):
        raise ValueError('B1 storage slots disagree')
    return np.column_stack([x, (x * weights[code]).sum(1)])


def references(ds, split):
    refs = [sc.archived(ds, split, seed) for seed in SEEDS]
    ids, z, presence = (refs[0][k] for k in ('ids', 'z', 'presence'))
    for r in refs[1:]:
        assert np.array_equal(r['ids'], ids) and np.array_equal(r['presence'], presence)
        assert np.array_equal(r['z'], z)
    original = np.stack([np.column_stack([r[k] for k in (*ROLES, 'Static_Simplex')])
                         for r in refs])
    baselines = {'V3': original[:, :, -1]}
    for name in ('B1', 'B4', 'T'):
        if name == 'T':
            root = paths.OUTPUT / 'outputs_acl_p0' / 'qwen' / 'text' / ds / 'assess' / '0'
            tab = npz(verified(root, split + '.npz'))
            pred = tab['text']
        else:
            root = P0 / name / ds / 'assess' / '0'
            path = root / (split + '_results.npz')
            if split == 'test' and sha(path) != read(root / 'fit.json')['results']:
                raise ValueError(f'Invalid P0 receipt {path}')
            tab = npz(path)
            assert np.array_equal(tab['presence'], presence)
            assert np.allclose(tab['reference'], original)
            pred = tab['pred'][:, :, -1]
        assert np.array_equal(tab['ids'], ids) and np.array_equal(tab['seeds'], SEEDS)
        assert np.allclose(tab['z'], z) and pred.shape == (len(SEEDS), len(ids))
        baselines[name] = pred
    return ids, z, presence, original, baselines


def evaluate(arm, ds, split, dest, tables, ctx, weights):
    ids, z, presence, original, baselines = references(ds, split)
    labels = prepared(ds, split, 'T') if split == 'valid' else test_source(ds, 'T')
    scale = pr.DATASETS[ds]['scale']
    assert np.array_equal(ids, labels.ids) and np.allclose(z, np.asarray(labels.labels).reshape(-1)/scale)
    for tab in tables.values():
        assert np.array_equal(tab['ids'], ids) and np.array_equal(tab['presence'], presence)
    pred = np.stack([predict(tables[s], ds, ctx, weights, arm) for s in SEEDS])
    dat.save_npz(dest / (split + '_results.npz'), pred=pred, reference=original, ids=ids,
                 z=z, presence=presence, seeds=np.asarray(SEEDS))
    err = abs(pred - z[None, :, None]) * scale
    fused = err[:, :, -1]
    # Pair seeds before resampling source videos. Positive means lower MAE for the No-SSD arm.
    other = np.stack([abs(p - z) * scale for p in baselines.values()], axis=-1)
    delta = (other - fused[:, :, None]).mean(0)
    lo, hi = sc.boot(ids, delta)
    comparisons = {name: dict(mae=float(other[:, :, j].mean()), gain=float(delta[:, j].mean()),
                              low=float(lo[j]), high=float(hi[j]))
                   for j, name in enumerate(baselines)}
    return dict(n=len(ids), mae=float(fused.mean()), mae_by_seed=fused.mean(1).tolist(),
                columns_mae=err.mean((0, 1)).tolist(), comparisons=comparisons)


def donor_plan(ds, seed, ids):
    path = paths.REPORTS / 'comor_v3_check_20261213' / f'{ds}_{seed}.npz'
    old = npz(path)
    ix, donor = old['ix'], old['donor']
    assert old['ds'].item() == ds and old['seed'].item() == seed
    assert np.array_equal(np.asarray(ids)[ix], old['ids'])
    ref = sc.archived(ds, 'test', seed)
    assert np.array_equal(ref['ids'], ids)
    assert np.array_equal(np.sort(ix), np.flatnonzero(ref['presence'].all(1)))
    assert np.allclose(old['y'], ref['z'][ix] * pr.DATASETS[ds]['scale'], atol=1e-6)
    assert np.array_equal(np.sort(donor), np.arange(len(ix)))
    groups = sc.rr._groups(old['ids'])
    assert (groups[donor] != groups).all()
    return old, sha(path)


def swap_stats(out, y):
    clean = out['clean']
    ref = abs(clean - y[:, None])
    metrics = {}
    for mode in ('A', 'V', 'AV'):
        shift = abs(out[mode] - clean)
        for j, role in enumerate(ROLES):
            included = bool(set(mode).intersection(role))
            if not (shift[:, j].mean() > 0 if included else shift[:, j].max() == 0):
                raise ValueError(f'{mode} swap violates {role} sensitivity or isolation')
        metrics[mode] = dict(delta_mae=(abs(out[mode]-y[:, None])-ref).mean(0).tolist(),
                             shift=shift.mean(0).tolist(), max_shift=shift.max(0).tolist())
    return metrics


@torch.inference_mode()
def perturb(m, source, stats, tok, ds, device, seed, ctx, weights, path):
    old, digest = donor_plan(ds, seed, source.ids)
    ix, donor = old['ix'], old['donor']
    data = PreparedDataset(source, stats, ix, labels=False)
    collate = base.make_collator(tok, pr.DATASETS[ds]['profile'])
    order = np.argsort([len(data[i]['raw_text']) for i in range(len(data))], kind='stable')
    out = {}
    for mode in ('clean', 'A', 'V', 'AV'):
        blocks = []
        for start in range(0, len(order), 16):
            rows = []
            for i in order[start:start+16]:
                row = data[i]
                if mode != 'clean':
                    other = data[int(donor[i])]
                    row['quality'] = row['quality'].clone()
                    for j, name in enumerate(('audio', 'vision')):
                        if 'AV'[j] in mode:
                            for field in (name, name + '_lengths'):
                                row[field] = other[field]
                            row['quality'][j] = other['quality'][j]
                rows.append(row)
            h = m(tr._on_device(collate(rows), device))
            assert h['presence'].all()
            blocks.append(torch.stack([torch.cat((h[k]['score'][:, None], h[k]['logits']), 1)
                                       for k in ROLES], 1).float().cpu().numpy())
        h = np.concatenate(blocks)[np.argsort(order)]
        tab = dict(presence=np.ones((len(ix), 2), bool), quality=np.ones((len(ix), 2)))
        for i, role in enumerate(ROLES):
            tab[role], tab['logits_' + role] = h[:, i, 0], h[:, i, 1:]
        out[mode] = predict(tab, ds, ctx, weights, 'OP_NoSSD') * pr.DATASETS[ds]['scale']
    metrics = swap_stats(out, old['y'])
    dat.save_npz(path, ids=old['ids'], ix=ix, donor=donor, y=old['y'], donor_sha256=digest, **out)
    return metrics


def lock_json(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f'Assessment changed since validation lock {path}')
    else:
        save(path, payload)


def run(arm, ds, device):
    check_base()
    dest = folder((arm, ds, 'assess', 0))
    sources = {}
    for kind, i in FITS:
        key = arm, ds, kind, i
        receipt = folder(key) / 'fit.json'
        if read(receipt)['identity'] != identity(key):
            raise ValueError(f'Fit mismatch {key}')
        sources[f'{kind}/{i}'] = sha(receipt)
    ctx, weights = calibrate(sc.oof(ROOT / arm, ds), ds, arm)
    code = dict(assess=sha(PKG / 'assess.py'), scoring=sha(pr.PROJECT / 'p0v3/scoring.py'))
    lock_json(dest / 'readout.json', dict(preprocessing=ctx, weights=weights.tolist(),
              source=sources, code=code))
    tables = {s: npz(verified(folder((arm, ds, 'deploy', s)), 'valid.npz')) for s in SEEDS}
    valid = evaluate(arm, ds, 'valid', dest, tables, ctx, weights)
    lock_json(dest / 'valid.json', valid)
    print(arm, ds, 'valid', valid['mae'], flush=True)

    source = test_source(ds, 'G')
    tok = base.load_tokenizer(base.BACKBONE)
    m = build(arm, ds, device).eval()
    swaps, test = {}, {}
    for seed in SEEDS:
        tr._seed(seed)
        cp = checkpoint((arm, ds, 'deploy', seed))
        tr._restore(m, cp['weights'])
        test[seed] = train.predict_rows(m, loader(tok, ds, cp['statistics'], source, seed))
        dat.save_npz(dest / f'test_{seed}.npz', **test[seed])
        if arm == 'OP_NoSSD':
            swaps[seed] = perturb(m, source, cp['statistics'], tok, ds, device, seed,
                              ctx, weights, dest / f'swap_{seed}.npz')
    metrics = evaluate(arm, ds, 'test', dest, test, ctx, weights)
    files = [dest / 'readout.json', dest / 'valid.json', *dest.glob('*.npz')]
    save(dest / 'fit.json', dict(arm=arm, ds=ds, source=sources, valid=valid, test=metrics,
         swaps=swaps, code=code, sha256={p.name: sha(p) for p in files}))
    print(arm, ds, 'test', metrics['mae'], flush=True)


def contrasts(ids, errors):
    """Input arrays are native absolute errors [seed, clip], all in identical order."""
    op, b1 = errors['V3'], errors['B1']
    op0, b10 = errors['OP_NoSSD'], errors['B1_NoSSD']
    gap, gap0 = b1 - op, b10 - op0
    terms = {
        'OP_SSD - OP_NoSSD': op - op0,
        'B1_SSD - B1_NoSSD': b1 - b10,
        'B1_SSD - OP_SSD': gap,
        'B1_NoSSD - OP_NoSSD': gap0,
        'Delta_SSD': gap - gap0,
        'T - OP_NoSSD': errors['T'] - op0,
    }
    values = np.stack(list(terms.values()), axis=-1)
    assert values.shape == (len(SEEDS), len(ids), 6) and np.isfinite(values).all()
    paired = values.mean(axis=0)
    low, high = sc.boot(ids, paired)
    return {name: dict(estimate=float(paired[:, j].mean()), low=float(low[j]),
                       high=float(high[j]), by_seed=values[:, :, j].mean(1).tolist())
            for j, name in enumerate(terms)}


def interaction(ds):
    """Reconstruct both factorial tables from locked predictions without refitting."""
    if ds not in DATA:
        raise ValueError(ds)
    dest = ROOT / f'interaction_{ds}.json'
    paths = {arm: folder((arm, ds, 'assess', 0)) for arm in ARMS}
    sources = {arm: sha(path / 'fit.json') for arm, path in paths.items()}
    if dest.exists():
        if read(dest)['source'] != sources:
            raise ValueError(f'Stale interaction {ds}')
        return
    result = dict(dataset=ds, source=sources, seeds=list(SEEDS), draws=5000,
                  cluster='source video', confidence=.95, bootstrap_seed=20261213)
    for split in ('valid', 'test'):
        ids, z, presence, original, preds = references(ds, split)
        for arm, path in paths.items():
            tab = npz(verified(path, split + '_results.npz'))
            for name, expected in [('ids', ids), ('z', z), ('presence', presence),
                                   ('reference', original), ('seeds', SEEDS)]:
                if not np.array_equal(tab[name], expected):
                    raise ValueError(f'Unpaired {ds} {arm} {split} {name}')
            preds[arm] = tab['pred'][:, :, -1]
            assert preds[arm].shape == (len(SEEDS), len(ids))
        errors = {k: abs(p - z) * pr.DATASETS[ds]['scale'] for k, p in preds.items()}
        result[split] = dict(n=len(ids), mae={k: float(v.mean()) for k, v in errors.items()},
                             contrasts=contrasts(ids, errors))
    save(dest, result)
