"""Commit the readout and validation before opening test features."""
import math
import numpy as np
import torch

from acl_p0 import train as at
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3 import training as tr, data as dat
from comor_v2.stage3_v3 import model as base
from no_ssd_ablation.assess import donor_plan, swap_stats, lock_json
from . import common as c, fit, models, scoring
from .common import pr, ROLES


def evaluate(cell, split, dest, tables, ctx):
    ds = cell[2]
    ids, z, presence, refs = scoring.references(cell, split)
    labels = at.source(ds, 'text', split)
    np.testing.assert_array_equal(ids, labels.ids)
    np.testing.assert_allclose(z, np.asarray(labels.labels).reshape(-1)/pr.DATASETS[ds]['scale'], atol=1e-7)
    for tab in tables:
        np.testing.assert_array_equal(tab['ids'], ids)
        if 'presence' in tab:
            np.testing.assert_array_equal(tab['presence'], presence)
    pred, weights = map(np.stack, zip(*(scoring.predict(cell, tab, ctx) for tab in tables)))
    result = scoring.metrics(ds, ids, z, pred, weights, refs)
    path = dest / (split + '_results.npz')
    arrays = dict(pred=pred, weights=weights, ids=ids, z=z, presence=presence,
                  seeds=np.asarray(c.SEEDS), **{'ref_'+k: v for k, v in refs.items()})
    if split == 'valid' and (dest / 'valid.json').exists():
        if c.sha(path) != c.read(dest / 'valid.json')['predictions']:
            raise ValueError('Changed locked validation predictions')
        old = c.npz(path)
        for name, value in arrays.items():
            np.testing.assert_array_equal(old[name], value)
    else:
        dat.save_npz(path, **arrays)
    result['predictions'] = c.sha(path)
    return result


@torch.inference_mode()
def perturb(m, source, stats, tok, cell, device, seed, ctx, path):
    _, arm, ds = cell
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
        out[mode] = scoring.predict(cell, tab, ctx)[0] * pr.DATASETS[ds]['scale']
    metrics = swap_metrics(arm, out, old['y'])
    dat.save_npz(path, ids=old['ids'], ix=ix, donor=donor, y=old['y'], donor_sha256=digest, **out)
    return metrics


def swap_metrics(arm, out, y):
    if arm != 'C3':
        return swap_stats(out, y)
    # C3 intentionally opens both banks to TA and TV.
    clean = out['clean']
    ref = abs(clean - y[:, None])
    result = {}
    for mode in ('A', 'V', 'AV'):
        shift = abs(out[mode] - clean)
        if shift[:, 0].max() != 0:
            raise ValueError('Sensor leakage into the clean C3 text path')
        result[mode] = dict(delta_mae=(abs(out[mode]-y[:, None])-ref).mean(0).tolist(),
                            shift=shift.mean(0).tolist(), max_shift=shift.max(0).tolist())
    return result


def run(cell, device, deadline=math.inf):
    c.check_base()
    _, arm, ds = cell
    name = models.recipe(cell)[1]
    dest = c.folder(cell + c.ASSESS)
    if (dest/'fit.json').is_file():
        raise ValueError(f'Already assessed {cell}')
    dest.mkdir(exist_ok=True, parents=True)
    paths, records, sources = {}, {}, {}
    for k in c.fits(cell):
        paths[k], records[k] = c.receipt(cell+k)
        sources['%s/%s' % k] = c.sha(paths[k]/'fit.json')
    code = {f: c.sha(pr.PROJECT / (f + '.py')) for f in
            ('acl_revision_exp/assess', 'acl_revision_exp/scoring', 'p0v3/scoring',
             'no_ssd_ablation/assess', 'acl_p0/assess')}
    oof = scoring.oof(ds, paths)
    ctx = scoring.calibrate(cell, oof)
    lock_json(dest/'readout.json', dict(context=ctx, sources=sources, code=code))
    tables = [c.npz(paths[k]/'valid.npz') for k in c.DEPLOY]
    valid = evaluate(cell, 'valid', dest, tables, ctx)
    lock_json(dest/'valid.json', valid)
    print(cell, 'valid', valid['mae'], flush=True)
    fit.check_time(deadline)
    src = at.source(ds, name, 'test')
    if set(src.ids).intersection(set(oof['ids']) | set(tables[0]['ids'])):
        raise ValueError('Test clip overlap')
    tok = models.tokenizer(cell)
    m = models.build(cell, tok, device).eval()
    swaps, tables = {}, []
    for k in c.DEPLOY:
        fit.check_time(deadline)
        seed = k[1]
        tr._seed(seed)
        cp = tr._load(c.verified(paths[k], 'checkpoint.pt'))
        if cp['identity'] != records[k]['identity']:
            raise ValueError(f'Checkpoint identity mismatch {paths[k]}')
        tr._restore(m, cp['weights'])
        loader = fit.loader(cell, tok, cp['statistics'], src, seed)
        tab = at.predict(m, name, loader)
        dat.save_npz(dest / f'test_{seed}.npz', **tab)
        tables.append(tab)
        if arm in ('C3', 'NoRefresh', 'Scalar_L1'):
            swaps[str(seed)] = perturb(m, src, cp['statistics'], tok, cell, device, seed,
                                       ctx, dest/f'swap_{seed}.npz')
        del cp
    test = evaluate(cell, 'test', dest, tables, ctx)
    files = [dest/'readout.json', dest/'valid.json', *dest.glob('*.npz')]
    epochs = [records[k]['k_t'] for k in c.PILOTS if k in records]
    params = {r['trainable'] for r in records.values()}
    if len(params) != 1:
        raise ValueError('Parameter counts disagree across fits')
    c.save(dest/'fit.json', dict(cell=list(cell), sources=sources, valid=valid, test=test,
           swaps=swaps, code=code, trainable=params.pop(), selected=epochs, at_cap=epochs.count(c.TEXT_CAP),
           bootstrap=dict(draws=5000, seed=20261213, confidence=.95, cluster='source video'),
           sha256={p.name: c.sha(p) for p in files}))
    print(cell, 'test', test['mae'], flush=True)
