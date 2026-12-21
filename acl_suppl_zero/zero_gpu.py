"""CPU-only, frozen prediction analyses. Run from the project root with -B."""
from collections import defaultdict
import csv
import os

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
from acl_p0 import assess
from . import OUT, swaps
from .common import (ACL, CHECKED, DIRECT, DS, NO, P0, ROLES, SEEDS, SMALL, TEST, V3,
                     align, artifact, claim, donor, export, npz, protocol_check, read,
                     readout, receipt, require, save, sc, scale, sha, source, table, verify, write)


def oof(root, ds):
    """Reassemble exactly five outer held sets, in fold order, including labels."""
    train = source(ds, 'train')
    ids = np.asarray(train.ids)
    parts = []
    for i, fold in enumerate(sc.grouped_plan(ids)):
        held = fold['outer_held']
        tab = npz(artifact(root / 'oof' / str(i), 'held.npz'))
        align(tab, ids[held])
        parts.append(dict(tab, z=np.asarray(train.labels[held], float)/scale(ds)))
    out = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    require(len(out['ids']) == len(ids) and set(out['ids']) == set(ids), root)
    return out


def fit(tab, ds, ctx=None):
    # The special name V3 in fit_context would silently reuse archived OOF calibration.
    if ctx is None:
        ctx = sc.fit_context(tab, ds, 'fresh')
    scores, codes = sc.matrix(tab, ds, 'fresh', ctx)
    weights = sc.fit_mix(scores, codes, tab['z'], range(4), 'fresh')
    return dict(ctx, static_simplex=weights.tolist())


def predict(tab, ds, ctx):
    scores, codes = sc.matrix(tab, ds, 'fresh', ctx)
    w = np.asarray(ctx['static_simplex'])[codes]
    return np.column_stack((scores, (scores*w).sum(1)))


def paired(ds, ids, z, pred, reference):
    require(pred.shape == reference.shape == (len(SEEDS), len(ids)), 'Paired shape')
    error, base = (abs(p-z)*scale(ds) for p in (pred, reference))
    diff = (error-base).mean(0)
    require(np.isfinite(diff).all(), 'Nonfinite paired errors')
    lo, hi = sc.boot(ids, diff)[:, 0]
    by_seed = error.mean(1)
    return dict(n=len(ids), mae=by_seed.mean(), seed_sd=by_seed.std(ddof=1),
                onepass_mae=base.mean(), onepass_sd=base.mean(1).std(ddof=1),
                delta_mae=diff.mean(), low=lo, high=hi,
                **{f'mae_{s}': x for s, x in zip(SEEDS, by_seed)})


def deploy(ds, split):
    src = source(ds, split)
    ids, z = np.asarray(src.ids), np.asarray(src.labels, float)/scale(ds)
    tabs, refs = [], []
    for s in SEEDS:
        if split == 'valid':
            root = V3 / ds
            path = artifact(root / 'deploy' / str(s), 'valid.npz')
        else:
            root = TEST / ds
            path = verify(root / 'deploy' / str(s) / 'test.npz')
        raw = align(npz(path), ids)
        ref = align(npz(verify(root / 'readouts' / f'{split}_{s}.npz')), ids, z, raw['presence'])
        if tabs:
            np.testing.assert_array_equal(raw['presence'], tabs[0]['presence'])
        np.testing.assert_allclose(ref['R_CU'], ref['Static_Simplex'], atol=1e-12, rtol=0)
        tabs.append(dict(raw, z=z))
        refs.append(np.column_stack([ref[r] for r in (*ROLES, 'Static_Simplex')]))
    return tabs, np.stack(refs)


def calibration(ds, rows, fits):
    train = oof(V3 / ds, ds)
    ctx = fit(train, ds)
    frozen = read(verify(V3 / ds / 'readouts/fits.json'))['preprocessing']
    for k, v in ctx.items():
        np.testing.assert_allclose(v, frozen[k], atol=1e-8, rtol=0)
    endpoints = [fit(train, ds, dict(temperatures=ctx['temperatures'], kappa=k)) for k in (0, 1)]
    valid, vrefs = deploy(ds, 'valid')
    valfits = [fit(tab, ds) for tab in valid]
    fits[ds] = dict(oof=ctx, fixed=endpoints, validation=dict(zip(map(str, SEEDS), valfits)))
    test, refs = deploy(ds, 'test')
    ids, z, pres = (test[0][k] for k in ('ids', 'z', 'presence'))
    require(not set(ids).intersection(train['ids']) and not set(ids).intersection(valid[0]['ids'])
            and not set(train['ids']).intersection(valid[0]['ids']), ds)
    for tabs, archive in [(test, refs), (valid, vrefs)]:
        np.testing.assert_allclose([predict(t, ds, ctx) for t in tabs], archive, atol=1e-8, rtol=0)
    if ds.startswith('sims'):
        # Qwen's restricted two-output reference export has no upstream file receipt.
        pair = assess.calibrate(train, ds, 'pair', train['z'])
        saved = align(npz(verify(ACL/'reference'/ds/'test.npz')), ids, z, seeds=True)
        np.testing.assert_allclose([assess.apply(t, ds, pair)['two'] for t in test],
                                   saved['two'], atol=1e-9, rtol=0)
    def evaluate(contexts):
        pred = np.stack([predict(t, ds, c)[:, -1] for t, c in zip(test, contexts)])
        return paired(ds, ids, z, pred, refs[:, :, -1])
    rows['val_vs_oof'].append(dict(dataset=ds, n_valid=len(valid[0]['ids']), n_oof=len(train['ids']),
                                   **evaluate(valfits), oof_kappa=ctx['kappa'],
                                   **{f'kappa_{s}': c['kappa'] for s, c in zip(SEEDS, valfits)}))
    for c in endpoints:
        rows['kappa_ablation'].append(dict(dataset=ds, kappa=c['kappa'], **evaluate([c]*len(SEEDS))))
    return ids, z, pres, refs, train, valid, vrefs, ctx


def check_subsets(ds, train, ctx, splits, archive, rows):
    x, code = sc.matrix(train, ds, 'fresh', ctx)
    weights = np.stack([sc.fit_mix(x, code, train['z'], s, 'fresh') for s in sc.SUBSETS])
    for split, (raw, refs) in splits.items():
        ids, z, p = (raw[k] for k in ('ids', 'z', 'presence'))
        strata = p[:, 0].astype(int)+2*p[:, 1].astype(int)
        pred = (weights[:, strata]*refs[:, None, :, :4]).sum(-1)
        np.testing.assert_allclose(pred[:, -1], refs[:, :, -1], atol=1e-8, rtol=0)
        errors = abs(pred-z)*scale(ds)
        for group, mask in [('all', np.ones(len(z), bool)), ('complete', p.all(1))]:
            e = errors[:, :, mask]
            delta = (e-e[:, [-1]]).mean(0).T
            low, high = sc.boot(ids[mask], delta)
            for j, sub in enumerate(sc.SUBSETS):
                name = '+'.join(ROLES[i] for i in sub)
                r = archive.pop((ds, split, group, name))
                values = [e[:, j].mean(), delta[:, j].mean(), low[j], high[j], *e[:, j].mean(1)]
                keys = ['mae', 'gain_full', 'lo', 'hi', *(f'MAE_{s}' for s in SEEDS)]
                require(int(r['n']) == mask.sum(), name)
                np.testing.assert_allclose([float(r[k]) for k in keys], values, atol=1e-8, rtol=0)
                omitted = next((role for i, role in enumerate(ROLES) if i not in sub), '') if len(sub)==3 else ''
                rows.append(dict(r, removed=omitted))


def interventions(ds, ids, z, pres, refs, ctx, rows, stale):
    controls = {}
    if ds in SMALL:
        for model, root in [('OnePass-Direct', DIRECT/ds), ('OP_NoSSD', NO/'OP_NoSSD'/ds)]:
            dest = root / 'assess/0'
            if model == 'OnePass-Direct':
                # Use only assessment artifacts. The current fold 4 is not its ancestor.
                lock = read(artifact(dest, 'readout.json'))
                require(lock['source'] == receipt(dest)['source'], dest)
                for key, expected in lock['source'].items():
                    path = root / key / 'fit.json'
                    actual = sha(verify(path))
                    if expected != actual:
                        require(key == 'oof/4', path)
                        stale[ds] = dict(source=key, recorded=expected, current=actual)
            else:
                lock = readout(root)
            controls[model] = dest, lock['weights'][3]
    for i, seed in enumerate(SEEDS):
        primary, digest = donor(ds, seed, ids, z, pres)
        second, _ = donor(ds, seed, ids, z, pres, True)
        require(not np.array_equal(primary['donor'], second['donor']), ds)
        for plan in (primary, second):
            np.testing.assert_array_equal(plan['roles'], [*ROLES, 'R_CU'])
            np.testing.assert_allclose(plan['archived'], refs[i, plan['ix']]*scale(ds), atol=1e-12, rtol=0)
        np.testing.assert_allclose(primary['weights'], ctx['static_simplex'][3], atol=1e-8, rtol=0)
        def append(model, out, weights, repeat=None):
            detail, prop = swaps.audit(out, weights, ds, seed, model, repeat)
            rows['swaps_4ds'].extend(detail)
            rows['prop2_all'].append(prop)
        append('OnePass', primary, primary['weights'], second['AV'])
        for model, (dest, w) in controls.items():
            out = npz(artifact(dest, f'swap_{seed}.npz'))
            require(out['donor_sha256'].item() == digest, dest)
            for k in ('ids', 'ix', 'donor', 'y'):
                np.testing.assert_array_equal(out[k], primary[k])
            append(model, out, w)


def qj(x, y, w):
    residual = x-y[None, :, None]
    q = (abs(residual)*w).sum(-1)
    loss = abs((residual*w).sum(-1))
    return q, q-loss, loss


def cancellation(ds, ids, z, pres, refs, ctx, rows):
    codes = pres[:, 0].astype(int) + 2*pres[:, 1].astype(int)
    for arm in ('B3', 'B4'):
        root = P0/arm/ds
        tab = align(npz(artifact(root/'assess/0', 'test_results.npz')), ids, z, pres, True)
        np.testing.assert_allclose(tab['reference'], refs, atol=1e-12, rtol=0)
        for rule in ('own', 'uniform'):
            def terms(pred, weights):
                w = np.asarray(weights)[codes] if rule == 'own' else np.full(4, .25)
                if rule == 'own':
                    np.testing.assert_allclose((pred[:, :, :4]*w).sum(-1), pred[:, :, 4], atol=1e-12, rtol=0)
                return qj(pred[:, :, :4], z, w)
            q, j, loss = terms(tab['pred'], readout(root)['weights'])
            qo, jo, lo = terms(refs, ctx['static_simplex'])
            diffs = np.stack([q-qo, jo-j, loss-lo], axis=-1).mean(0)*scale(ds)
            np.testing.assert_allclose(diffs[:, :2].sum(1), diffs[:, 2], atol=1e-12)
            low, high = sc.boot(ids, diffs)
            r = dict(dataset=ds, control=arm, weights=rule)
            for i, term in enumerate(('Delta_Q', 'Delta_J', 'Total')):
                r.update({term: diffs[:, i].mean(), term+'_low': low[i], term+'_high': high[i]})
            rows.append(r)


def acl_test(root, ids, z):
    return align(npz(artifact(root/'assess/0', 'test.npz')), ids, z, seeds=True)


def train_predictions(root, ds, arm):
    tab, meta = oof(root, ds), readout(root)
    if arm in ('single', 'text'):
        preds = assess.apply(tab, ds, meta['context'])[arm]
    else:
        scores, code = sc.matrix(tab, ds, 'B1', meta['preprocessing'])
        np.testing.assert_allclose(scores, np.repeat(scores[:, :1], 4, axis=1), atol=1e-12)
        preds = (scores*np.asarray(meta['weights'])[code]).sum(1)
    return tab['ids'], tab['z'], preds


def text_weight(text, joint, z):
    return sc.rr._fit_kappa(joint[:, None], text[:, None], z, np.ones((len(z), 1), bool))


def systems(bb, ds, ids, z, rows):
    root = ACL/bb
    text = acl_test(root/'text'/ds, ids, z)['text']
    if bb == 'qwen':
        ref = align(npz(verify(ACL/'reference'/ds/'test.npz')), ids, z, seeds=True)
    else:
        ref = acl_test(root/'v3'/ds, ids, z)
    systems = {'Text': text, 'Read-2': ref['two'], 'OnePass': ref['full']}
    if ds in SMALL:
        systems['Train-2'] = acl_test(root/'pair'/ds, ids, z)['two']
        train_ids, labels, t = train_predictions(root/'text'/ds, ds, 'text')
        arms = [('B1', P0/'B1'/ds), ('B1_NoSSD', NO/'B1_NoSSD'/ds)] if bb=='qwen' else [
            ('single', root/'single'/ds)]
        for arm, path in arms:
            other_ids, targets, b = train_predictions(path, ds, arm)
            np.testing.assert_array_equal(train_ids, other_ids)
            np.testing.assert_array_equal(labels, targets)
            w = text_weight(t, b, labels)
            if arm == 'single':
                single = acl_test(path, ids, z)['single']
            else:
                tab = align(npz(artifact(path/'assess/0', 'test_results.npz')), ids, z, seeds=True)
                single = tab['pred'][:, :, -1]
                np.testing.assert_allclose(tab['reference'][:, :, -1], ref['full'], atol=1e-9, rtol=0)
            if arm != 'B1_NoSSD':
                systems['Single'] = single
            row = dict(backbone=bb, dataset=ds, joint='B1' if arm=='single' else arm,
                       w_text=w, w_joint=1-w, n_oof=len(labels), oof_mae=abs(w*t+(1-w)*b-labels).mean()*scale(ds),
                       **paired(ds, ids, z, w*text+(1-w)*single, ref['full']))
            rows.append(row)
    return systems


def binary(z, pred, inclusive):
    threshold = np.greater_equal if inclusive else np.greater
    y, p = threshold(z, 0), threshold(pred, 0)
    scores, support = [], []
    for label in (False, True):
        true, guessed = y == label, p == label
        scores.append(2*(true & guessed).sum(1)/np.maximum(1, true.sum()+guessed.sum(1)))
        support.append(true.mean())
    return dict(Acc2=(p==y).mean(1)*100, weighted_F1=np.dot(support, scores)*100,
                macro_F1=np.mean(scores, axis=0)*100)


def thresholds(bb, ds, z, systems, rows):
    for name, pred in systems.items():
        for inclusive in (False, True):
            result = dict(backbone=bb, dataset=ds, model=name, convention='CICA >=0' if inclusive else 'draft >0')
            for k, v in binary(z, pred, inclusive).items():
                result[k], result[k+'_sd'] = v.mean(), v.std(ddof=1)
            for group, mask in [('all', np.ones(len(z), bool)), ('neutral', z==0), ('nonneutral', z!=0)]:
                result[group+'_n'] = int(mask.sum())
                if mask.any():
                    mae = abs(pred[:, mask]-z[mask]).mean(1)
                    result[group+'_mae'], result[group+'_sd'] = mae.mean(), mae.std(ddof=1)
            rows.append(result)


def editions(v2, rows):
    old, new = (source(ds, 'test') for ds in ('sims', 'simsv2'))
    index = {k: i for i, k in enumerate(new.ids)}
    ix = [index[k] for k in old.ids]
    identical = sum(old.raw_text[i] == new.raw_text[j] for i, j in enumerate(ix))
    a, b = old.labels.astype(float), new.labels[ix].astype(float)
    audit = dict(shared_ids=len(ix), identical_transcripts=identical, changed_targets=int((a!=b).sum()),
                 flips_draft=int(((a>0)!=(b>0)).sum()), flips_cica=int(((a>=0)!=(b>=0)).sum()),
                 opposite_nonzero_signs=int((a*b<0).sum()), mean_abs_delta_y=float(abs(a-b).mean()))
    ids, z = np.asarray(new.ids), new.labels.astype(float)
    train = {s.partition('$_$')[0] for s in source('simsv2', 'train').ids}
    seen = np.array([s.partition('$_$')[0] in train for s in ids])
    original = np.isin(ids, old.ids)
    require(seen[original].all(), 'Unexpected unseen original source')
    for name, mask, n in [('Original', original, 457), ('New seen', ~original & seen, 387),
                          ('Unseen sources', ~seen, 190), ('All', np.ones(len(ids), bool), 1034)]:
        require(mask.sum() == n, name)
        for model in ('Text', 'Read-2'):
            rows.append(dict(partition=name, model=model, groups=len(set(sc.rr._groups(ids[mask]))),
                             **paired('simsv2', ids[mask], z[mask], v2[model][:, mask], v2['OnePass'][:, mask])))
    return audit


def csv_rows(path):
    with verify(path).open(newline='') as f:
        return list(csv.DictReader(f))


def nossd():
    """Check every reported cell against the fit summaries and interaction receipts."""
    rows = []
    for name, count in [('metrics', 8), ('comparisons', 32), ('interactions', 24)]:
        group = csv_rows(NO/(name+'.csv'))
        require(len(group)==count, name)
        for row in group:
            ds, split = row['dataset'], row['split']
            require(ds in SMALL and split in ('valid', 'test'), row)
            if name == 'interactions':
                meta = read(verify(NO/f'interaction_{ds}.json'))
                for arm, digest in meta['source'].items():
                    verify(NO/arm/ds/'assess/0/fit.json', digest)
                r = meta[split]
                contrast = r['contrasts'][row['contrast']]
                vals = dict(n=r['n'], **{k: contrast[k] for k in ('estimate', 'low', 'high')})
                seeds = contrast['by_seed']
            else:
                root = NO/row['arm']/ds/'assess/0'
                r = receipt(root)[split]
                if name == 'comparisons':
                    vals, seeds = r['comparisons'][row['baseline']], None
                else:
                    preds = npz(artifact(root, split+'_results.npz'))
                    np.testing.assert_array_equal(preds['seeds'], SEEDS)
                    errors = abs(preds['pred']-preds['z'][None, :, None])*scale(ds)
                    seeds = errors[:, :, -1].mean(1)
                    vals = dict(n=len(preds['ids']), mae=seeds.mean(), sd=seeds.std(ddof=1))
                    vals.update({role: errors[:, :, j].mean() for j, role in enumerate(ROLES) if row[role]})
            if seeds is not None:
                vals.update({f'seed_{s}': v for s, v in zip(SEEDS, seeds)})
            for key, v in vals.items():
                np.testing.assert_allclose(float(row[key]), v, atol=1e-12, rtol=0)
            rows.append(dict(section=name, **row))
    return rows


def report(rows, audit, stale):
    sections = ['# ACL supplement — frozen test predictions',
                'Native MAE, sample SD across seeds 1111, 2222 and 3333. Differences use paired '
                'per-clip errors averaged over seeds before 5,000 source-video bootstrap draws '
                '(seed 20261213, percentile 95% intervals). Unless stated otherwise, delta is row minus OnePass.',
                '## Swaps and Proposition 2',
                'A, V, AV and AV2 show mean fused MAE changes from clean. AV2 has no matched single swaps. '
                'Maxima cover all clips and seeds. Per-head shifts are in swaps_4ds.csv.',
                swaps.summarize(rows['swaps_4ds'], rows['prop2_all'])]
    if stale:
        sections.append('Direct uses SHA-256 verified assessment swaps and their locked weights. '
                        'The current OOF fold 4 receipts differ from the assessment links for ' +
                        ', '.join(stale) + '. Those replacement folds were excluded.')
    def add(title, data, fields):
        sections.extend(['## '+title, table(data, fields)])
    tail = ' mae seed_sd onepass_mae delta_mae low high'
    add('Validation-only versus five-fold OOF', rows['val_vs_oof'], 'dataset n_valid n_oof'+tail)
    add('Fixed κ with refitted OOF simplex', rows['kappa_ablation'], 'dataset kappa'+tail)
    add('Independent Text plus one joint model', rows['two_model_weighted'], 'backbone dataset joint w_text'+tail)
    add('Cancellation sensitivity', rows['qj_sensitivity'],
        'dataset control weights Delta_Q Delta_Q_low Delta_Q_high Delta_J Delta_J_low Delta_J_high Total Total_low Total_high')
    sections.append('Delta_Q is control Q minus OnePass Q. Delta_J is OnePass J minus control J. Their sum is the MAE reduction.')
    add('Leave-one-out gaps against all four heads', [r for r in rows['subsets_4ds']
        if r['removed'] and r['split']=='test' and r['group']=='all'], 'dataset removed mae gain_full lo hi')
    add('Chinese binary conventions in percent', rows['chinese_thresholds'],
        'backbone dataset model convention Acc2 weighted_F1 macro_F1')
    add('CH-SIMS v2 target breakdown', [r for r in rows['chinese_thresholds']
        if r['dataset']=='simsv2' and r['convention']=='draft >0'],
        'model neutral_n neutral_mae nonneutral_n nonneutral_mae')
    add('Shared CH-SIMS test clips', [audit], ' '.join(audit))
    add('CH-SIMS v2 by overlap with training sources', rows['v2_partitions'], 'partition n groups model'+tail)
    for section, title, fields in [
            ('metrics', 'No-SSD scores', 'dataset split arm n mae sd'),
            ('comparisons', 'No-SSD gains (baseline minus arm)', 'dataset split arm baseline mae gain low high'),
            ('interactions', 'Paired factorial contrasts', 'dataset split contrast estimate low high')]:
        subset = [{k: float(v) if k in ('mae','sd','gain','low','high','estimate') else v for k, v in r.items()}
                  for r in rows['nossd_summary'] if r['section']==section]
        add(title, subset, fields)
    sections.append('Delta_SSD is the B1 minus OnePass gap with SSD minus the gap without SSD. '
                    'Source receipts are checked where available. For remaining local files, the first read '
                    'records a digest. The subset scores and intervals were independently reconstructed.')
    return '\n\n'.join(sections)+'\n'


def main():
    protocol_check()
    rows, fits, stale = defaultdict(list), {}, {}
    archive = {tuple(r[k] for k in ('dataset','split','group','subset')): r
               for r in csv_rows(P0/'subsets.csv')}
    require(len(archive)==240, 'Incomplete subset table')
    for ds in DS:
        print('Checking', ds, flush=True)
        ids, z, pres, refs, train, valid, vrefs, ctx = calibration(ds, rows, fits)
        check_subsets(ds, train, ctx, {'valid': (valid[0], vrefs), 'test': (
            dict(ids=ids, z=z, presence=pres), refs)}, archive, rows['subsets_4ds'])
        interventions(ds, ids, z, pres, refs, ctx, rows, stale)
        if ds in SMALL:
            cancellation(ds, ids, z, pres, refs, ctx, rows['qj_sensitivity'])
        for bb in (('qwen','llama') if ds in SMALL else ('qwen',)):
            models = systems(bb, ds, ids, z, rows['two_model_weighted'])
            if bb=='qwen':
                np.testing.assert_allclose(models['OnePass'], refs[:, :, -1], atol=1e-9, rtol=0)
            if ds.startswith('sims'):
                thresholds(bb, ds, z, models, rows['chinese_thresholds'])
            if ds=='simsv2':
                audit = editions(models, rows['v2_partitions'])
    require(not archive, 'Unmatched subsets')
    rows['nossd_summary'] = nossd()
    summary = report(rows, audit, stale)
    for name, values in rows.items():
        export(name, values)
    save('cross_edition_audit.json', audit)
    save('calibration.json', fits)
    write('summary.md', summary)
    outputs = [name+'.csv' for name in rows] + ['summary.md', 'cross_edition_audit.json', 'calibration.json']
    save('verification.json', dict(input_sha256=CHECKED, excluded_direct_fold_receipts=stale,
                                   output_sha256={name: sha(OUT/name) for name in outputs},
                                   row_counts={k:len(v) for k,v in rows.items()}))
    print(summary.split('## No-SSD gains')[0], flush=True)


if __name__ == '__main__':
    with claim('zero_gpu'):
        main()
