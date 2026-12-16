"""CPU-only supplementary analyses of the frozen P0 and V3 predictions.

Run with Python 3.10+, NumPy, SciPy and scikit-learn. Magnitude isotonic
regression minimizes squared error (L2). All reporting uses native MAE.
Only validation labels are used for fitting the additional controls.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from decompose import CASES, ROLES, SEEDS, case, check, intervals, read, write

HERE = Path(__file__).resolve().parent
ANCHORS = {'T': 'T', 'internal_T': 'intT'}
PAIRS = ('anchor-C', 'anchor-C_locked', 'C_locked-C', 'lin_scale-C_locked',
         'lin_scale_clipped-C_locked', 'iso_scale-C_locked')
VARIANTS = ('C_locked', 'lin_scale', 'lin_scale_clipped', 'iso_scale')
TRIPLES = ('T', 'internal_T', 'B1', 'A', 'B', 'C') + tuple(
    f'{model}_{tag}' for tag in ANCHORS.values() for model in VARIANTS)
EXTRAS = ('T_raw', 'C_raw', 'Oracle_2_hard', 'Oracle_4_hard', 'Oracle_2_archived')
SPLITS = ('valid', 'test')


def table(filename):
    with (HERE / filename).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def sources(ids):
    assert all('$_$' in i for i in ids)
    return np.array([i.partition('$_$')[0] for i in ids])


def metadata(bb, ds, split, ids):
    return dict(backbone=bb, ds=ds, split=split, clips=len(ids),
                videos=len(set(sources(ids))))


def stats(x):
    assert x.ndim == 2 and x.shape[0] == len(SEEDS) and np.isfinite(x).all()
    seed_means = x.mean(axis=1)
    return dict(mean=seed_means.mean(), sd=seed_means.std(ddof=1),
                **dict(zip(map(str, SEEDS), seed_means)))


def paired(ids, items):
    lo, hi = intervals(ids, list(items.values()))
    return {key: dict(**stats(x), lo=lo[i], hi=hi[i])
            for i, (key, x) in enumerate(items.items())}


def ratio(num, den):
    return num / den if den != 0 else ''


def alpha_mae(t, y):
    """Left weighted median of y/t, projected onto [0, infinity)."""
    keep = t != 0
    if not keep.any():
        return 0.
    r, w = y[keep] / t[keep], np.abs(t[keep])
    order = np.argsort(r, kind='stable')
    running = w[order].cumsum()
    i = np.searchsorted(running, running[-1] * .5, side='left')
    return max(0., float(r[order[i]]))


def fit_controls(anchors, y, scale):
    fitted = {}
    for name, t in anchors.items():
        models = []
        for row in t:
            alpha = alpha_mae(row, y)
            assert abs(alpha * row - y).sum() <= abs(row - y).sum() + 1e-10
            iso = IsotonicRegression(y_min=0., y_max=scale, increasing=True,
                                     out_of_bounds='clip').fit(abs(row), abs(y))
            models.append((alpha, iso))
        fitted[name] = models
    return fitted


def derived(t, c, models, scale):
    alpha = np.array([a for a, _ in models])
    linear = alpha[:, None] * t
    # The extra clipping check is defined only for the two Chinese datasets.
    clipped = linear.clip(-1., 1.) if scale == 1 else linear
    iso = np.stack([np.sign(x) * f.predict(abs(x)) for x, (_, f) in zip(t, models)])
    return dict(anchor=t, C_locked=np.sign(t) * abs(c), lin_scale=linear,
                lin_scale_clipped=clipped, iso_scale=iso, C=c)


def lock_tables(meta, ids, y, anchors, c, fitted, scale, parts, output, scores):
    for anchor, tag in ANCHORS.items():
        controls = derived(anchors[anchor], c, fitted[anchor], scale)
        losses = {k: abs(v - y) for k, v in controls.items()}
        params = {'alpha_' + str(s): a for s, (a, _) in zip(SEEDS, fitted[anchor])}
        common = dict(**meta, anchor_type=anchor)
        for k, x in losses.items():
            report = stats(x)
            if k in ('anchor', 'C'):
                model = anchor if k == 'anchor' else 'C'
                old = scores[meta['backbone'], meta['ds'], meta['split'], model]
                for field, value in report.items():
                    check(value, float(old[field]))
                check(x, parts[model][2])
            else:
                parts[f'{k}_{tag}'] = x, np.zeros_like(x), x
            output['polarity_lock_metrics'].append(dict(**common, model=k, **report, **params))
        diff = {}
        for contrast in PAIRS:
            a, b = contrast.split('-')
            diff[contrast] = losses[a] - losses[b]
        check(diff['anchor-C'], diff['anchor-C_locked'] + diff['C_locked-C'])
        vals = paired(ids, diff)
        retain = ratio(vals['anchor-C_locked']['mean'], vals['anchor-C']['mean'])
        for contrast, record in vals.items():
            output['polarity_lock_contrasts'].append(
                dict(**common, contrast=contrast, **record, retained_ratio=retain))


def load_predictions(project, bb, ds, split):
    root = project / 'outputs_acl_p0'
    suffix = Path('assess') / '0' / f'{split}.npz'
    v3 = (root / 'reference' / ds / f'{split}.npz' if bb == 'qwen'
          else root / bb / 'v3' / ds / suffix)
    v = read(v3)
    t = read(root / bb / 'text' / ds / suffix)
    for k in ('ids', 'seeds', 'z'):
        np.testing.assert_array_equal(v[k], t[k])
    np.testing.assert_array_equal(v['seeds'], SEEDS)
    assert len(set(v['ids'])) == len(v['ids']) == len(v['z'])
    scale = 1 if ds.startswith('sims') else 3
    anchors = {'T': t['text'] * scale, 'internal_T': v['text'] * scale}
    return v, t, anchors, v['z'] * scale, scale


def training_sources(project, bb, ds):
    sets = []
    for arm in ('text', 'v3'):
        root = (project / 'outputs_stage3_v3' / 'onepass_v3' / ds
                if bb == 'qwen' and arm == 'v3' else project / 'outputs_acl_p0' / bb / arm / ds)
        ids = []
        for j in range(5):
            with np.load(root / 'oof' / str(j) / 'held.npz', allow_pickle=False) as fold:
                ids.append(fold['ids'])
        groups = [set(sources(x)) for x in ids]
        assert sum(map(len, groups)) == len(set.union(*groups))
        sets.append(np.concatenate(ids))
    np.testing.assert_array_equal(*sets)
    assert len(sets[0]) == len(set(sets[0]))
    return set(sets[0]), set(sources(sets[0]))


def presence_and_oracles(project, bb, ds, split, v, scale):
    ids, z = v['ids'], v['z']
    heads = np.stack([v['head_' + k] for k in ROLES], axis=2)
    errors = abs(heads - z[None, :, None]) * scale
    masks, old = [], []
    for j, seed in enumerate(SEEDS):
        if bb == 'qwen':
            parent = project / 'outputs_stage3_v3'
            if split == 'test':
                parent = parent / 'test_eval'
            path = parent / 'onepass_v3' / ds / 'readouts' / f'{split}_{seed}.npz'
        else:
            parent = project / 'outputs_acl_p0' / bb / 'v3' / ds
            path = (parent / 'deploy' / str(seed) / 'valid.npz' if split == 'valid'
                    else parent / 'assess' / '0' / f'test_{seed}.npz')
        with np.load(path, allow_pickle=False) as x:
            np.testing.assert_array_equal(x['ids'], ids)
            mask = x['presence']
            assert mask.shape == (len(ids), 2) and np.isin(mask, [0, 1]).all()
            masks.append(mask.astype(bool))
            if bb == 'qwen':
                check(z, x['z'])
                check(v['full'][j], x['Static_Simplex'])
                check(heads[j], np.column_stack([x[k] for k in ROLES]))
                old.append([abs(x[f'Oracle_{n}_hard'] - z) * scale for n in (2, 4)])
    for m in masks[1:]:
        np.testing.assert_array_equal(masks[0], m)
    audio, vision = masks[0].T
    both = audio & vision
    feasible = np.column_stack([np.ones_like(audio), audio, vision, both])
    four = np.where(feasible[None], errors, np.inf).min(axis=2)
    # Historically the TAV slot was an alias for TA or TV when a view was missing.
    archived = np.minimum(errors[:, :, 0], errors[:, :, 3])
    strict = np.where(both, archived, errors[:, :, 0])
    check(strict[:, both], archived[:, both])
    assert np.all(four <= strict + 1e-10)
    if old:
        check(archived, np.asarray(old)[:, 0])
        check(four, np.asarray(old)[:, 1])
    return strict, four, archived, both


def check_summary(ds, old_two, four):
    report = HERE.parent / 'outputs_stage3_v3' / 'test_summary.md'
    label = {'mosi': 'CMU-MOSI', 'mosei': 'CMU-MOSEI',
             'sims': 'CH-SIMS', 'simsv2': 'CH-SIMS v2'}[ds]
    section = report.read_text(encoding='utf-8').split('## ' + label + ' Test Split (')[1].split('\n## ')[0]
    for n, x in [(2, old_two), (4, four)]:
        result = stats(x)
        text = section.split('Oracle_' + str(n) + '_hard')[1].split('|')[1].strip()
        assert text == f"{result['mean']:.5f} ± {result['sd']:.4f}", (ds, n, text, result)


def oracle_table(project, meta, v, scale, parts, output):
    bb, ds, split = (meta[key] for key in ('backbone', 'ds', 'split'))
    two, four, archived, both = presence_and_oracles(project, bb, ds, split, v, scale)
    if bb == 'qwen' and split == 'test':
        check_summary(ds, archived, four)
        # Bridge the historical shared-calibration T head and the separate
        # internal_T readout. These are ratios of mean loss differences.
        y, c = v['z'] * scale, v['full'] * scale
        for key in ('head_T', 'text'):
            t = v[key] * scale
            locked = np.sign(t) * abs(c)
            net = (abs(t - y) - abs(c - y)).mean()
            retained = (abs(t - y) - abs(locked - y)).mean()
            print(bb, ds, key, 'retained ratio', ratio(retained, net))
    gap = two - four
    gain = parts['B'][2] - parts['C'][2]
    results = paired(v['ids'], dict(gain=gain, gap=gap))
    row = dict(**meta, incomplete_clips=int((~both).sum()), Oracle_2_hard=two.mean(),
               Oracle_4_hard=four.mean(), extra_oracle_headroom=gap.mean(),
               realized_gain_B_to_C=gain.mean(), utilization_ratio=ratio(gain.mean(), gap.mean()),
               positive_clip_rate=(gain.mean(0) > 0).mean(),
               oracle_improved_clip_rate=(gap.mean(0) > 1e-10).mean(),
               lo=results['gain']['lo'], hi=results['gain']['hi'],
               headroom_lo=results['gap']['lo'], headroom_hi=results['gap']['hi'],
               Oracle_2_hard_archived_rule=archived.mean(),
               archived_headroom=(archived - four).mean(),
               archived_utilization_ratio=ratio(gain.mean(), (archived - four).mean()))
    for name, arr in [('Oracle_2_hard', two), ('Oracle_4_hard', four),
                      ('Oracle_2_archived', archived), ('B_to_C', gain)]:
        row.update({f'{name}_{s}': x for s, x in zip(SEEDS, arr.mean(1))})
    output['oracle_utilization'].append(row)
    return dict(Oracle_2_hard=two, Oracle_4_hard=four, Oracle_2_archived=archived)


def aggregate(meta, ids, seen, parts, extras, output):
    # A dense index in sorted source order preserves the bootstrap RNG indexing.
    groups, ix = np.unique(sources(ids), return_inverse=True)
    sizes = np.bincount(ix)
    cols = {}
    for name in TRIPLES:
        for j, term in enumerate(('Q', 'J', 'MAE')):
            cols[f'{name}_sum_{term}'] = (np.bincount(ix, weights=parts[name][j].mean(0))
                                          if name in parts else [''] * len(groups))
    for name in EXTRAS:
        cols[name + '_sum_MAE'] = np.bincount(ix, weights=extras[name].mean(0))
    for i, group in enumerate(groups):
        row = dict(backbone=meta['backbone'], ds=meta['ds'], split=meta['split'],
                   video_idx=i, source_seen_in_train=int(group in seen), clips=int(sizes[i]))
        row.update({k: v[i] for k, v in cols.items()})
        output['video_aggregates'].append(row)


def subsets(ids, seen, parts, output):
    shared = np.isin(sources(ids), list(seen))
    for subset, keep, n, videos in [('unseen_15', ~shared, 190, 15), ('seen_127', shared, 844, 127),
                                    ('all_142', np.ones_like(shared), 1034, 142)]:
        info = metadata('qwen', 'simsv2', 'test', ids[keep])
        assert (info['clips'], info['videos']) == (n, videos)
        items = {}
        for model, (_, _, loss) in parts.items():
            items['model', model, '', '', 'MAE'] = loss[:, keep]
        for start in ('T', 'B'):
            q, j, loss = parts[start]
            qc, jc, lc = parts['C']
            check((q - qc) + (jc - j), loss - lc)
            for term, x in [('delta_Q', q - qc), ('delta_J', jc - j), ('mae_reduction', loss - lc)]:
                items['contrast', '', start if start == 'T' else '', start + '-C', term] = x[:, keep]
        retain = {}
        for a, tag in ANCHORS.items():
            lock = 'C_locked_' + tag
            err = {a: parts[a][2], 'C': parts['C'][2], 'C_locked': parts[lock][2]}
            err.update({k: parts[k + '_' + tag][2] for k in VARIANTS[1:]})
            total = (err[a] - err['C'])[:, keep].mean()
            retain[a] = ratio((err[a] - err['C_locked'])[:, keep].mean(), total)
            for contrast in PAIRS:
                if a == 'T' and contrast == 'anchor-C':
                    continue
                name = contrast.replace('anchor', a)
                x, y = name.split('-')
                items['contrast', '', a, name, 'mae_reduction'] = (err[x] - err[y])[:, keep]
        for (kind, model, anchor, name, component), result in paired(ids[keep], items).items():
            output['simsv2_unseen_sources'].append(dict(
                **info, subset=subset, kind=kind, model=model, anchor_type=anchor, contrast=name,
                component=component, **result, retained_ratio=retain[anchor] if 'locked' in name else ''))


def main(project, out):
    scores = {(r['backbone'], r['ds'], r['split'], r['metric']): r for r in table('metrics.csv')}
    audit = {(r['ds'], r['split']): r for r in table('splits.csv')}
    output = {k: [] for k in ['polarity_lock_metrics', 'polarity_lock_contrasts', 'simsv2_unseen_sources',
                              'oracle_utilization', 'video_aggregates']}
    for bb, ds in CASES:
        train_ids, seen = training_sources(project, bb, ds)
        for split in SPLITS:
            v, t, anchors, y, scale = load_predictions(project, bb, ds, split)
            if split == 'valid':
                fitted = fit_controls(anchors, y, scale)
                valid_ids = set(v['ids'])
            else:
                assert valid_ids.isdisjoint(v['ids'])
            ids, parts = case(project, bb, ds, split)
            np.testing.assert_array_equal(ids, v['ids'])
            info = metadata(bb, ds, split, ids)
            g = sources(ids)
            counts = (len(ids), info['videos'], len(seen), len(set(g) & seen),
                      int(np.isin(g, list(seen)).sum()), len(train_ids.intersection(ids)))
            ref = audit[ds, split]
            assert counts == tuple(int(ref[k]) for k in
                ('n', 'videos', 'train_videos', 'shared_videos', 'shared_video_clips', 'identical_ids'))
            assert counts[-1] == 0
            lock_tables(info, ids, y, anchors, v['full'] * scale, fitted, scale, parts, output, scores)
            extras = oracle_table(project, info, v, scale, parts, output)
            extras.update(T_raw=abs(t['text_raw'] * scale - y), C_raw=abs(v['weighted_raw'] * scale - y))
            aggregate(info, ids, seen, parts, extras, output)
            if ds == 'simsv2' and split == 'test':
                subsets(ids, seen, parts, output)
            print(bb, ds, split, len(ids), 'clips checked', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in output.items():
        write(out / (name + '.csv'), rows)
        print(name, len(rows), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable consistency checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.project, args.out)
