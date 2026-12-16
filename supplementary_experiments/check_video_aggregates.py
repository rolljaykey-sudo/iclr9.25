"""Reproduce the released P0 bootstrap intervals from anonymous sums. NumPy only."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-10
TAGS = {'T': 'T', 'internal_T': 'intT'}
LOCK_MODELS = ('C_locked', 'lin_scale', 'lin_scale_clipped', 'iso_scale')
MODELS = ['T', 'internal_T', 'B1', 'A', 'B', 'C'] + [
    f'{k}_{s}' for s in TAGS.values() for k in LOCK_MODELS]
SINGLE = set(MODELS) - {'A', 'B', 'C'}
EXTRA = ('T_raw', 'C_raw', 'Oracle_2_hard', 'Oracle_4_hard', 'Oracle_2_archived')
BASE = ['backbone', 'ds', 'split', 'video_idx', 'source_seen_in_train', 'clips']
FIELDS = BASE + [f'{m}_sum_{v}' for m in MODELS for v in ('Q', 'J', 'MAE')]
FIELDS += [f'{m}_sum_MAE' for m in EXTRA]
SEEDS = ('1111', '2222', '3333')


def check(x, y):
    np.testing.assert_allclose(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                               atol=TOL, rtol=0., equal_nan=False)


def read(name):
    with (HERE / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify_sources():
    info = json.loads((HERE / 'protocol.json').read_text())
    expected = dict(info['code'])
    expected['acl_p0/assess.py'] = json.loads((HERE / 'verified.json').read_text())['assessment']
    base = json.loads((HERE.parent / 'outputs_stage3_v3/onepass_v3/protocol.json').read_text())
    for key, prefix in [('code', 'comor_v2/stage3_v3/'), ('shared_code', 'comor_v2/')]:
        expected.update({prefix + name: sha for name, sha in base[key].items()})
    for name, sha in expected.items():
        assert hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() == sha, name
    print('Training, assessment and dependency hashes verified.')


def bootstrap(sizes, totals):
    """Each array row is one source. Retain clip counts on every draw."""
    rng = np.random.default_rng(20261213)
    n = len(sizes)
    draws = []
    for _ in range(50):
        choices = rng.integers(n, size=(100, n))
        counts = np.zeros((100, n), dtype=np.float64)
        np.add.at(counts, (np.arange(100)[:, None], choices), 1)
        draws.append((counts @ totals) / (counts @ sizes)[:, None])
    return np.quantile(np.concatenate(draws), [.025, .975], axis=0)


def resolve(name, anchor):
    if name == 'anchor':
        return anchor
    if name in LOCK_MODELS:
        return name + '_' + TAGS[anchor]
    return name


def verify_group(rows, tasks, checked):
    sizes = np.array([int(r['clips']) for r in rows])
    assert len(rows) and (sizes > 0).all()
    values = {}
    for field in FIELDS[len(BASE):]:
        column = [r[field] for r in rows]
        if not any(column):
            assert field.split('_sum_')[0] in ('A', 'B1')
            assert rows[0]['ds'] in ('mosei', 'simsv2')
            continue
        arr = np.asarray(column, dtype=float)
        assert np.isfinite(arr).all() and (arr >= -TOL).all()
        values[tuple(field.split('_sum_'))] = arr
    for model in MODELS:
        if (model, 'Q') not in values:
            continue
        check(values[model, 'MAE'], values[model, 'Q'] - values[model, 'J'])
        if model in SINGLE:
            check(values[model, 'J'], 0.)

    def loss(m):
        return values[m, 'MAE']

    def delta(a, b, component='mae_reduction'):
        if component in ('delta_Q', 'weighted_error_reduction'):
            return values[a, 'Q'] - values[b, 'Q']
        if component in ('delta_J', 'extra_cancellation'):
            return values[b, 'J'] - values[a, 'J']
        assert component == 'mae_reduction'
        return loss(a) - loss(b)

    def mean(arr):
        return arr.sum() / sizes.sum()

    def ratio(field, num, den):
        if den == 0:
            assert field == ''
        else:
            check(field, num / den)

    requests = []
    for filename, r in tasks:
        assert len(rows) == int(r['videos']) and sizes.sum() == int(r['clips'])
        anchor = r.get('anchor_type', '')
        if filename == 'oracle_utilization':
            two, four, old = (loss(m) for m in EXTRA[2:])
            assert np.all(two + TOL >= old) and np.all(old + TOL >= four)
            gain = delta('B', 'C')
            gap = two - four
            for k, arr in [('Oracle_2_hard', two), ('Oracle_4_hard', four),
                           ('Oracle_2_hard_archived_rule', old), ('archived_headroom', old - four),
                           ('extra_oracle_headroom', gap), ('realized_gain_B_to_C', gain)]:
                check(r[k], mean(arr))
            for prefix, arr in [('Oracle_2_hard', two), ('Oracle_4_hard', four),
                                ('Oracle_2_archived', old), ('B_to_C', gain)]:
                check(mean(arr), np.mean([float(r[prefix + '_' + s]) for s in SEEDS]))
            for field in ('positive_clip_rate', 'oracle_improved_clip_rate'):
                assert 0. <= float(r[field]) <= 1.
            ratio(r['utilization_ratio'], mean(gain), mean(gap))
            ratio(r['archived_utilization_ratio'], mean(gain), mean(old - four))
            requests.extend([(filename, gain, r['lo'], r['hi']),
                             (filename, gap, r['headroom_lo'], r['headroom_hi'])])
            continue
        if filename == 'polarity_lock_metrics':
            arr = loss(resolve(r['model'], anchor))
            check(r['sd'], np.std([float(r[x]) for x in SEEDS], ddof=1))
        elif filename == 'simsv2_unseen_sources' and r['kind'] == 'model':
            arr = loss(r['model'])
        else:
            expr = r.get('contrast') or r.get('metric') or r['comparison']
            a, b = [resolve(k, anchor) for k in expr.split('-')]
            arr = delta(a, b, r.get('component', 'mae_reduction'))
        if 'retained_ratio' in r and anchor and (filename == 'polarity_lock_contrasts' or 'locked' in r['contrast']):
            ratio(r['retained_ratio'], mean(delta(anchor, resolve('C_locked', anchor))),
                  mean(delta(anchor, 'C')))
        check(r['mean'], mean(arr))
        check(r['mean'], np.mean([float(r[x]) for x in SEEDS]))
        if 'lo' in r:
            requests.append((filename, arr, r['lo'], r['hi']))
        else:
            checked[filename] += 1
    intervals = bootstrap(sizes, np.column_stack([x[1] for x in requests]))
    for i, (filename, _, lo, hi) in enumerate(requests):
        check(intervals[:, i], [lo, hi])
        checked[filename] += 1


def main():
    verify_sources()
    groups = defaultdict(list)
    tasks = defaultdict(list)
    for row in read('video_aggregates'):
        assert list(row) == FIELDS and row['source_seen_in_train'] in ('0', '1')
        groups[row['backbone'], row['ds'], row['split']].append(row)
    expected = {('llama', ds, s) for ds in ('sims', 'mosi') for s in ('test', 'valid')}
    expected |= {('qwen', ds, s) for ds in ('sims', 'mosi', 'mosei', 'simsv2') for s in ('test', 'valid')}
    assert set(groups) == expected
    split_audit = {(r['ds'], r['split']): r for r in read('splits')}
    for (_, ds, s), rows in groups.items():
        rows.sort(key=lambda r: int(r['video_idx']))
        assert list(range(len(rows))) == [int(r['video_idx']) for r in rows]
        seen = [r for r in rows if int(r['source_seen_in_train'])]
        audit = split_audit[ds, s]
        for part, n, c in [(rows, 'videos', 'n'), (seen, 'shared_videos', 'shared_video_clips')]:
            assert len(part) == int(audit[n]) and sum(int(r['clips']) for r in part) == int(audit[c])
    counts = dict(comparisons=84, mae_contrasts=216, polarity_lock_metrics=144,
                  polarity_lock_contrasts=144, oracle_utilization=12, simsv2_unseen_sources=87)
    alphas = {}
    for filename, number in counts.items():
        rows = read(filename)
        assert len(rows) == number
        seen = set()
        for r in rows:
            case = r['backbone'], r['ds'], r['split']
            assert case in groups
            sub = r.get('subset', '')
            if filename == 'simsv2_unseen_sources':
                assert case == ('qwen', 'simsv2', 'test') and sub in ('unseen_15', 'seen_127', 'all_142')
            if filename == 'polarity_lock_metrics':
                key = (*case[:2], r['anchor_type'])
                coeffs = np.asarray([r['alpha_' + s] for s in SEEDS], dtype=float)
                assert np.all(np.isfinite(coeffs)) and (coeffs >= 0).all()
                check(alphas.setdefault(key, coeffs), coeffs)
            key = (case, sub, *(r.get(f) for f in ['metric','comparison','component','anchor_type','model','contrast']))
            assert key not in seen, key
            seen.add(key)
            tasks[case, sub].append((filename, r))
    assert len(alphas) == 12
    checked = Counter()
    for (case, sub), items in tasks.items():
        rows = groups[case]
        if sub:
            if sub != 'all_142':
                rows = [r for r in rows if int(r['source_seen_in_train']) == int(sub == 'seen_127')]
            n, clips = {'unseen_15': (15,190), 'seen_127': (127,844), 'all_142': (142,1034)}[sub]
            assert len(rows) == n and sum(int(r['clips']) for r in rows) == clips
        verify_group(rows, items, checked)
    counts['oracle_utilization'] *= 2
    assert checked == counts
    print('Verified', sum(map(len, groups.values())), 'anonymous group rows at absolute tolerance 1e-10.')
    print('MAE means:', checked.pop('polarity_lock_metrics'))
    print('Paired intervals:', sum(checked.values()), dict(checked))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable consistency checks.')
    main()
