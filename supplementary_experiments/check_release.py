"""Offline consistency checks for the public P0 supplement. Python 3.10+, stdlib."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from statistics import mean, stdev
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
SEEDS = ('1111', '2222', '3333')
TERMS = ('weighted_error_reduction', 'extra_cancellation', 'mae_reduction')


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def rows(name):
    with (ROOT / name).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'Unexpected values {a} and {b}')


def verify_sources():
    manifest = read('verified.json')
    for name, digest in dict(manifest['tables'], **{'protocol.json': manifest['protocol']}).items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    records = read('receipts.json')
    assert len(records) == 166 and records.keys() == manifest['receipt'].keys()
    stages = Counter()
    for key, rec in records.items():
        payload = json.dumps(rec, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        assert sha256(payload.encode()).hexdigest() == manifest['receipt'][key], key
        assert rec['identity']['protocol'] == manifest['protocol']
        assert '/'.join(map(str, rec['identity']['key'])) == key
        bb, arm, ds, step, i = key.split('/')
        stages[step] += 1
        if step == 'assess':
            assert i == '0'
            for parent in list(map(str, range(5))) + list(SEEDS):
                stage = 'deploy' if parent in SEEDS else 'oof'
                path = f'{bb}/{arm}/{ds}/{stage}/{parent}'
                assert rec['sources'][parent] == manifest['receipt'][path]
        elif step != 'pilot':
            assert [rec['k_t'], rec['k_m']] == rec['identity']['budget']
    assert stages == {'pilot':40, 'oof':70, 'deploy':42, 'assess':14}
    print('Verified four source tables, protocol, 152 fit receipts and 14 assessments.')
    return records


def verify_tables(records):
    metrics, diffs = {}, {}
    for filename, lookup in [('metrics.csv', metrics), ('comparisons.csv', diffs)]:
        for r in rows(filename):
            name = r['metric']
            case = r['backbone'], r['ds'], r['split']
            sample = [float(r[k]) for k in SEEDS]
            close(mean(sample), r['mean'])
            close(stdev(sample), r['sd'])
            if filename == 'comparisons.csv':
                x, y = name.split('-')
                for k in (*SEEDS, 'mean'):
                    close(float(metrics[case, x][k]) - float(metrics[case, y][k]), r[k])
            assert (case, name) not in lookup
            lookup[case, name] = r
    assert len(metrics) == 124 and len(diffs) == 84
    for key, rec in records.items():
        bb, arm, ds, step, i = key.split('/')
        if step == 'assess':
            label, field = {'single': ('B1','single'), 'text':('T','text'),
                            'pair':('A','two'), 'v3':('C','full')}[arm]
            for split in ('valid', 'test'):
                close(metrics[(bb, ds, split),label]['mean'], rec[split][field])

    levels = {}
    for r in rows('mae_components.csv'):
        case = r['backbone'], r['ds'], r['split']
        key = case, r['model'], r['seed']
        assert key not in levels
        levels[key] = r
        assert 0 <= float(r['J']) <= float(r['Q']) + 1e-10
        assert 0 <= float(r['cancellation_rate']) <= 1
        close(float(r['Q']) - float(r['J']), r['MAE'])
        close(r['MAE'], metrics[case, r['model']][r['seed']])
    assert len(levels) == 192
    for name, expected in [('mae_contrasts.csv',72), ('fixed_readouts.csv',16)]:
        grouped = {}
        for r in rows(name):
            case = r['backbone'], r['ds'], r['split']
            cmp = r['comparison']
            terms = grouped.setdefault((case,cmp,r.get('readout_from')), {})
            assert r['component'] not in terms
            terms[r['component']] = r
            close(mean(float(r[k]) for k in SEEDS), r['mean'])
            assert float(r['lo']) <= float(r['hi'])
        assert len(grouped) == expected
        for (case,cmp,lock), terms in grouped.items():
            q,j,total = (terms[k] for k in TERMS)
            for seed in (*SEEDS, 'mean'):
                close(float(q[seed]) + float(j[seed]), total[seed])
            if lock is not None:
                assert lock in ('A','B') and cmp=='A-B'
                continue
            for seed in SEEDS:
                a, b = [levels[case,m,seed] for m in cmp.split('-')]
                close(float(a['Q']) - float(b['Q']), q[seed])
                close(float(b['J']) - float(a['J']), j[seed])
            for k in ('mean','lo','hi',*SEEDS):
                close(diffs[case,cmp][k],total[k])
    print('Verified 124 score rows, 84 contrasts, 192 component rows and 88 decompositions.')


def verify_prior_controls():
    risks = {}
    for row in rows('prior_risks.csv'):
        key = row['ds'], row['split'], row['arm']
        assert key not in risks
        risks[key] = row
        close(float(row['weighted_loss']) - float(row['cancellation']), row['fused'])

    source = ROOT.parent / 'outputs_p0v3' / 'comparisons.csv'
    archived = {}
    if source.is_file():
        with source.open(encoding='utf-8') as stream:
            archived = {(r['ds'], r['arm']): r for r in csv.DictReader(stream)}
    grouped = {}
    for r in rows('prior_contrasts.csv'):
        key = r['ds'], r['split'], r['first'], r['second']
        terms = grouped.setdefault(key, {})
        assert r['metric'] not in terms
        terms[r['metric']] = r
    assert len(grouped) == 48
    n = 0
    for (ds, split, first, second), terms in grouped.items():
        x, y = risks[ds, split, first], risks[ds, split, second]
        def change(field):
            return float(x[field]) - float(y[field])
        raw, equal, gain = map(change, ('raw_equal', 'calibrated_equal', 'fused'))
        expected = dict(weighted_advantage=change('weighted_loss'),
                        extra_cancellation=-change('cancellation'), gain=gain,
                        raw_equal_gain=raw, calibrated_equal_gain=equal,
                        calibration_difference=equal-raw, weighting_difference=gain-equal)
        assert expected.keys() == terms.keys()
        for term, value in expected.items():
            close(value, terms[term]['mean'])
        if source.is_file() and split == 'test' and second == 'V3':
            for k, field in [('mean', 'v3_gain'), ('lo', 'lo'), ('hi', 'hi')]:
                close(terms['gain'][k], archived[ds, first][field])
            n += 1
    print('Verified 48 earlier Qwen ablation contrasts against their component risks.')
    if source.is_file():
        assert n == 20
        print('Matched all 20 test gains and intervals in outputs_p0v3/comparisons.csv.')


def verify_readouts():
    params = {(r['backbone'], r['ds']): r for r in read('readout_parameters.json')}
    assert len(params) == 6
    for (bb, ds), record in params.items():
        assert (record['A'] is not None) == (ds in ('mosi', 'sims'))
        for cfg in [record['B']] + ([record['A']['two']] if record['A'] else []):
            assert cfg['names'] == ['T', 'TAV'] and 0 <= cfg['tav_weight'] <= 1
        by_mask = record['C']['static_simplex']
        assert len(by_mask) == 4
        for w in by_mask:
            assert len(w) == 4 and min(w) >= 0
            close(sum(w), 1.)
    print('Verified readout shapes and simplex weights for six backbone/dataset pairs.')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Please rerun without -O.')
    verify_tables(verify_sources())
    verify_readouts()
    verify_prior_controls()
