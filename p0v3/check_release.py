"""Check public P0 fit records, source digests and reported numbers without accelerators."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs_p0v3'
V3 = BASE / 'outputs_stage3_v3' / 'onepass_v3'
SEEDS = (1111, 2222, 3333)
ARMS = 'B1 B2 B3 B4 C1 C2 C3 D1 D2 D3'.split()
DATASETS = ('mosi', 'sims')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    if not __debug__:
        raise RuntimeError('Run without -O to enable verification')
    status = load(OUT / 'verified.json')
    assert status['checked'] and status['complete'] and not status['failures']
    with (OUT / 'comparisons.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    by_key = {(r['arm'], r['ds']): r for r in rows}
    assert len(by_key) == len(rows) == status['assessments'] == 20
    count = 0
    for arm in ARMS:
        for ds in DATASETS:
            where = OUT / 'receipts' / arm / ds
            readout = where / 'assess' / '0' / 'readout.json'
            assessed = load(readout.with_name('fit.json'))
            assert (assessed['arm'], assessed['ds']) == (arm, ds)
            assert digest(readout) == assessed['readout']
            for module, expected in assessed['code'].items():
                assert digest(BASE / 'p0v3' / (module + '.py')) == expected
            sources = {}
            for index in (*range(5), *SEEDS):
                kind = 'oof' if index in range(5) else 'deploy'
                rel = Path(kind) / str(index) / 'fit.json'
                fit = load(where / rel)
                ident = fit['identity']
                assert ident['arm'] == arm
                assert {k:v for k,v in ident.items() if k not in ('arm','p0_version')} == load(V3 / ds / rel)['identity']
                assert len(fit['history']) == ident['clocks'][1]
                sources[str(index)] = digest(where / rel)
                count += 1
            assert sources == assessed['source'] == load(readout)['source']
            row, test = by_key[arm,ds], assessed['test']
            for key, expected in [('valid', assessed['valid']['mae']), ('test',test['mae']),
                                  ('reference',test['reference_mae']), ('v3_gain',test['v3_gain']),
                                  ('lo',test['ci'][0]), ('hi',test['ci'][1])]:
                assert math.isclose(float(row[key]), expected, abs_tol=1e-12), (arm,ds,key)
            seeds = [float(row['seed_'+str(i)]) for i in SEEDS]
            assert seeds == test['mae_by_seed']
            assert math.isclose(mean(seeds), test['mae'], abs_tol=1e-12)
            assert math.isclose(test['mae'] - test['reference_mae'], test['v3_gain'], abs_tol=1e-12)
    assert count == status['fits'] == 160
    print('Verified 160 fit records and 20 assessments across MOSI and CH-SIMS.')


if __name__ == '__main__':
    check()
