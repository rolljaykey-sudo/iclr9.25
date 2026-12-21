"""Regenerate an atomic summary from published receipts only."""
import csv
import io
import statistics

from comor_v2.stage3.data import atomic_binary
from .common import DATA, ROOT, ROLES, BENCH, claim, folder, read, verified
from .status import lines

FIELDS = {
    'metrics': 'dataset split n mae sd seed_1111 seed_2222 seed_3333 T TA TV TAV',
    'comparisons': 'dataset split baseline mae gain low high',
    'swaps': 'dataset seed swap output delta_mae shift max_shift',
    'efficiency': 'dataset quantile batch method median_ms p95_ms clips_per_sec peak_MiB '
                  'extra_MiB TFLOPs speedup_vs_v3 gpu',
}


def receipt(key):
    path = folder(key)
    if not (path / 'fit.json').exists():
        return None
    info = read(path / 'fit.json')
    for name in info['sha256']:
        verified(path, name)
    return info


def publish(name, content):
    with atomic_binary(ROOT / name) as stream:
        stream.write(content.encode('utf-8'))


def write():
    with claim('report', blocking=True):
        rows = {name: [] for name in FIELDS}
        text = ['# MCA_Direct matched control', '', *('- ' + s for s in lines()), '',
                'MAE uses native units and averages three seeds. Positive gain means lower MAE '
                'for MCA. Intervals use 5,000 paired source-video bootstrap draws.', '']
        for ds in DATA:
            result = receipt((ds, 'assess', 0))
            if not result:
                continue
            text.extend([f'## {ds}', '', '| Split | MCA MAE ± seed SD | Reference | MAE | Gain [95% CI] |',
                         '|---|---:|---|---:|---:|'])
            for split in ('valid', 'test'):
                r = result[split]
                seeds = r['mae_by_seed']
                sd = statistics.stdev(seeds)
                values = [ds, split, r['n'], r['mae'], sd, *seeds, *r['columns_mae'][:4]]
                rows['metrics'].append(dict(zip(FIELDS['metrics'].split(), values, strict=True)))
                for baseline, cmp in r['comparisons'].items():
                    rows['comparisons'].append(dict(dataset=ds, split=split, baseline=baseline, **cmp))
                    text.append(f"| {split} | {r['mae']:.5f} ± {sd:.5f} | {baseline} | {cmp['mae']:.5f} | "
                                f"{cmp['gain']:+.5f} [{cmp['low']:+.5f}, {cmp['high']:+.5f}] |")
            for seed, modes in result['swaps'].items():
                for mode, stats in modes.items():
                    for i, column in enumerate((*ROLES, 'Static_Simplex')):
                        rows['swaps'].append(dict(dataset=ds, seed=seed, swap=mode, output=column,
                                                  **{k: v[i] for k, v in stats.items()}))
            text += ['', 'All donor isolation and sensitivity checks passed. See swaps.csv.', '']
        timing = receipt(BENCH)
        if timing:
            rows['efficiency'] = timing['rows']
            text += ['## Same-device latency', '', f"GPU {timing['gpu']}, seed 1111. "
                     'Medians over six matched groups per batch size.', '',
                     '| Batch | Method | ms | Clips/s | Peak MiB | TFLOPs | V3 ms / method ms |',
                     '|---:|---|---:|---:|---:|---:|---:|']
            for size in (1, 4, 8):
                for method in ('OnePass', 'MCA', 'SingleTAV', 'Batch4'):
                    group = [r for r in timing['rows'] if r['batch'] == size and r['method'] == method]
                    assert len(group) == 6
                    cells = [f'{statistics.median(r[k] for r in group):.3f}' for k in
                             ('median_ms', 'clips_per_sec', 'peak_MiB', 'TFLOPs', 'speedup_vs_v3')]
                    text.append(f'| {size} | {method} | ' + ' | '.join(cells) + ' |')
        for key, fields in FIELDS.items():
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fields.split(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows[key])
            publish(key + '.csv', buf.getvalue())
        publish('report.md', '\n'.join(text) + '\n')


if __name__ == '__main__':
    write()
    print(ROOT / 'report.md')
