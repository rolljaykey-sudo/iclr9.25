"""Publish summaries of completed assessments and source-paired interactions."""
import csv
import io
import statistics

from comor_v2.stage3.data import atomic_binary
from .common import ARMS, DATA, ROOT, ROLES, claim, folder, read, verified
from .status import lines

FIELDS = {
    'metrics': 'dataset arm split n mae sd seed_1111 seed_2222 seed_3333 T TA TV TAV',
    'comparisons': 'dataset arm split baseline mae gain low high',
    'swaps': 'dataset arm seed swap output delta_mae shift max_shift',
    'interactions': 'dataset split n contrast estimate low high seed_1111 seed_2222 seed_3333',
}


def publish(name, content):
    with atomic_binary(ROOT / name) as stream:
        stream.write(content.encode('utf-8'))


def append_arm(rows, text, ds, arm):
    path = folder((arm, ds, 'assess', 0))
    if not (path / 'fit.json').exists():
        return
    result = read(path / 'fit.json')
    for name in result['sha256']:
        verified(path, name)
    text += [f'## {ds} {arm}', '', '| Split | MAE ± seed SD | Reference | MAE | Gain [95% CI] |',
             '|---|---:|---|---:|---:|']
    for split in ('valid', 'test'):
        r = result[split]
        seeds = r['mae_by_seed']
        sd = statistics.stdev(seeds)
        # B1 repeats its single prediction across four storage columns.
        heads = r['columns_mae'][:4] if arm == 'OP_NoSSD' else ['', '', '', r['columns_mae'][3]]
        values = [ds, arm, split, r['n'], r['mae'], sd, *seeds, *heads]
        rows['metrics'].append(dict(zip(FIELDS['metrics'].split(), values, strict=True)))
        for baseline, cmp in r['comparisons'].items():
            rows['comparisons'].append(dict(dataset=ds, arm=arm, split=split, baseline=baseline, **cmp))
            text.append(f"| {split} | {r['mae']:.5f} ± {sd:.5f} | {baseline} | {cmp['mae']:.5f} | "
                        f"{cmp['gain']:+.5f} [{cmp['low']:+.5f}, {cmp['high']:+.5f}] |")
    text.append('')
    for seed, modes in result['swaps'].items():
        for mode, stats in modes.items():
            for i, column in enumerate((*ROLES, 'Static_Simplex')):
                rows['swaps'].append(dict(dataset=ds, arm=arm, seed=seed, swap=mode, output=column,
                                          **{k: v[i] for k, v in stats.items()}))
    if result['swaps']:
        text += ['All donor isolation and sensitivity checks passed. See swaps.csv.', '']


def append_interaction(rows, text, ds):
    path = ROOT / f'interaction_{ds}.json'
    if not path.exists():
        return
    data = read(path)
    text += [f'## {ds} factorial contrasts', '', '| Split | Contrast | Estimate [95% CI] |',
             '|---|---|---:|']
    for split in ('valid', 'test'):
        r = data[split]
        for name, d in r['contrasts'].items():
            values = [ds, split, r['n'], name, d['estimate'], d['low'], d['high'], *d['by_seed']]
            rows['interactions'].append(dict(zip(FIELDS['interactions'].split(), values, strict=True)))
            text.append(f"| {split} | {name} | {d['estimate']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}] |")
    text.append('')


def write():
    # Legacy flock workers left a permanent report.lock inode.
    with claim('report-write', blocking=True):
        rows = {name: [] for name in FIELDS}
        text = ['# Paired No-SSD ablation', '', *('- ' + s for s in lines()), '',
                'Native MAE differences average three paired seeds per clip before 5,000 paired '
                'source-video bootstrap draws. Positive gain favors the No-SSD arm over its reference. '
                'V3 and B1 denote the archived SSD runs.', '',
                'Delta_SSD equals the B1 minus OnePass gap with SSD minus the same gap without SSD. '
                'A positive value indicates a larger OnePass advantage under SSD.', '']
        for ds in DATA:
            append_interaction(rows, text, ds)
            for arm in ARMS:
                append_arm(rows, text, ds, arm)
        for key, fields in FIELDS.items():
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=fields.split(), lineterminator='\n')
            w.writeheader()
            w.writerows(rows[key])
            publish(key + '.csv', buf.getvalue())
        publish('report.md', '\n'.join(text) + '\n')


if __name__ == '__main__':
    write()
    print(ROOT / 'report.md')
