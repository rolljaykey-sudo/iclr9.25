"""Atomically regenerate the four ledgers and Markdown from committed receipts."""
import csv
import io
import statistics

from comor_v2.stage3.data import atomic_binary
from . import common as c, status

FIELDS = {
    'metrics': 'split n trainable mae sd seed_1111 seed_2222 seed_3333 Acc2 F1 selected at_cap',
    'comparisons': 'split baseline mae gain low high',
    'swaps': 'seed swap output delta_mae shift max_shift',
    'diagnostics': 'split component estimate low high',
}


def publish(name, content):
    with atomic_binary(c.ROOT / name) as stream:
        stream.write(content.encode('utf-8'))


def append(rows, text, cell):
    dest = c.folder(cell+c.ASSESS)
    if not (dest/'fit.json').exists():
        return
    result = c.read(dest/'fit.json')
    if result['cell'] != list(cell):
        raise ValueError(f'Incorrect assessment {dest}')
    for file in result['sha256']:
        c.verified(dest, file)
    meta = dict(track=cell[0], arm=cell[1], dataset=cell[2])
    text.extend(['## ' + ' / '.join(cell), '', f"{result['trainable']:,} trainable parameters.", ''])
    selected = result['selected']
    if selected:
        text.extend([f"Selected fold epochs {selected}. {result['at_cap']} of 5 reached epoch 12.", ''])
    text += ['| Split | MAE ± seed SD | Acc2 | F1 | Q | J | M | S |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('valid', 'test'):
        r = result[split]
        seeds = r['mae_by_seed']
        sd = statistics.stdev(seeds)
        rows['metrics'].append(dict(**meta, split=split, n=r['n'], trainable=result['trainable'],
            mae=r['mae'], sd=sd, Acc2=r['Acc2'], F1=r['F1'], selected='|'.join(map(str, selected)),
            at_cap=result['at_cap'] if selected else '', **dict(zip(('seed_'+str(s) for s in c.SEEDS), seeds))))
        parts = []
        for name in 'QJMS':
            values = r['diagnostics'][name]
            parts.append(f"{values['estimate']:.5f}")
            rows['diagnostics'].append(dict(**meta, split=split, component=name, **values))
        text.append(f"| {split} | {r['mae']:.5f} ± {sd:.5f} | {r['Acc2']:.4f} | {r['F1']:.4f} | "
                    + ' | '.join(parts) + ' |')
        for ref, values in r['comparisons'].items():
            rows['comparisons'].append(dict(**meta, split=split, baseline=ref, **values))
    text.append('')
    for seed, modes in result['swaps'].items():
        for mode, stats in modes.items():
            for j, output in enumerate((*c.ROLES, 'Static_Simplex')):
                rows['swaps'].append(dict(**meta, seed=seed, swap=mode, output=output,
                                          **{k: v[j] for k, v in stats.items()}))
    if result['swaps']:
        text.extend(['Donor checks passed. See swaps.csv for shifts by output and seed.', ''])


def write():
    with c.claim('report-write', blocking=True):
        rows = {key: [] for key in FIELDS}
        text = ['# ACL revision experiments', '',
                'Gain is reference MAE minus experiment MAE in native units. The 95% intervals use '
                '5,000 source-video draws with seed 20261213 after averaging paired seeds per clip. '
                'T denotes independent text at the original cap. References use the same backbone.', '',
                'Q measures weighted branch error and J measures cancellation. M measures magnitude '
                'error and S measures wrong-sign cost. MAE equals Q − J and M + S.', '',
                '## Progress and paired gains', '', *('- '+s for s in status.lines()), '']
        for cell in c.cells():
            append(rows, text, cell)
        for key, fields in FIELDS.items():
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=['track', 'arm', 'dataset', *fields.split()],
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows[key])
            publish(key+'.csv', buf.getvalue())
        publish('report.md', '\n'.join(text)+'\n')


if __name__ == '__main__':
    write()
    print(c.ROOT/'report.md')
