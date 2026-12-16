"""Hold the two-output calibration and mixing rule fixed across A and B.

This post-hoc stress test uses complete audio/video clips only, so there is
no confounding from different missing-sensor fallback rules. No fitting.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from decompose import SEEDS, CASES, check, decompose, intervals, pair_heads, read, write


def run(project, out):
    root = project / 'outputs_acl_p0'
    rows, params = [], []
    for bb, ds in CASES:
        scale = 1 if ds.startswith('sims') else 3
        f = root / bb / 'v3' / ds / 'assess' / '0' if bb == 'llama' else root / 'reference' / ds
        meta = json.loads((f / 'readout.json').read_text())
        ctx = meta.get('context', meta)
        a = root / bb / 'pair' / ds / 'assess' / '0'
        matched = ds in ('mosi', 'sims')
        a_ctx = json.loads((a / 'readout.json').read_text())['context'] if matched else None
        params.append(dict(backbone=bb, ds=ds, A=a_ctx, B=ctx['two'],
                           C={k:ctx['full'][k] for k in ('temperatures','kappa','static_simplex')}))
        if not matched:
            continue
        for split in ('valid', 'test'):
            tab = read(f / (split + '.npz'))
            ref = read(a / (split + '.npz'))
            np.testing.assert_array_equal(tab['ids'], ref['ids'])
            check(tab['z'], ref['z'])
            kept, arms = None, {'A':[], 'B':[]}
            for i, seed in enumerate(SEEDS):
                def path(folder):
                    if folder == f and bb == 'qwen':
                        parent = project / 'outputs_stage3_v3'
                        if split == 'test':
                            parent = parent / 'test_eval'
                        return parent / 'onepass_v3' / ds / 'deploy' / str(seed) / (split + '.npz')
                    if split == 'test':
                        return folder / f'test_{seed}.npz'
                    return folder.parents[1] / 'deploy' / str(seed) / 'valid.npz'
                for label, folder in [('A',a), ('B',f)]:
                    raw = read(path(folder))
                    np.testing.assert_array_equal(tab['ids'], raw['ids'])
                    keep = raw['presence'].all(1)
                    if kept is None:
                        kept = keep
                    np.testing.assert_array_equal(kept, keep)
                    arms[label].append(raw)
            z = tab['z'][kept]
            estimates = {}
            for locked, config in [('A', a_ctx['two']), ('B',ctx['two'])]:
                results = {}
                for model in ('A', 'B'):
                    predictions, weights = [], []
                    for i, raw in enumerate(arms[model]):
                        x, w = pair_heads(raw, config, tab['text'][i], scale)
                        predictions.append(x[kept])
                        weights.append(w[kept])
                    x, w = np.stack(predictions), np.stack(weights)
                    y = (x*w).sum(-1)
                    if model == locked:
                        check(y, (ref if model == 'A' else tab)['two'][:,kept])
                    results[model] = decompose(x, w, z, y, scale)
                qa, ja, ra = results['A']
                qb, jb, rb = results['B']
                estimates[locked, 'weighted_error_reduction'] = qa-qb
                estimates[locked, 'extra_cancellation'] = jb-ja
                estimates[locked, 'mae_reduction'] = ra-rb
                check(qa-qb+jb-ja, ra-rb)
            ids = tab['ids'][kept]
            lo,hi = intervals(ids,list(estimates.values()))
            for i, ((locked,term),v) in enumerate(estimates.items()):
                rows.append(dict(backbone=bb,ds=ds,split=split,comparison='A-B',
                                 readout_from=locked,component=term,complete_clips=len(ids),
                                 all_clips=len(kept),videos=len({s.partition('$_$')[0] for s in ids}),
                                 mean=v.mean(),lo=lo[i],hi=hi[i],
                                 **dict(zip(map(str, SEEDS),v.mean(1)))))
    out.mkdir(parents=True,exist_ok=True)
    write(out / 'fixed_readouts.csv',rows)
    (out / 'readout_parameters.json').write_text(json.dumps(params,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.project,args.out)
