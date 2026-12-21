"""Complete-case mixed differences, evaluated on matched donor pairs."""
import numpy as np

from .common import ROLES, require, table


def audit(out, weights, ds, seed, model, repeat=None):
    w = np.asarray(weights, dtype=float)
    require(w.shape == (4,) and min(w) >= 0 and abs(w.sum()-1) < 1e-12, 'Invalid simplex')
    y = out['y'][:, None]
    clean = out['clean']
    meta = dict(dataset=ds, model=model, seed=seed, n=len(y))
    rows = []
    modes = {k: out[k] for k in ('clean', 'A', 'V', 'AV')}
    if repeat is not None:
        modes['AV2'] = repeat
    for mode, pred in modes.items():
        require(pred.shape == (len(y), 5) and np.isfinite(pred).all(), (meta, mode))
        np.testing.assert_allclose(pred[:, :4] @ w, pred[:, 4], rtol=0, atol=1e-12)
        if mode == 'clean':
            continue
        shift = abs(pred-clean)
        delta = abs(pred-y) - abs(clean-y)
        for j, role in enumerate((*ROLES, 'F')):
            excluded = j < 4 and not set(mode).intersection(role)
            maximum = shift[:, j].max()
            if j < 4:
                require(maximum == 0 if excluded else shift[:, j].mean() > 0,
                        (meta, mode, role, maximum))
            rows.append(dict(**meta, swap=mode, output=role, excluded=excluded,
                             mean_shift=shift[:, j].mean(), max_shift=maximum,
                             max_excluded_shift=maximum if excluded else '',
                             delta_mae=delta[:, j].mean()))
    # AV2 alone has no matched A2 or V2 and cannot enter this contrast.
    interaction = clean - out['A'] - out['V'] + out['AV']
    residual = abs(interaction[:, 4] - w[3]*interaction[:, 3])
    require(residual.max() < 1e-12 and abs(interaction[:, :3]).max() < 1e-12, meta)
    prop = dict(**meta, w_TAV=w[3], mean_abs_I_TAV=abs(interaction[:, 3]).mean(),
                mean_abs_I_F=abs(interaction[:, 4]).mean(), max_abs_I_F=abs(interaction[:, 4]).max(),
                max_excluded_shift=max(r['max_shift'] for r in rows if r['excluded']),
                max_residual=residual.max())
    return rows, prop


def summarize(rows, props):
    summary = []
    for model, ds in dict.fromkeys((p['model'], p['dataset']) for p in props):
        current = [p for p in props if (p['model'], p['dataset']) == (model, ds)]
        result = dict(model=model, dataset=ds, n=current[0]['n'], w_TAV=current[0]['w_TAV'],
                      max_excluded_shift=max(p['max_excluded_shift'] for p in current),
                      max_residual=max(p['max_residual'] for p in current))
        for mode in ('A', 'V', 'AV', 'AV2'):
            part = [r for r in rows if (r['model'], r['dataset'], r['swap'], r['output'])
                    == (model, ds, mode, 'F')]
            result[mode] = float(np.mean([r['delta_mae'] for r in part])) if part else '—'
        summary.append(result)
    return table(summary, 'model dataset n A V AV AV2 w_TAV max_excluded_shift max_residual')
