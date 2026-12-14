"""Paired post-hoc contrasts of committed predictions, without model imports or fitting."""
import numpy as np
from .report import ROOT, BASE, DATA, ARMS, DISPLAY, SEEDS, table, atomic, get, writecsv, hash_file, readcsv

CHECK = ROOT.parent.parent / 'reports' / 'comor_v3_check_20261213'
PAIRS = [
    ('B3', 'B4', 'Four full-input queries vs. dedicated text head with three full-input queries'),
    ('B4', 'CoMoR-OnePass', 'Three full-input multimodal queries vs. coalition-masked queries with text head retained'),
    ('C3', 'CoMoR-OnePass', 'Cross-modal access opened for TA and TV queries'),
    ('D1', 'D2', 'Unblocked vs. blocked text K/V gradients under continuous joint training'),
    ('D3', 'CoMoR-OnePass', 'Unblocked vs. blocked text K/V gradients under two-stage text freezing'),
    ('D1', 'D3', 'Continuous joint training vs. two-stage text freezing with K/V gradients enabled'),
    ('D2', 'CoMoR-OnePass', 'Continuous joint training vs. two-stage text freezing with K/V gradients blocked'),
]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def ci(ids, delta):
    # Exact grouping, random stream and micro-average convention used for the main results.
    parts = [s.partition('$_$') for s in ids]
    assert all(a and b and c for a, b, c in parts)
    groups = np.unique([p[0] for p in parts], return_inverse=True)[1]
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(20261213)
    idx = rng.integers(len(sizes), size=(5000, len(sizes)))
    return np.quantile(sums[idx].sum(1) / sizes[idx].sum(1), [.025, .975])


def comparisons(ds, out, diversity):
    err = {}
    scale = {'mosi': 3., 'sims': 1.}[ds]
    for a in ARMS:
        d = ROOT / a / ds / 'assess' / '0'
        if not (d / 'fit.json').exists():
            continue
        row = get(d / 'fit.json')
        assert row['results'] == hash_file(d / 'test_results.npz')
        h = load(d / 'test_results.npz')
        assert h['seeds'].tolist() == SEEDS
        if not err:
            ids, z, ref = h['ids'], h['z'], h['reference']
            full = h['presence'].all(1)
            err['CoMoR-OnePass'] = abs(ref[:, :, -1] - z) * scale
            diversity.append(diversity_row(ds, 'CoMoR-OnePass', ref, z, full))
        for k, m in [('ids', ids), ('z', z), ('reference', ref)]:
            assert np.array_equal(h[k], m)
        assert np.array_equal(full, h['presence'].all(1))
        stats = diversity_row(ds, a, h['pred'], z, full)
        diversity.append(stats)
        assert np.isclose(stats['mean_corr'], np.array(row['test']['rho'])[np.triu_indices(4, 1)].mean())
        err[a] = abs(h['pred'][:, :, -1] - z) * scale
        assert abs(err[a].mean() - row['test']['mae']) < 1e-10
        assert np.allclose(ci(ids, (err[a] - err['CoMoR-OnePass']).mean(0)), row['test']['ci'], rtol=0, atol=1e-10)
    for left, right, title in PAIRS:
        if left not in err or right not in err:
            continue
        delta = err[left] - err[right]
        lo, hi = ci(ids, delta.mean(0))
        out.append(dict(dataset=ds, first=left, second=right, change=title, delta=delta.mean(), lo=lo, hi=hi,
                        **{'seed_' + str(s): v for s, v in zip(SEEDS, delta.mean(1))}))


def diversity_row(ds, arm, pred, z, full):
    errors = abs(pred[:, full, :4] - z[full][None, :, None])
    values = [np.corrcoef(e.T)[np.triu_indices(4, 1)].mean() for e in errors]
    return dict(dataset=ds, arm=arm, n=int(full.sum()), mean_corr=np.mean(values),
                **{'seed_' + str(s): v for s, v in zip(SEEDS, values)})


def perturbations(ds, out):
    assert get(BASE / ds / 'readouts' / 'fits.json')['routers']['R_CU']['alpha'] == 0.
    original = [load(CHECK / f'{ds}_{s}.npz') for s in SEEDS]
    for s, h in zip(SEEDS, original):
        assert h['roles'].tolist() == ['T', 'TA', 'TV', 'TAV', 'R_CU'] and h['seed'] == s
        assert np.allclose(h['weights'], original[0]['weights'])
        assert np.allclose(h['clean'][:, :4] @ h['weights'], h['clean'][:, 4])
    for arm in ('CoMoR-OnePass', 'C1', 'C2', 'C3'):
        d = ROOT / arm / ds / 'assess' / '0'
        if arm != 'CoMoR-OnePass' and not (d / 'fit.json').exists():
            continue
        records = original if arm == 'CoMoR-OnePass' else [load(d / f'swap_{s}.npz') for s in SEEDS]
        for h, old in zip(records, original):
            for k in ('ids', 'y', 'donor'):
                assert np.array_equal(h[k], old[k]) and np.array_equal(h[k], original[0][k])
        ids = records[0]['ids']
        y = records[0]['y']
        for mode in ('A', 'V', 'AV'):
            for j, branch in enumerate(('T', 'TA', 'TV', 'TAV', 'static')):
                clean, swap = [np.stack([h[m][:, j] for h in records]) for m in ('clean', mode)]
                delta = (abs(swap - y) - abs(clean - y)).mean(0)
                lo, hi = ci(ids, delta)
                out.append(dict(dataset=ds, arm=arm, n=len(ids), mode=mode, branch=branch,
                    mean_shift=abs(swap - clean).mean(), max_shift=abs(swap - clean).max(),
                    delta_mae=delta.mean(), lo=lo, hi=hi))
    return original[0]['weights']


def run():
    pairs, swaps, ws, diversity = [], [], {}, []
    for ds in DATA:
        comparisons(ds, pairs, diversity)
        ws[ds] = perturbations(ds, swaps)
    writecsv('error_correlations.csv', diversity)
    writecsv('paired_controls.csv', pairs)
    writecsv('swap_summary.csv', swaps)
    txt = [
        '# Modality Reliance, Branch Diversity, and Paired Contrasts',
        '',
        'The analyses below examine saved test-set predictions on **CMU-MOSI** and **CH-SIMS** across `CoMoR-OnePass` and the ten retrained controls summarized in [report.md](report.md).',
        '',
        '## Static Simplex Weights and Output Subsets',
        '',
        'On both datasets, cross-validated dynamic routing assigned zero weight to the residual gate (`alpha = 0`), reducing `CoMoR-OnePass` to a static convex combination of its four calibrated coalition heads. The table below lists the out-of-fold simplex weights active when both audio and visual streams are present. Because every coalition branch conditions on the text transcript, the weight assigned to `T` alone does not measure total reliance on text.',
        '',
        *table(['Dataset', 'T', 'TA', 'TV', 'TAV'], [[DISPLAY[d], *[f'{x:.2%}' for x in w]] for d, w in ws.items()]),
    ]
    subsets = readcsv(ROOT / 'selected_subsets.csv')
    txt += [
        'Holding the trained `CoMoR-OnePass` branch predictions fixed and refitting static simplex weights on training out-of-fold predictions over selected subsets illustrates how the multimodal heads complement `T` at readout time (positive differences indicate higher test error than the full four-head simplex):',
        '',
        *table(['Dataset', 'Retained outputs', 'Test MAE', 'Subset minus full MAE', '95% CI'], [
            [DISPLAY[r['dataset']], r['subset'], f"{float(r['mae']):.5f}", f"{float(r['gain_full']):+.5f}",
             f"[{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]"] for r in subsets
            if r['split'] == 'test' and r['group'] == 'all' and r['subset'] in ('T', 'T+TAV', 'TV+TAV', 'T+TA+TV', 'T+TA+TV+TAV')]),
        '## Cross-Video Audio-Visual Permutations',
        '',
        'To test whether `CoMoR-OnePass` relies on clip-aligned acoustic and visual evidence rather than treating non-verbal tokens as a static bias, we replaced audio, video, or both streams on complete-modality test clips with donor sequences drawn from different source videos while keeping the transcript unchanged. All shifts and MAE deltas are measured against unpermuted predictions from the same execution path.',
        '',
        *table(['Dataset', 'Clips', 'Replaced input', 'Mean abs. prediction shift', 'MAE increase', '95% CI'], [
            [DISPLAY[r['dataset']], r['n'], dict(A='Audio', V='Video', AV='Audio and video')[r['mode']],
             f"{r['mean_shift']:.5f}", f"{r['delta_mae']:+.5f}", f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"]
            for r in swaps if r['arm'] == 'CoMoR-OnePass' and r['branch'] == 'static']),
        'The same donor swaps also verify cross-modal branch isolation: in `CoMoR-OnePass`, replacing video leaves `TA` numerically unchanged (`0.000000`) and replacing audio leaves `TV` unchanged (`0.000000`), whereas relaxing the block-structured mask in `C1`–`C3` induces non-trivial cross-modal shifts in both branches. Whether strict branch isolation lowers fused test error is a separate empirical question addressed by the test-MAE comparisons in [report.md](report.md).',
        '',
    ]
    idx = {(r['dataset'], r['arm'], r['mode'], r['branch']): r for r in swaps}
    txt += table(['Dataset', 'Architecture', '`TA` shift under video swap', '`TV` shift under audio swap'], [
        [DISPLAY[ds], a, *[f"{idx[ds, a, m, b]['mean_shift']:.6f}" for m, b in [('V', 'TA'), ('A', 'TV')]]]
        for ds in DATA for a in ('CoMoR-OnePass', 'C1', 'C2', 'C3') if (ds, a, 'A', 'TV') in idx])
    txt += [
        '[Per-branch swap shifts and bootstrap intervals](swap_summary.csv)',
        '',
        '## Pairwise Branch Error Correlation',
        '',
        'On complete-modality test clips, we computed pairwise Pearson correlations among the per-clip absolute errors `|y_hat - y|` of the four output slots across all six branch pairs and averaged across the three deployment seeds. Lower correlation indicates less synchronous error magnitudes across branches—most notably on CH-SIMS, where `CoMoR-OnePass` (`0.674`) and `C3` (`0.684`) exhibit substantially more diverse branch errors than four unmasked `TAV` queries (`B3`, `0.946`) or a text head paired with three `TAV` queries (`B4`, `0.785`). Error diversity alone, however, does not guarantee a commensurate reduction in fused MAE.',
        '',
        *table(['Dataset', 'Architecture', 'Clips', 'Mean pairwise error correlation'], [
            [DISPLAY[r['dataset']], r['arm'], r['n'], f"{r['mean_corr']:.3f}"]
            for r in diversity if r['arm'] in ('CoMoR-OnePass', 'B3', 'B4', 'C3')]),
        '[Seed-level pairwise error correlations](error_correlations.csv)',
        '',
        '## Paired Control Contrasts',
        '',
        'Differences below report `MAE(first) - MAE(second)`, so positive values favor the second model in each pair. Note that `B3 - B4` simultaneously varies clean-text supervision, query count, and text gradient routing, while contrasts between continuous training and stage-two freezing also change total text-supervision epochs.',
        '',
        *table(['Dataset', 'Contrast', 'Architectural / training factor', 'MAE difference', '95% CI'], [
            [DISPLAY[r['dataset']], r['first'] + ' - ' + r['second'], r['change'], f"{r['delta']:+.5f}", f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"] for r in pairs]),
        '[Per-seed paired differences](paired_controls.csv)',
        '',
        'All paired contrasts above are post-hoc analyses computed by averaging per-clip error differences across the three deployment seeds and drawing 5,000 source-video-clustered bootstrap resamples (conditioned on fixed training seeds and donor pairings, without multiplicity adjustment).',
        '',
    ]
    atomic('evidence.md', '\n'.join(txt))


if __name__ == '__main__':
    run()
