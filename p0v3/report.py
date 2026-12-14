"""Rebuild the ablation report from committed artifacts only, without model or training dependencies."""
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
import hashlib, json, csv, io, tempfile, os, fcntl, sys
from importlib.util import find_spec
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1] / 'outputs_p0v3'
DATA = ['mosi', 'sims']
SEEDS = [1111, 2222, 3333]
ARMS = {
    'B1': 'Single full-input (`TAV`) prediction head',
    'B2': 'Four prediction heads sharing one full-input (`TAV`) hidden state',
    'B3': 'Four independent full-input (`TAV`) queries with role-split upper-layer LoRA',
    'B4': 'Dedicated clean text head (`T`) plus three full-input (`TAV`) queries',
    'C1': 'Standard lower-triangular causal attention mask with consecutive RoPE positions',
    'C2': 'CoMoR-OnePass clean-text edges and RoPE positions preserved; causal attention opened across the multimodal suffix',
    'C3': 'Cross-modal visibility opened solely for `TA` and `TV` queries across both audio and visual banks',
    'D1': 'Text `K/V` gradients enabled under continuous joint training (no stage-two text freeze)',
    'D2': 'Text `K/V` gradients blocked under continuous joint training (no stage-two text freeze)',
    'D3': 'Text `K/V` gradients enabled during stage one, with stage-two text freezing retained',
}
DISPLAY = dict(mosi='MOSI', mosei='MOSEI', sims='CH-SIMS', simsv2='SIMS-V2')
BASE = ROOT.parent / 'outputs_stage3_v3' / 'onepass_v3'


def get(f):
    return json.loads(f.read_text(encoding='utf-8'))


def readcsv(f):
    with f.open(encoding='utf-8', newline='') as h:
        return list(csv.DictReader(h))


def atomic(name, content):
    path = ROOT / name
    with tempfile.NamedTemporaryFile(dir=ROOT, mode='w', encoding='utf-8', newline='\n', delete=False) as h:
        h.write(content)
    os.replace(h.name, path)


def writecsv(name, rows):
    if not rows:
        return
    h = io.StringIO()
    w = csv.DictWriter(h, list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    atomic(name, h.getvalue())


def hash_file(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def table(headers, rows):
    def row(x):
        return '| ' + ' | '.join(map(str, x)) + ' |'
    return [row(headers), row(['---'] * len(headers)), *map(row, rows), '']


def run(verify=False):
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    completed = 0
    metrics = []
    grads = []
    curves = []
    swaps = []
    correction = []
    failures = []
    grid = {}
    for arm in ARMS:
        for ds in DATA:
            count = 0
            tags = {}
            for i in (*range(5), *SEEDS):
                kind = 'deploy' if i in SEEDS else 'oof'
                dir_ = ROOT / arm / ds / kind / str(i)
                note = dir_ / 'fit.json'
                if (dir_ / 'failure.json').exists():
                    failures.append(str(dir_.relative_to(ROOT)))
                if not note.exists():
                    continue
                d = get(note)
                assert d['identity']['arm'] == arm and d['identity']['dataset'] == ds and d['identity']['index'] == i
                assert len(d['history']) == d['identity']['clocks'][1]
                tags[str(i)] = hash_file(note)
                if verify:
                    assert d['identity']['clocks'] == get(BASE / ds / kind / str(i) / 'fit.json')['identity']['clocks']
                    for f, h in d['sha256'].items():
                        assert hash_file(dir_ / f) == h, dir_ / f
                count += 1
                if kind == 'deploy':
                    for e in d['history']:
                        if e['text_valid_mae'] is not None:
                            curves.append(dict(arm=arm, ds=ds, seed=i, epoch=e['epoch'], joint=e['joint'], text_valid_mae=e['text_valid_mae']))
                        for k, g in enumerate(e['grad']):
                            grads.append(dict(arm=arm, ds=ds, seed=i, epoch=e['epoch'], batch=k, **g))
            completed += count
            where = ROOT / arm / ds / 'assess' / '0'
            if (where / 'failure.json').exists():
                failures.append(str(where.relative_to(ROOT)))
            ready = (where / 'fit.json').exists()
            grid[arm, ds] = 'Evaluated' if ready else f'{count}/8'
            if not ready:
                continue
            report = get(where / 'fit.json')
            assert count == 8 and report['source'] == tags
            if verify:
                assert hash_file(where / 'test_results.npz') == report['results']
                assert hash_file(where / 'readout.json') == report['readout']
            test = report['test']
            assert len(test['mae_by_seed']) == 3
            metrics.append(dict(arm=arm, ds=ds, trainable=d['trainable'], valid=report['valid']['mae'],
                test=test['mae'], reference=test['reference_mae'], v3_gain=test['v3_gain'], lo=test['ci'][0], hi=test['ci'][1],
                net=test['net'], equal=test['equal_mae'], reference_equal=test['reference_equal_mae'],
                mean_pair_error_corr=mean(test['rho'][i][j] for i in range(4) for j in range(i)) if test['rho'] else None,
                **{f'slot_{i+1}': v for i, v in enumerate(test['columns_mae'][:4])},
                **{f'seed_{s}': v for s, v in zip(SEEDS, test['mae_by_seed'])}))
            correction.extend(readcsv(where / 'test_correction.csv'))
            for seed, record in report['swaps'].items():
                for mode, rec in record.items():
                    for j, branch in enumerate(['T', 'TA', 'TV', 'TAV', 'static']):
                        swaps.append(dict(arm=arm, ds=ds, seed=seed, mode=mode, branch=branch,
                            delta_mae=rec['delta_mae'][j], mean_shift=rec['shift'][j], max_shift=rec['max_shift'][j]))
    writecsv('comparisons.csv', metrics)
    writecsv('gradients.csv', grads)
    writecsv('text_curves.csv', curves)
    writecsv('perturbations.csv', swaps)
    writecsv('arm_correction.csv', correction)
    # The batch interpreter provides NumPy. Keep the basic progress report usable without it.
    if find_spec('numpy') is not None and (verify or not (ROOT / 'evidence.md').exists() or
            any((ROOT / r['arm'] / r['ds'] / 'assess' / '0' / 'fit.json').stat().st_mtime_ns >
                (ROOT / 'evidence.md').stat().st_mtime_ns for r in metrics)):
        from . import evidence
        evidence.run()

    complete_all = (completed == 160 and len(metrics) == 20 and not failures)
    lines = [
        '# CoMoR-OnePass Architecture Ablation Report (CMU-MOSI and CH-SIMS)',
        '',
        (
            'This report documents the complete results of 160 training runs and 20 held-out control evaluations '
            'comparing `CoMoR-OnePass` against ten structural and optimization baselines on **CMU-MOSI** '
            'and **CH-SIMS**. For each control-dataset cell, five source-video-grouped cross-validation folds and '
            'three deployment seeds (`1111`, `2222`, `3333`) were trained under the same fold assignments, random seeds, '
            'and two-stage epoch horizons as `CoMoR-OnePass`. Out-of-fold calibration and static simplex weights were fitted '
            'independently for every control using training-split predictions only, and test metrics are averaged '
            'across the three deployment seeds.'
        ),
        '',
    ]
    nav = []
    if (ROOT / 'findings.md').exists():
        nav.append('See [findings.md](findings.md) for an executive synthesis')
    if (ROOT / 'evidence.md').exists():
        nav.append('[evidence.md](evidence.md) for modality-swap interventions, inter-branch error correlations, and pairwise contrasts among controls')
    if nav:
        lines += [' and '.join(nav) + '.', '']
    if not complete_all:
        lines += [f'Run progress ({now}): {completed}/160 fits completed, {len(metrics)}/20 control evaluations finished.', '']
    if failures:
        lines += ['Pending failure records to inspect: ' + ', '.join(failures), '']

    lines += [
        '## Control Configurations',
        '',
        'Across the tables below, `T`, `TA`, `TV`, and `TAV` denote the text-only, text-audio, text-video, and full text-audio-video coalition branches, and `K/V` refers to the attention key and value states of the clean text prefix.',
        '',
    ]
    if complete_all:
        lines += table(['Control', 'Architectural / Training Variant'], [[a, ARMS[a]] for a in ARMS])
    else:
        lines += table(['Control', 'Architectural / Training Variant', *map(DISPLAY.get, DATA)],
                       [[a, ARMS[a], *[grid[a, d] for d in DATA]] for a in ARMS])

    if metrics:
        lines += [
            '## Retrained Controls and Static Fusion',
            '',
            'In the table below, `Delta` is defined as `Control Test MAE - CoMoR-OnePass Test MAE`, so positive values indicate lower error for `CoMoR-OnePass`. Confidence intervals are 95% paired percentile intervals over 5,000 resamples of test source videos. Controls on the same dataset share the same locked `CoMoR-OnePass` reference predictions.',
            '',
            *table(['Control', 'Dataset', 'Valid MAE', 'Test MAE', 'CoMoR-OnePass Test MAE', 'Delta', '95% CI'],
                   [[r['arm'], DISPLAY[r['ds']], *[f"{r[k]:.5f}" for k in ['valid', 'test', 'reference', 'v3_gain']],
                     f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"] for r in metrics]),
            '[Per-branch, equal-weight, and per-seed results](comparisons.csv) · [Polarity error-correction breakdown by control](arm_correction.csv)',
            '',
        ]
    if grads:
        grouped = defaultdict(list)
        for r in grads:
            grouped[r['arm'], r['ds']].append(r)
        gradrows = []
        for (a, d), group in grouped.items():
            cs = [x['cosine'] for x in group if x['cosine'] is not None]
            gradrows.append([a, DISPLAY[d], len(group), sum(x['multi'] == 0 for x in group),
                             f"{sum(v < 0 for v in cs)}/{len(cs)}" if cs else 'Undefined',
                             f"{mean(cs):+.3f}" if cs else 'Undefined'])
        lines += [
            '## Text-Branch LoRA Gradient Alignment',
            '',
            'During deployment runs, we recorded text-LoRA parameter gradients on 16 fixed training clips (partitioned into 4 micro-batches) immediately prior to the optimizer step at epoch 1, at the stage-one text-freeze boundary, and at the final trainable epoch whenever text remained unfrozen. Gradient vectors were computed separately for the text loss and the multimodal endpoint + polarity supervision (excluding `SoftMin`); cosine similarity is undefined when the multimodal gradient norm on text LoRA parameters is identically zero. Per-epoch text validation trajectories were logged solely as diagnostics and were never used for checkpoint selection.',
            '',
            *table(['Control', 'Dataset', 'Observed batches', 'Zero multimodal-gradient batches', 'Negative / defined cosines', 'Mean cosine'], gradrows),
            'Because the same four diagnostic batches are revisited across epochs and seeds, negative cosine counts indicate episodes of opposing update directions between text and multimodal losses during training, though these gradient snapshots alone do not determine test-set error.',
            '',
        ]
        grad_links = '[Batch-level gradient logs](gradients.csv) · [Epoch-by-epoch text validation MAE](text_curves.csv)'
        if swaps:
            grad_links += ' · [Cross-video modality swaps and branch shifts](perturbations.csv)'
        lines += [grad_links, '']
    elif swaps:
        lines += ['[Cross-video modality swaps and branch shifts](perturbations.csv)', '']

    if (ROOT / 'selected_subsets.csv').exists():
        subs = readcsv(ROOT / 'selected_subsets.csv')
        vals = {(r['dataset'], r['subset']): float(r['mae']) for r in subs if r['split'] == 'test' and r['group'] == 'all'}
        assert len(subs) == 120 and len(vals) == 30
        names = list(dict.fromkeys(r['subset'] for r in subs))
        for ds in DATA:
            v = get(BASE.parent / 'test_eval' / 'reports' / (ds + '.json'))['v3']['methods']['Static_Simplex']['native_mae']
            assert abs(vals[ds, names[-1]] - v) < 1e-7
        lines += [
            '## Fixed-Checkpoint Output Subsets (15 Combinations)',
            '',
            'Holding the trained `CoMoR-OnePass` checkpoints, temperature parameters, and branch score calibrations fixed, we refitted static convex weights on training out-of-fold predictions for all 15 non-empty subsets of `{T, TA, TV, TAV}`, collapsing duplicate fallback branches whenever a clip lacked audio or video sensors. Values show full test-set MAE (lower is better). Note that this experiment evaluates post-training readout selection rather than retraining with fewer branches.',
            '',
            *table(['Retained branches', *map(DISPLAY.get, DATA)], [[s, *[f"{vals[d, s]:.5f}" for d in DATA]] for s in names]),
            '[All splits and paired bootstrap intervals](selected_subsets.csv) · [Fitted OOF simplex weights](baseline/)',
            '',
        ]
        corr = readcsv(ROOT / 'selected_correction.csv')
        assert len(corr) == 12
        lines += [
            '## Sentiment Polarity Error Correction',
            '',
            'Following standard benchmark conventions, binary polarity on CMU-MOSI excludes neutral (`label == 0`) clips (`Non0`), whereas CH-SIMS includes all test clips with positive scores mapped to the positive class. The correction rate uses the number of `T`-head polarity errors as its denominator; the damage rate uses the number of correct `T`-head predictions; and net gain is expressed in percentage points (`pp`) across all evaluated clips in the stratum. The `Opposed` stratum on CH-SIMS comprises clips where the human unimodal text annotation and at least one unimodal audio or video annotation have strictly opposite signs (excluding zeros in that pair).',
            '',
            *table(['Dataset', 'Stratum', 'Clips', 'Correction rate', 'Damage rate', 'Net gain (pp)', '95% CI (pp)'],
                   [[DISPLAY[r['dataset']], 'All' if r['stratum'] == 'all' else 'Opposed', r['n'],
                     f"{float(r['correction']):.2%}", f"{float(r['damage']):.2%}",
                     f"{float(r['net']) * 100:+.2f}", f"[{float(r['lo']) * 100:+.2f}, {float(r['hi']) * 100:+.2f}]"]
                    for r in corr if r['split'] == 'test' and r['stratum'] in ('all', 'T_any_opposed')]),
            '[Per-seed correction and damage counts](selected_correction.csv)',
            '',
        ]
    perf = ROOT / 'selected_efficiency_summary.csv'
    if perf.exists():
        rows = readcsv(perf)
        assert len(rows) == 15 and len(readcsv(ROOT / 'selected_efficiency.csv')) == 90
        lines += [
            '## Inference Efficiency',
            '',
            'Latency benchmarks were run on a single RTX 3090 using deployment seed `1111` with pre-loaded GPU tensors, covering temporal modality encoders and all active readout heads while excluding tokenization, host-to-device transfer, and final scalar mixing. On each dataset, complete-modality validation clips were sorted by token length and sampled near the 25th, 50th, and 75th percentiles. Each execution strategy ran 3 warm-up passes followed by 10 randomly interleaved timed iterations; table entries report medians across the 6 dataset-quantile batches (peak memory and max score deviation report maxima). `Speedup vs. OnePass` is the median per-batch ratio `Method Latency / OnePass Latency`, so values above `1.000` indicate that `OnePass` is faster. FLOPs count executed dense GEMMs and convolutions (`2` FLOPs per multiply-add).',
            '',
            *table(['Batch', 'Execution path', 'Latency (ms)', 'Clips/s', 'Speedup vs. OnePass', 'Peak memory (MiB)', 'TFLOPs', 'Max score delta'],
                   [[r['batch'], r['method'], *[f"{float(r[k]):.3f}" for k in ['median_ms', 'median_clips_per_sec', 'speedup_of_onepass', 'max_peak_MiB', 'median_TFLOPs', 'max_score_delta']]] for r in rows]),
            '[Per-dataset timing breakdown](selected_efficiency.csv) · [Raw repeated benchmark observations](efficiency/)',
            '',
        ]
    if (ROOT / 'selected_fidelity.csv').exists():
        frows = readcsv(ROOT / 'selected_fidelity.csv')
        assert len(frows) == 10
        lines += [
            '### Numerical Consistency Across Execution Paths',
            '',
            'Using identical seed-`1111` weights at batch size `8` across all complete-modality validation clips, we compared unpacked or alternative execution schedules against `OnePass` (`SingleTAV` is compared against the `OnePass` `TAV` head; `Sequential`, `Batch4`, and `SharedKV` are compared against four-branch fused `OnePass`). Small deviations arise from bf16 reduction order across differing tensor shapes, all reported in native dataset units.',
            '',
            *table(['Dataset', 'Execution path', 'Clips', 'MAE delta', 'Mean abs. score shift', 'Max abs. score shift', 'Polarity flip rate'],
                   [[DISPLAY[r['dataset']], r['method'], r['n'], f"{float(r['delta_mae']):+.6f}", f"{float(r['mean_abs_shift']):.5f}",
                     f"{float(r['max_abs_shift']):.5f}", f"{float(r['polarity_flip']):.2%}"] for r in frows if r['method'] != 'OnePass']),
            '[Full validation numerical comparison](selected_fidelity.csv)',
            '',
        ]
    lines += [
        '## Scope and Attribution Limits',
        '',
        'Within the `B` series, `B1`–`B3` supervise only full-input (`TAV`) predictions without a dedicated clean-text loss (`B1` duplicates its single output across the four storage slots; `B2` attaches four separate heads to one shared hidden vector; `B3` and `B4` allocate mutually masked queries over a shared `TAV` text-replay span, with `B4` keeping `T` as a clean text head). Because parameter count, query layout, and auxiliary supervision co-vary across `B1`–`B4`, `C3` serves as the cleanest single-factor test of cross-modal attention isolation, whereas `C1` simultaneously alters RoPE position indexing. In the `D` series, `D1` and `D2` maintain text supervision at the terminal minimum learning rate once the original stage-one text decay schedule finishes.',
        '',
        'All ten controls were specified after baseline `CoMoR-OnePass` test scores had been sealed, though no test-split information entered model training, epoch selection, or readout fitting. Bootstrap intervals condition on the three trained deployment seeds and observed test videos without multiplicity adjustment, and native error magnitudes reflect different label ranges on CMU-MOSI (`[-3, 3]`) and CH-SIMS (`[-1, 1]`).',
        '',
    ]
    state = dict(updated=now, fits=completed, assessments=len(metrics), failures=failures, benchmark=perf.exists(),
                 checked=verify, complete=completed == 160 and len(metrics) == 20 and not failures and perf.exists() and (ROOT / 'selected_correction.csv').exists())
    atomic('report.md', '\n'.join(lines))
    atomic('status.json', json.dumps(state, indent=2) + '\n')
    print(state, flush=True)
    return state


if __name__ == '__main__':
    with (ROOT / 'locks' / 'report.lock').open('a+') as f:
        fcntl.lockf(f, fcntl.LOCK_EX)
        state = run('--verify' in sys.argv)
        if state['complete']:
            # No active selected tasks remain.
            (ROOT / 'pause').touch()
            if not (ROOT / 'verified.json').exists():
                if not state['checked']:
                    state = run(True)
                assert state['complete'] and state['checked']
                atomic('verified.json', json.dumps(state, indent=2) + '\n')
        if '--final' in sys.argv and not state['complete']:
            raise SystemExit(1)
