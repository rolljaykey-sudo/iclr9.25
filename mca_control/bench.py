"""Interleaved, same-device inference on the exact archived P0 validation groups."""
import gc
import os
from time import perf_counter

import numpy as np
import torch

from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3 import training as tr
from comor_v2.stage3_v3 import model as base, prepared
from p0v3.bench import Benchmark, Flops, diff
from .common import (BENCH, DATA, V3, P0, PKG, folder, checkpoint, pr, read, save,
                     sha, verified)
from .model import MCADirect, make_mca_collator

METHODS = ('OnePass', 'MCA', 'SingleTAV', 'Batch4')


def measure(model, raw, direct, bundles, device):
    bench = Benchmark(model, raw, device)
    direct = tr._on_device(direct, device)
    # A single frozen 7B backbone fits on a 24 GiB card. Restore matching adapters,
    # heads, encoders and cues outside the synchronization/timing boundary.
    active = None

    def select(method):
        nonlocal active
        which = 'MCA' if method == 'MCA' else 'OnePass'
        if which != active:
            tr._restore(model, bundles[which]['weights'])
            active = which

    def call(method):
        if method == 'MCA':
            return MCADirect.forward(model, direct)
        return bench(method)

    select('OnePass')
    reference = call('OnePass')
    stats = {}
    for method in METHODS:
        select(method)
        with Flops() as count:
            out = call(method)
        delta = diff(reference, out)
        assert count.total > 1e11 and all(np.isfinite(v) for d in delta.values() for v in d.values())
        stats[method] = dict(ms=[], flops=count.total, diff=delta, peak=0, extra=0)
        del out
    del reference
    for method in METHODS:
        select(method)
        for _ in range(3):
            call(method)
    rng = np.random.default_rng(20261213)
    for _ in range(10):
        for method in rng.permutation(METHODS):
            select(method)
            row = stats[method]
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            start = perf_counter()
            result = call(method)
            torch.cuda.synchronize(device)
            row['ms'].append((perf_counter() - start) * 1e3)
            peak = torch.cuda.max_memory_allocated(device)
            row['peak'] = max(peak, row['peak'])
            row['extra'] = max(peak - before, row['extra'])
            del result
    return stats


@torch.no_grad()
def bench_dataset(ds, device, meta):
    root = V3 / ds / 'deploy' / '1111'
    bundles = dict(OnePass=tr._load(verified(root, 'checkpoint.pt')),
                   MCA=checkpoint((ds, 'deploy', 1111)))
    for modality in base.MODALITIES:
        a, b = (cp['statistics'][modality] for cp in bundles.values())
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    model = base.build_model(ds, device).eval()
    source = prepared(ds, 'valid')
    data = PreparedDataset(source, bundles['OnePass']['statistics'], labels=False)
    tok = base.load_tokenizer(base.BACKBONE)
    profile = pr.DATASETS[ds]['profile']
    v3 = base.make_collator(tok, profile)
    mca = make_mca_collator(tok, profile)
    both = [i for i in range(len(data)) if data[i]['presence'].all()]
    lengths = [len(tok.encode(source.raw_text[i], add_special_tokens=False)) for i in both]
    order = np.array(both)[np.argsort(lengths, kind='stable')]
    rows = []
    for q in (.25, .5, .75):
        start = int(len(order)*q)
        for b in (1, 4, 8):
            batch = [data[i] for i in order[start:start+b]]
            raw, direct = v3(batch), mca(batch)
            name = f'q{int(q*100)}_b{b}.json'
            archived = read(P0 / 'efficiency' / ds / name)
            assert archived['seed'] == 1111 and archived['ids'] == list(raw['id'])
            assert archived['word_counts'] == raw['n_words'].tolist() == direct['n_words'].tolist()
            metrics = measure(model, raw, direct, bundles, device)
            save(folder(BENCH) / ds / name, dict(**meta, ids=archived['ids'],
                 word_counts=archived['word_counts'], methods=metrics))
            for method, row in metrics.items():
                ms = float(np.median(row['ms']))
                rows.append(dict(dataset=ds, quantile=q, batch=b, method=method,
                    median_ms=ms, p95_ms=float(np.percentile(row['ms'], 95)),
                    clips_per_sec=1000*b/ms, peak_MiB=row['peak']/2**20,
                    extra_MiB=row['extra']/2**20, TFLOPs=row['flops']/1e12,
                    speedup_vs_v3=float(np.median(metrics['OnePass']['ms']))/ms,
                    gpu=meta['gpu']))
            print(ds, q, b, {r['method']: round(r['median_ms'], 2) for r in rows[-4:]}, flush=True)
    return rows


def run(device):
    dest = folder(BENCH)
    meta = dict(seed=1111, gpu=torch.cuda.get_device_name(device), job=os.environ.get('SLURM_JOB_ID', 'local'))
    rows, sources = [], {}
    for ds in DATA:
        for name, path in [('V3', V3 / ds / 'deploy' / '1111'),
                           ('MCA', folder((ds, 'deploy', 1111)))]:
            sources[f'{ds}/{name}'] = sha(path / 'fit.json')
        rows.extend(bench_dataset(ds, device, meta))
        gc.collect()
        torch.cuda.empty_cache()
    assert len(rows) == 72
    save(dest / 'fit.json', dict(**meta, rows=rows, source=sources, code=sha(PKG / 'bench.py'),
         sha256={str(p.relative_to(dest)): sha(p) for p in dest.glob('*/q*_b*.json')}))
