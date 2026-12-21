"""One RTX 3090 session. Interleave all paths over the same resident inputs."""
from copy import deepcopy
from functools import partial
import gc
import os
from time import perf_counter

import numpy as np
import torch
from acl_p0 import models
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3_v3 import model as base
from mca_control.model import MCADirect, make_mca_collator
from p0v3.bench import Benchmark, Flops
from p0v3.controls import configure

from .common import (ACL, CHECKED, DIRECT, P0, SMALL, V3, backbone, checkpoint, claim,
                     export, gpu, pr, protocol_check, read, require, save, source, tr, verify)

SEED = 1111
METHODS = ('IndependentText', 'B1', 'OnePass', 'OnePassDirect', 'Batch4', 'SharedKV')
BATCHES = (1, 4, 8)


def select(ds, indices, lengths):
    """Stable P0 quartiles or nested batches starting at each long bucket's median."""
    indices, lengths = np.asarray(indices), np.asarray(lengths)
    require(len(set(indices)) == len(lengths) == len(indices), 'Invalid length index')
    order = np.argsort(lengths, kind='stable')
    ids, n = indices[order], lengths[order]
    groups = {}
    if ds in SMALL:
        for q in (25, 50, 75):
            groups[f'q{q}'] = ids[int(len(ids)*(q/100)):]
    else:
        require(ds == 'mosei', ds)
        for a, b in ((40,64), (65,128)):
            pool = ids[(n>=a) & (n<=b)]
            start = max(0, min(len(pool)//2, len(pool)-max(BATCHES)))
            groups[f'tokens_{a}_{b}'] = pool[start:]
    for name, group in groups.items():
        require(len(group) >= max(BATCHES), f'Too few complete clips in {name}')
        for size in BATCHES:
            yield name, group[:size]


def validation_groups(ds, tok):
    src = source(ds, 'valid', 'G')
    complete = np.flatnonzero(np.column_stack([s.index[:, 2]>0 for s in src.sequences.values()]).all(1))
    lengths = [len(tok.encode(src.raw_text[i], add_special_tokens=False)) for i in complete]
    for name, indices in select(ds, complete, lengths):
        if ds in SMALL:
            archived = read(verify(P0/'efficiency'/ds/f'{name}_b{len(indices)}.json'))
            require(archived['seed'] == SEED and archived['ids'] == [src.ids[i] for i in indices]
                    and archived['word_counts'] == [min(128, lengths[np.searchsorted(complete, i)]) for i in indices],
                    f'Changed validation group {name}')
        yield src, name, indices


def paths(core, ds, prompt, device, bundles):
    """Share only frozen decoder tensors. Each method keeps its own modules and adapters."""
    require(not any(p.requires_grad for p in core.parameters()), 'Expected a frozen backend')
    shared = {id(p): p for p in core.parameters()}
    def backend():
        return deepcopy(core, shared.copy())
    def multimodal(cls):
        return cls(backend(), ds, prompt_ids=prompt, split_at=max(1, len(core.layers)-4),
                   refresh_at=len(core.layers)//2)
    systems = dict(IndependentText=models.TextOnly(backend(), ds),
                   B1=configure(multimodal(base.OnePassModelV3), 'B1'),
                   OnePass=multimodal(base.OnePassModelV3),
                   OnePassDirect=multimodal(MCADirect))
    for key, model in systems.items():
        model.to(device).eval()
        if key in bundles:
            tr._restore(model, bundles[key]['weights'])
        model.requires_grad_(False)
    return systems


def load(ds):
    bundles = {}
    for key, path in [('IndependentText', ACL/'qwen/text'), ('OnePass', V3),
                      ('B1', P0/'B1'), ('OnePassDirect', DIRECT)]:
        if ds=='mosei' and key in ('B1','OnePassDirect') and not (path/ds/'deploy/1111').exists():
            continue
        bundles[key] = checkpoint(path/ds, SEED)
    for key in ('B1', 'OnePassDirect'):
        if key in bundles:
            for m in base.MODALITIES:
                a, b = (bundles[k]['statistics'][m] for k in ('OnePass',key))
                require(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a), key)
    return bundles


def calls(systems, tok, ds, batch, device):
    profile = pr.DATASETS[ds]['profile']
    raw = base.make_collator(tok, profile)(batch)
    direct = make_mca_collator(tok, profile)(batch)
    texts = [dict(id=r['id'], raw_text=r['raw_text']) for r in batch]
    text = models.collator('qwen', 'text', ds, tok)(texts)
    for other in (direct, text):
        require(raw['id']==other['id'] and torch.equal(raw['n_words'], other['n_words']), 'Input mismatch')
        require(torch.equal(raw['input_ids'][:, :raw['clean_width']],
                            other['input_ids'][:, :raw['clean_width']]), 'Text mismatch')
    if ds=='mosei':
        require((raw['n_replay']==32).all() and (raw['n_words']>32).all(), 'Expected partial replay')
    bench = Benchmark(systems['OnePass'], raw, device)
    run = dict(IndependentText=partial(systems['IndependentText'], tr._on_device(text, device)),
               B1=partial(systems['B1'], bench.raw),
               OnePassDirect=partial(systems['OnePassDirect'], tr._on_device(direct, device)))
    for name in ('OnePass', 'Batch4', 'SharedKV'):
        run[name] = partial(bench, name)
    return run, raw


def measure(run, device):
    stats = {}
    for method in METHODS:
        with Flops() as count:
            out = run[method]()
        require(count.total > 1e11, method)
        for role in out.keys() - {'presence'}:
            require(all(torch.isfinite(out[role][key]).all() for key in ('score','logits')), method)
        del out
        stats[method] = dict(flops=count.total, ms=[], peak=0, extra=0)
    for method in METHODS:
        for _ in range(3):
            run[method]()
    torch.cuda.synchronize(device)
    rng = np.random.default_rng(20261213)
    for _ in range(10):
        for key in rng.permutation(METHODS):
            row = stats[key]
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            begin = perf_counter()
            out = run[key]()
            torch.cuda.synchronize(device)
            row['ms'].append((perf_counter()-begin)*1e3)
            peak = torch.cuda.max_memory_allocated(device)
            row['peak'] = max(row['peak'], peak)
            row['extra'] = max(row['extra'], peak-before)
            del out
    return stats


def format_rows(stats, meta, synthetic):
    baseline = float(np.median(stats['OnePass']['ms']))
    for method in METHODS:
        r = stats[method]
        ms = float(np.median(r['ms']))
        require(ms > 0 and baseline > 0, method)
        yield dict(**meta, method=method, synthetic_weights=method in synthetic, median_ms=ms,
                   p95_ms=float(np.percentile(r['ms'], 95)), clips_per_sec=meta['batch']*1000/ms,
                   ratio_vs_onepass=ms/baseline, speedup_over_onepass=baseline/ms,
                   flops=r['flops'], TFLOPs=r['flops']/1e12,
                   peak_MiB=r['peak']/2**20, extra_MiB=r['extra']/2**20)


def bench_dataset(core, tok, ds, device, session, rows, details):
    tr._seed(SEED)
    bundles = load(ds)
    prompt = tok.encode(base.TEXT_PROMPTS[pr.DATASETS[ds]['profile']], add_special_tokens=False)
    systems = paths(core, ds, prompt, device, bundles)
    synthetic = sorted(systems.keys()-bundles.keys())
    for src, bucket, ix in validation_groups(ds, tok):
        dataset = PreparedDataset(src, bundles['OnePass']['statistics'], ix, labels=False)
        run, raw = calls(systems, tok, ds, list(dataset), device)
        stats = measure(run, device)
        n = raw['n_words'].tolist()
        meta = dict(dataset=ds, bucket=bucket, batch=len(ix), min_tokens=min(n), max_tokens=max(n), **session)
        details.append(dict(**meta, ids=raw['id'], word_counts=n, synthetic=synthetic, methods=stats))
        rows.extend(format_rows(stats, meta, synthetic))
        print(ds, bucket, len(ix), {k:round(np.median(v['ms']),2) for k,v in stats.items()}, flush=True)
        del run


@torch.no_grad()
def main():
    device = gpu()
    protocol_check()
    backbone('qwen')
    session = dict(job=os.environ.get('SLURM_JOB_ID', 'local'), seed=SEED, gpu=torch.cuda.get_device_name(device))
    tok = models.tokenizer('qwen')
    core = base.load_backend(base.BACKBONE, device)
    rows, details = [], []
    for ds in (*SMALL, 'mosei'):
        bench_dataset(core, tok, ds, device, session, rows, details)
        gc.collect()
        torch.cuda.empty_cache()
    require(len(rows)==144, 'Incomplete profile')
    save('profile_clean.json', dict(**session, groups=details, input_sha256=CHECKED, warmups=3, reps=10))
    export('profile_clean', rows)


if __name__ == '__main__':
    with claim('profile_clean'):
        main()
