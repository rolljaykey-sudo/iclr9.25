"""One GPU, no training. Reuse the exact Qwen donor order and locked Llama readout."""
import gc
import os
from pathlib import Path

import numpy as np
import torch
from acl_p0 import models
from comor_v2.stage2.data import PreparedDataset
from . import OUT, swaps
from .common import (ACL, ROLES, SEEDS, SMALL, align, artifact, backbone, checkpoint,
                     claim, data, donor, export, gpu, npz, protocol_check, read, readout,
                     require, save, sc, scale, sha, source, tr, verify, write)

DEST = OUT / 'llama_swaps'


def replace(row, other, mode):
    changed = dict(row, quality=row['quality'].clone())
    for j, name in enumerate(('audio', 'vision')):
        if 'AV'[j] in mode:
            for key in (name, name+'_lengths'):
                changed[key] = other[key]
            changed['quality'][j] = other['quality'][j]
    return changed


@torch.inference_mode()
def infer(model, rows, plan, collate, ds, ctx, device, batch_size=8):
    order = np.argsort([len(row['raw_text']) for row in rows], kind='stable')
    align(plan, [row['id'] for row in rows])
    out = {k: plan[k] for k in ('ids', 'ix', 'donor', 'y')}
    out['weights'] = np.asarray(ctx['static_simplex'][3], dtype=np.float64)
    for mode in ('clean', 'A', 'V', 'AV'):
        blocks = []
        for start in range(0, len(order), batch_size):
            subset = order[start:start+batch_size]
            batch = [replace(rows[i], rows[plan['donor'][i]], mode) for i in subset]
            result = model(tr._on_device(collate(batch), device))
            require(result['presence'].all().item(), 'Incomplete swap')
            blocks.append(torch.stack([torch.cat((result[r]['score'][:, None],
                                                  result[r]['logits']), 1)
                                       for r in ROLES], 1).float().cpu().numpy())
        h = np.concatenate(blocks)[np.argsort(order)]
        tab = dict(presence=np.ones((len(rows), 2), bool), quality=np.ones((len(rows), 2)))
        for j, r in enumerate(ROLES):
            tab[r], tab['logits_'+r] = h[:, j, 0], h[:, j, 1:]
        # Calibrate logits and combine scalars in float64 as in acl_p0.assess.
        scores, code = sc.matrix(tab, ds, 'llama', ctx)
        require((code == 3).all(), 'Incomplete readout')
        out[mode] = np.column_stack((scores, (scores*out['weights']).sum(1)))*scale(ds)
    return out


def resume(path, inputs):
    marker = path.with_suffix('.json')
    if not marker.exists():
        return None
    meta = read(marker)
    require(meta['inputs'] == inputs, f'Stale inputs for {path}')
    return npz(verify(path, meta['sha256']))


def run_dataset(ds, tok, device, rows, props):
    root = ACL/'llama/v3'/ds
    assessment = root/'assess/0'
    ctx = readout(root)['context']['full']
    src = source(ds, 'test', 'G')
    z = src.labels.astype(float)/scale(ds)
    ref = align(npz(artifact(assessment, 'test.npz')), src.ids, z, seeds=True)
    presence = np.column_stack([src.sequences[m].index[:, 2]>0 for m in ('audio','vision')])
    collate = models.collator('llama', 'v3', ds, tok)
    model = None
    for i, seed in enumerate(SEEDS):
        plan, digest = donor(ds, seed, src.ids, z, presence)
        raw = align(npz(artifact(assessment, f'test_{seed}.npz')), src.ids, z=None, presence=presence)
        scores, codes = sc.matrix(raw, ds, 'llama', ctx)
        fused = (scores*np.asarray(ctx['static_simplex'])[codes]).sum(1)
        np.testing.assert_allclose(fused, ref['full'][i], atol=1e-12, rtol=0)
        path = DEST/f'{ds}_{seed}.npz'
        inputs = dict(ds=ds, seed=seed, donor_sha256=digest, code=sha(Path(__file__)),
                      checkpoint=sha(artifact(root/'deploy'/str(seed), 'checkpoint.pt')),
                      readout=sha(assessment/'readout.json'), test=sha(assessment/'test.npz'))
        result = resume(path, inputs)
        fresh = result is None
        if fresh:
            tr._seed(seed)
            if model is None:
                model = models.build('llama', 'v3', ds, tok, device).eval()
            cp = checkpoint(root, seed)
            tr._restore(model, cp['weights'])
            dataset = PreparedDataset(src, cp['statistics'], plan['ix'], labels=False)
            result = infer(model, list(dataset), plan, collate, ds, ctx, device)
            result.update(inputs, job=os.environ.get('SLURM_JOB_ID', 'local'))
        for key in ('ids','ix','donor','y'):
            np.testing.assert_array_equal(result[key], plan[key])
        np.testing.assert_array_equal(result['weights'], ctx['static_simplex'][3])
        detail, prop = swaps.audit(result, result['weights'], ds, seed, 'Llama OnePass')
        prop['mean_clean_archive_diff'] = abs(result['clean'][:, -1]-fused[plan['ix']]*scale(ds)).mean()
        if fresh:
            data.save_npz(path, **result)
            save(path.with_suffix('.json'), dict(inputs=inputs, sha256=sha(path)))
        rows.extend(detail)
        props.append(prop)
        print('Computed' if fresh else 'Verified', path, prop, flush=True)


@torch.no_grad()
def main():
    device = gpu()
    protocol_check()
    backbone('llama')
    tok = models.tokenizer('llama')
    rows, props = [], []
    for ds in SMALL:
        run_dataset(ds, tok, device, rows, props)
        gc.collect()
        torch.cuda.empty_cache()
    export('llama_swaps', rows)
    export('llama_prop2', props)
    write('llama_report.md', '# Llama OnePass donor interventions\n\n'
          'A, V and AV show fused MAE changes from clean averaged over three seeds. '
          'AV2 is unavailable. Maxima cover all complete clips and seeds. '
          'All included branches shifted. Readout and residual calculations use float64.\n\n'
          + swaps.summarize(rows, props)+'\n')


if __name__ == '__main__':
    with claim('llama_swaps'):
        main()
