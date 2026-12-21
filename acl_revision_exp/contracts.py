"""CPU-only contracts using small decoders, synthetic fits and sealed inputs."""
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2Model

from comor_v2.stage3 import training as tr
from comor_v2.stage3_v3 import model as base, ROLES, prepared
from no_ssd_ablation.contracts import tiny, clip, collate, Tokenizer, synthetic_table
from . import common as c, fit, models, objective, scoring, assess, worker, report


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(471)
        c.ROOT.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=c.ROOT)
        self.addCleanup(tmp.cleanup)
        root = patch.object(c, 'ROOT', Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)

    def test_archives(self):
        c.check_base()
        c.verify_archive()
        missing = [cell + k for cell in c.cells(('v2_core',)) for k in c.FITS
                   if not c.archived(cell+k)]
        self.assertEqual([k[1:] for k in missing[:5]],
                         [(a, 'simsv2', 'oof', i) for a, i in
                          [('B1', 3), ('B1', 4), ('B3', 4), ('B4', 4), ('C3', 4)]])
        self.assertEqual(len(missing), 13)
        self.assertTrue(all(k[1] == 'Train2' for k in missing[5:]))
        for cell in c.cells(('v2_core', 'mosei_core')):
            ids = np.asarray(prepared(cell[2], 'train', 'T').ids)
            for k in c.FITS:
                ident = c.identity(cell+k)
                fit.indices(ids, ident)
                if cell[2] == 'mosei':
                    clocks = [[3,4], [4,5], [4,5], [5,6], [5,6]]
                    deploy = k[0] == 'deploy'
                    self.assertEqual(ident['clocks'], [4,5] if deploy else clocks[k[1]])
                    self.assertEqual(ident['seed'], k[1] if deploy else 12026+k[1])
                    self.assertEqual((ident['accumulation'], ident['microbatch']), (8,4))


    def test_references(self):
        for cell in [('mosei_core', 'Train2', 'mosei'), ('v2_core', 'C3', 'simsv2'),
                     *[('deep_ablate', 'B1_Direct_NoSSD', ds) for ds in ('sims', 'mosi')],
                     *c.cells(('text_cap12',))]:
            ds = cell[2]
            for split in ('valid', 'test'):
                ids, z, presence, refs = scoring.references(cell, split)
                labels = fit.at.source(ds, 'text', split)
                np.testing.assert_array_equal(ids, labels.ids)
                np.testing.assert_allclose(z, np.asarray(labels.labels).reshape(-1)/c.pr.DATASETS[ds]['scale'], atol=1e-7)
                self.assertTrue({'V3', 'Read-2', 'T'} <= refs.keys())
                if cell[0] == 'deep_ablate':
                    self.assertTrue({'B1', 'B4', 'OP_NoSSD', 'B1_NoSSD'} <= refs.keys())
                if cell[1] in ('C3', 'B1_Direct_NoSSD') and split == 'test':
                    for seed in c.SEEDS:
                        assess.donor_plan(ds, seed, ids)

    def test_parameters(self):
        cfg = Qwen2Config.from_pretrained(models.acl.QWEN, local_files_only=True)
        cfg._attn_implementation = 'eager'
        with torch.device('meta'):
            for ds, target in [('mosi', 20450000), ('sims', 20990000)]:
                def count(arm):
                    m = base.OnePassModelV3(Qwen2Model(cfg), ds, prompt_ids=[5, 6])
                    if arm:
                        models.configure(m, arm)
                    return sum(p.numel() for p in m.parameters() if p.requires_grad)
                op = count(None)
                large = count('B1_Large_NoSSD')
                nr = count('NoRefresh')
                print(ds, 'OnePass', op, 'Large', large, 'NoRefresh', nr)
                self.assertLess(abs(op-target), 10000)
                self.assertLessEqual(abs(large-op), 250000)
                self.assertEqual(count('B1_Direct_NoSSD'), count('B1'))
                if ds == 'mosi':
                    self.assertLess(abs(nr-9180000), 10000)


    def test_archive_rejects_damage(self):
        key = 'v2_core', 'B1', 'simsv2', 'oof', 0
        src, rec = c.receipt(key)
        path = c.folder(key)
        path.mkdir(parents=True)
        c.save(path/'fit.json', rec)
        (path/'held.npz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'digest'):
            c.receipt(key)
        rec['identity']['seed'] += 1
        c.save(path/'fit.json', rec)
        with self.assertRaisesRegex(ValueError, 'identity'):
            c.receipt(key)

    def test_swaps_and_firewall(self):
        batch = collate([clip(0, 128), clip(1, 3)])
        for arm in ('NoRefresh', 'Scalar_L1'):
            m = models.configure(tiny(checkpointing=True), arm).eval()
            if arm == 'NoRefresh':
                self.assertEqual(len(m.refresh), 0)
                self.assertEqual(sum(p.numel() for p in m.refresh.parameters()), 0)
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if 'up.weight' in name:
                        p.normal_(std=.04)
                results = {}
                for mode in ('clean', 'A', 'V', 'AV'):
                    b = dict(batch)
                    for letter, name in zip('AV', ('audio', 'vision')):
                        if letter in mode:
                            b[name] = b[name].flip(0)
                    h = m(b)
                    results[mode] = np.column_stack([h[r]['score'].numpy() for r in ROLES])
                    if mode == 'clean':
                        clean = h
                    for r in ROLES:
                        if not set(mode).intersection(r):
                            for k in h[r]:
                                self.assertTrue(torch.equal(clean[r][k], h[r][k]))
                assess.swap_metrics(arm, results, np.zeros(2))
            for freeze in (False, True):
                if freeze:
                    m.freeze_text()
                m.train()
                m.zero_grad(set_to_none=True)
                out = m(batch)
                sum(out[r]['score'].square().sum() for r in ROLES[1:]).backward()
                self.assertTrue(m.text_parameter_names())
                for n, p in m.named_parameters():
                    if n in m.text_parameter_names():
                        self.assertTrue(p.grad is None or not p.grad.count_nonzero(), n)
                        self.assertEqual(p.requires_grad, not freeze)
                for bank in m.bank:
                    self.assertGreater(bank.weight.grad.abs().sum(), 0.)

    def test_direct_and_large(self):
        from mca_control.model import build_mca_geometry
        b = collate([clip(0, 36), clip(1, 3)])
        width = b['clean_width']
        panel = dict(b, input_ids=b['input_ids'][:, :width+15])
        mask, pos = build_mca_geometry(panel, b['presence'])
        keep = [*range(width+9), width+13, width+14]
        for arm in c.DEEP[:2]:
            cell = 'deep_ablate', arm, 'mosi'
            m = models.configure(tiny(), arm)
            self.assertEqual(list(m.outputs), ['TAV'])
            self.assertEqual(m.cues.shape[:2], (1, 2))
            with patch.object(m, '_block', wraps=m._block) as run:
                out = m.eval()(b)
                self.assertTrue(all(out[r] is out['TAV'] for r in ROLES))
                if arm == c.DEEP[0]:
                    _, allowed, positions, _, x = run.call_args.args
                    self.assertEqual(x.shape[1], width+11)
                    self.assertTrue(torch.equal(allowed, mask[:, :, keep][:, :, :, keep]))
                    self.assertTrue(torch.equal(positions, pos[:, keep]))
            clocks = fit.vt._make_clocks(m, 1, {'T': 6, 'M': 12})
            with patch.object(fit.vt, 'sample_ssd', side_effect=AssertionError), \
                 patch.object(m, 'forward', wraps=m.forward) as forward:
                objective.step(cell, m.train(), [b], clocks, None, True)
                self.assertIsNone(forward.call_args.kwargs['ssd_actions'])
                self.assertEqual(clocks['M'].scheduler.last_epoch, 1)

    def test_loss_switches(self):
        b = collate([clip(0, 8), clip(1, 3)])
        z = b['labels'].float().reshape(-1)/3
        target = tr.histogram_targets(z)
        for arm in c.DEEP[2:]:
            m = models.configure(tiny(), arm)
            out = m(b)
            for role in ROLES:
                head = out[role]
                e, p = objective.terms(head, z, target, True, arm)
                if arm == 'Scalar_L1':
                    self.assertEqual(head['logits'].numel(), 0)
                    self.assertTrue(torch.equal(e, torch.nn.functional.smooth_l1_loss(
                        head['score'], z, beta=.1, reduction='none')))
                    self.assertTrue((p > 0).all())
                else:
                    val, pol = fit.vt._endpoint_terms(head, z, target, True)
                    self.assertTrue(torch.equal(e, val))
                    self.assertTrue(torch.equal(p, pol if arm == 'NoSoftmin' else torch.zeros_like(p)))
            clocks = fit.vt._make_clocks(m, 1, {'T': 6, 'M': 12})
            with patch.object(objective, 'sample_ssd', return_value=torch.zeros(2, dtype=torch.long)), \
                 patch.object(torch, 'logsumexp', wraps=torch.logsumexp) as soft, \
                 patch.object(objective, 'histogram_targets', wraps=tr.histogram_targets) as hl:
                objective.step(('deep_ablate', arm, 'mosi'), m, [b], clocks, None, True)
                self.assertEqual(soft.call_count, int(arm != 'NoSoftmin'))
                self.assertEqual(hl.call_count, int(arm != 'Scalar_L1'))
            if arm == 'NoPolarity':
                self.assertTrue(all(h.polarity.weight.grad is None for h in m.outputs.values()))
        chinese = tiny()
        for head in chinese.outputs.values():
            head.regression = None
        models.configure(chinese, 'Scalar_L1')
        self.assertTrue(all(isinstance(h.regression, torch.nn.Linear) for h in chinese.outputs.values()))
        tab = synthetic_table()
        tab['T'][0] = 1.3
        for role in ROLES:
            del tab['logits_'+role]
        cell = 'deep_ablate', 'Scalar_L1', 'sims'
        ctx = scoring.calibrate(cell, tab)
        self.assertEqual(ctx['preprocessing'], {})
        pred, w = scoring.predict(cell, tab, ctx)
        self.assertEqual(pred[0, -1], 1.3)
        np.testing.assert_allclose(w.sum(1), 1.)

    def test_claims_and_priority(self):
        osenv = patch.dict(os.environ, SLURM_JOB_ID='contract')
        osenv.start()
        self.addCleanup(osenv.stop)
        path = c.ROOT/'locks/report-write.lock'
        with patch.object(os, 'open', wraps=os.open) as opened, patch.object(os, 'fsync', wraps=os.fsync) as sync:
            with c.claim('report-write') as mine:
                self.assertTrue(mine)
                opened.assert_called_once_with(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                sync.assert_called_once()
                data = c.read(path)
                self.assertEqual((data['host'], data['job'], data['pid']), (socket.gethostname(), 'contract', os.getpid()))
                with c.claim('report-write') as other:
                    self.assertFalse(other)
                with patch.object(c, 'CLAIM_TIMEOUT', .01), self.assertRaises(TimeoutError):
                    report.write()
                self.assertEqual(c.read(path), data)
        self.assertFalse(path.exists())
        with self.assertRaises(InterruptedError), c.claim('report-write', blocking=True):
            raise InterruptedError()
        self.assertFalse(path.exists())
        self.assertEqual([sum(not c.archived(cell+k) for cell in c.cells([t]) for k in c.fits(cell))
                          for t in c.TRACKS], [13,16,52,80,16])
        queue = list(worker.jobs())
        self.assertEqual(queue[:13], list(worker.jobs(['v2_core'])))
        self.assertEqual(next(worker.jobs(['mosei_core','v2_core']))[0], 'mosei_core')
        self.assertEqual(list(worker.jobs(['deep_ablate'])), [
            ('deep_ablate', a, ds, *k) for a in c.DEEP for ds in ('sims', 'mosi') for k in c.FITS])
        from contextlib import ExitStack
        with ExitStack() as stack:
            for key in queue[:13]:
                self.assertTrue(stack.enter_context(c.claim('-'.join(map(str, key)))))
            with patch.object(fit, 'fit') as run:
                self.assertTrue(worker.once('cpu'))
                self.assertEqual(run.call_args.args[0], queue[13])
        cell = ('mosei_core','Train2','mosei')
        for k in c.FITS:
            c.save(c.folder(cell+k)/'fit.json', {})
        self.assertEqual(next(worker.jobs()), cell+c.ASSESS)
        self.assertFalse(list(path.parent.glob('*.lock')))

    def test_epoch_recovery(self):
        clips = [clip(i, 16 if i == 0 else i+3) for i in range(10)]
        device = torch.device('cpu')
        for arm in ('NoRefresh', 'B1_Large_NoSSD'):
            cell = ('core_ablate' if arm=='NoRefresh' else 'deep_ablate', arm, 'mosi')
            key = cell+('deploy', 1111)
            src = SimpleNamespace(ids=[b['id'] for b in clips])
            ident = dict(c.identity(key), clocks=[1, 3], fit=c.pr.fingerprint(src.ids))
            def loader(*args):
                return torch.utils.data.DataLoader(clips, batch_size=4, shuffle=args[-1] is True,
                    generator=torch.Generator().manual_seed(1111), collate_fn=collate)
            with patch.object(c, 'identity', return_value=ident), patch.object(fit.at, 'source', return_value=src), \
                 patch.object(models, 'tokenizer', return_value=None), patch.object(fit, 'loader', side_effect=loader), \
                 patch.object(fit, 'fit_role_statistics', return_value={}), \
                 patch.object(models, 'build', side_effect=lambda *_: models.configure(tiny(), arm)):
                dest = c.folder(key)
                fit.fit(key, device)
                expected = c.npz(c.verified(dest, 'valid.npz'))
                cp = tr._load(c.verified(dest, 'checkpoint.pt'))
                (dest/'fit.json').unlink()
                with patch.object(c, 'save', side_effect=InterruptedError), self.assertRaises(InterruptedError):
                    fit.fit(key, device)
                state = tr._load(dest/'last.pt')
                self.assertEqual(len(state['history']), 1)
                self.assertEqual(set(state['clocks']['M']), {'optimizer','scheduler','live','ema'})
                self.assertIn('ssd', state)
                self.assertIn('loaders', state['rng'])
                fit.fit(key, device)
                self.assertFalse((dest/'last.pt').exists())
                actual = c.npz(c.verified(dest, 'valid.npz'))
                for name in expected:
                    np.testing.assert_array_equal(actual[name], expected[name])
                final = tr._load(c.verified(dest, 'checkpoint.pt'))
                for name, p in cp['weights'].items():
                    self.assertTrue(torch.equal(final['weights'][name], p), name)


    def test_text_pipeline(self):
        """Exercise all 13 fits per mock, including fresh schedules and assessment locks."""
        from contextlib import redirect_stdout
        from io import StringIO
        from transformers import LlamaConfig, LlamaModel

        def source(split):
            return SimpleNamespace(ids=np.array([f'{split}{i}$_$1' for i in range(10)]),
                                   labels=np.linspace(-2., 2., 10), view='T')

        train = source('train')
        folds = fit.grouped_plan(train.ids)
        epochs = [2, 4, 12, 3, 1]
        device = torch.device('cpu')
        tok = Tokenizer()
        tok.bos_token_id = 3

        def original(key):
            _, _, ds, kind, i = key
            ix, held, stop = np.arange(10), None, None
            if kind == 'pilot':
                ix, stop = folds[i]['fit'], folds[i]['early_stop']
            if kind == 'oof':
                ix, held = folds[i]['refit'], folds[i]['outer_held']
            def digest(rows):
                return None if rows is None else c.pr.fingerprint(train.ids[rows].tolist())
            return dict(dataset=ds, kind=kind, index=i, fit=digest(ix), held=digest(held),
                        stop=digest(stop), seed=i if kind=='deploy' else 2026+i)

        def loader(src, stats, ix, *args, seed, collator, shuffle, labels, **kw):
            selected = range(10) if ix is None else ix
            rows = [dict(id=src.ids[i], raw_text='x'*(i+2), labels=torch.tensor(src.labels[i])) for i in selected]
            return torch.utils.data.DataLoader(rows, batch_size=4, shuffle=shuffle,
                        generator=torch.Generator().manual_seed(seed), collate_fn=collator)

        def backend(llama):
            cfg = (LlamaConfig if llama else Qwen2Config)(
                vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=4 if llama else 2, max_position_embeddings=200)
            cfg._attn_implementation = 'eager'
            decoder = models.acl.rotary(LlamaModel(cfg), device, torch.float32) if llama else Qwen2Model(cfg)
            return base.Qwen25(decoder)

        def refs(cell, split):
            src = source(split)
            if split == 'test':
                dest = c.folder(cell+c.ASSESS)
                self.assertTrue(all((dest/f).is_file() for f in ('valid.json','readout.json')))
            return src.ids, src.labels/3., np.ones((10, 2), bool), {'V3': np.zeros((3,10)), 'T': np.ones((3,10))}

        with patch.object(c, 'original', side_effect=original), patch.object(models, 'tokenizer', return_value=tok), \
             patch.object(fit.at, 'source', side_effect=lambda ds, a, split: source(split)), \
             patch.object(scoring, 'prepared', return_value=train), patch.object(scoring, 'references', side_effect=refs), \
             patch.object(base, 'load_backend', side_effect=lambda *args: backend(False)), \
             patch.object(models.acl, 'llama', side_effect=lambda *args: backend(True)), \
             patch.object(fit.dat, 'make_loader', side_effect=loader), redirect_stdout(StringIO()):
            for bb in ('qwen', 'llama'):
                cell = 'text_cap12', bb, 'mosi'
                for k in c.fits(cell):
                    key = cell+k
                    if k[0] == 'pilot':
                        best = epochs[k[1]]
                        with patch.object(fit.vt, '_inner_error', side_effect=[abs(ep-best) for ep in range(1,13)]):
                            fit.fit(key, device)
                        expected = 12
                    else:
                        fit.fit(key, device)
                        expected = epochs[k[1]] if k[0] == 'oof' else 3
                    _, rec = c.receipt(key)
                    self.assertEqual(len(rec['history']), expected)
                    self.assertEqual(rec['scheduler_horizon_steps'], {'T': expected})
                    if k[0] == 'pilot':
                        self.assertEqual(rec['k_t'], best)
                        self.assertEqual(rec['at_cap'], best == 12)
                assess.run(cell, device)
                dest = c.folder(cell+c.ASSESS)
                result = c.read(dest/'fit.json')
                self.assertEqual(result['selected'], epochs)
                self.assertEqual(result['at_cap'], 1)
                self.assertEqual(set(result['test']['comparisons']), {'T','V3'})
                self.assertIn('kappa', c.read(dest/'readout.json')['context']['text'])
                with self.assertRaises(ValueError):
                    assess.lock_json(dest/'valid.json', {})
            report.write()
            for name, n in [('metrics', 4), ('comparisons', 8), ('diagnostics', 16), ('swaps', 0)]:
                self.assertEqual(len((c.ROOT/(name+'.csv')).read_text().splitlines()), n+1)
            self.assertIn('1 of 5', (c.ROOT/'report.md').read_text())

    def test_calibration_and_paired_metrics(self):
        tab = synthetic_table()
        n = len(tab['ids'])
        for cell in [('v2_core', 'Train2', 'simsv2'), ('mosei_core','Train2','mosei'),
                     ('core_ablate','NoRefresh','mosi'), ('v2_core','B4','simsv2')]:
            ctx = scoring.calibrate(cell, tab)
            p, weights = scoring.predict(cell, tab, ctx)
            if cell[1] == 'Train2':
                expected = scoring.acl.calibrate(tab, cell[2], 'pair', tab['z'])
                self.assertEqual(ctx, expected)
                np.testing.assert_array_equal(p[:, -1], scoring.acl.apply(tab, cell[2], expected)['two'])
            else:
                self.assertEqual(ctx['preprocessing'], scoring.sc.fit_context(tab, cell[2], cell[1]))
            pred = np.stack([p]*3)
            ref = np.linspace(-1, 1, 3*n).reshape(3,n)
            r = scoring.metrics(cell[2], tab['ids'], tab['z'], pred, np.stack([weights]*3), {'ref':ref})
            comp = r['comparisons']['ref']
            self.assertAlmostEqual(comp['gain'], comp['mae'] - r['mae'])
            errors = (abs(ref-tab['z'])-abs(pred[:,:,-1]-tab['z'])) * c.pr.DATASETS[cell[2]]['scale']
            videos = np.array([s.partition('$_$')[0] for s in tab['ids']])
            groups = np.array([errors[:, videos == v].mean() for v in sorted(set(videos))])
            take = np.random.default_rng(20261213).integers(n//2,size=(5000,n//2))
            np.testing.assert_allclose([comp['low'],comp['high']], np.quantile(groups[take].mean(1), [.025,.975]))
            q,j,m,s = [r['diagnostics'][k]['estimate'] for k in 'QJMS']
            self.assertAlmostEqual(q-j, r['mae'])
            self.assertAlmostEqual(m+s, r['mae'])


    def test_mosei_training_windows(self):
        from p0v3 import ensemble
        data = [clip(i, 5+i%3) for i in range(34)]
        for cell in c.cells(('mosei_core',)):
            key = cell+('oof', 0)
            ident = dict(c.identity(key), clocks=[1, 2])
            learn = torch.utils.data.DataLoader(data, batch_size=4, collate_fn=collate,
                        generator=torch.Generator().manual_seed(ident['seed']))
            m = models.configure(tiny(), 'B1') if cell[1] == 'B1' else tiny()
            module, name = (ensemble, 'ensemble_step') if cell[1] == 'B1' else (objective.loss, 'step')
            with patch.object(module, name, wraps=getattr(module, name)) as run:
                history, horizon = fit.train_epochs(m, {'fit':learn}, ident, c.folder(key), 34,
                                                    torch.device('cpu'), float('inf'))
            self.assertEqual(horizon, {'T':10, 'M':12})
            self.assertEqual([len(call.args[1]) for call in run.call_args_list], [8,1,8,1])
            self.assertEqual([r['joint'] for r in history], [True, cell[1]=='B1'])
            if cell[1] == 'Train2':
                self.assertEqual(run.call_args.args[-1], 'pair')
                pred = fit.at.predict(m, 'pair', learn)
                self.assertNotIn('TA', pred)
                self.assertIn('TAV', pred)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
