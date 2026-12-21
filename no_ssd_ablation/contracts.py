"""CPU contracts on synthetic clips plus read-only archive compatibility checks."""
import os
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2Model

from comor_v2.stage3 import training as tr
from comor_v2.stage3_v3 import model as base, grouped_plan, ROLES
from p0v3 import controls, ensemble
from . import assess, common, fit, worker, report, status
from .train_step import step_nossd


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 1

    def encode(self, s, add_special_tokens=False):
        if s.startswith("Please"):
            return [50, 51, 52]
        return [2 + i % 40 for i in range(len(s))]

    def __call__(self, texts, *, add_special_tokens, truncation, max_length):
        return {"input_ids": [self.encode(t)[:max_length] for t in texts]}


collate = base.make_collator(Tokenizer(), "mosi")


def clip(i, length, audio=5, vision=7):
    g = torch.Generator().manual_seed(812 + i)
    return dict(id=f"v{i}$_$1", raw_text="w" * length,
                audio=torch.randn(audio, 5, generator=g), audio_lengths=torch.tensor(audio),
                vision=torch.randn(vision, 20, generator=g), vision_lengths=torch.tensor(vision),
                labels=torch.tensor(float(i % 5 - 2)), presence=torch.tensor([audio > 0, vision > 0]),
                quality=torch.tensor([.6 if audio else 0., .8 if vision else 0.]))


def tiny(arm='OP_NoSSD', *, checkpointing=False):
    layers = 4
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=200, attention_dropout=0.)
    cfg._attn_implementation = "eager"
    m = base.OnePassModelV3(Qwen2Model(cfg), "mosi", prompt_ids=[50, 51, 52],
                            split_at=2, refresh_at=1, checkpointing=checkpointing)
    return controls.configure(m, 'B1') if arm == 'B1_NoSSD' else m


def synthetic_table():
    rng = np.random.default_rng(701)
    n = 40
    ids = np.array([f"video{i//2}$_${i%2}" for i in range(n)])
    folds = np.empty(n, int)
    for k, entry in enumerate(grouped_plan(ids)):
        folds[entry["outer_held"]] = k
    code = np.arange(n) % 4
    presence = np.stack([code & 1, code >> 1], axis=-1).astype(bool)
    z = np.linspace(-.9, .9, n)
    table = dict(ids=ids, fold=folds, presence=presence, quality=rng.random((n, 2)), z=z)
    for role in ROLES:
        score = np.clip(z + rng.normal(0., .25, n), -1., 1.)
        table[role] = score
        table["logits_" + role] = -12 * (score[:, None] - np.linspace(-1, 1, 31)) ** 2
    return table


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(471)

    @torch.no_grad()
    def test_swaps(self):
        m = tiny().eval()
        for name, p in m.named_parameters():
            if 'up.weight' in name:
                p.normal_(std=.04)
        b = collate([clip(0, 128), clip(1, 3)])
        outputs = {}
        for mode in ('clean', 'A', 'V', 'AV'):
            changed = dict(b)
            for letter, name in zip('AV', ('audio', 'vision')):
                if letter in mode:
                    changed[name] = b[name].flip(0)
            h = m(changed)
            if mode == 'clean':
                clean = h
            outputs[mode] = np.column_stack([h[r]['score'].numpy() for r in ROLES])
            for role in ROLES:
                for k in ('score', 'logits'):
                    delta = float((h[role][k]-clean[role][k]).abs().max())
                    if set(mode).intersection(role):
                        self.assertGreater(delta, 0, (role, mode, k))
                    else:
                        self.assertEqual(delta, 0., (role, mode, k))
        assess.swap_stats(outputs, np.zeros(2))

    def test_training_firewall(self):
        m = tiny(checkpointing=True)
        b = collate([clip(0, 128), clip(1, 3)])
        for freeze in (False, True):
            if freeze:
                m.freeze_text()
            m.train()
            m.zero_grad(set_to_none=True)
            out = m(b)
            sum(out[r]['logits'].square().sum() for r in ROLES[1:]).backward()
            text = m.text_parameter_names()
            self.assertTrue(any('adapters.T.' in n for n in text))
            for n, p in m.named_parameters():
                if n in text:
                    self.assertTrue(p.grad is None or not p.grad.count_nonzero(), n)
                    self.assertEqual(p.requires_grad, not freeze)
            for bank in m.bank:
                self.assertGreater(bank.weight.grad.abs().sum(), 0.)

    def test_op_recovery(self):
        self.recovery('OP_NoSSD')

    def test_b1_recovery(self):
        self.recovery('B1_NoSSD')

    def recovery(self, arm):
        clips = [clip(i, 128 if i == 0 else i+4) for i in range(8)]
        data = SimpleNamespace(ids=[x['id'] for x in clips])
        key = arm, 'mosi', 'deploy', 1111
        ident = dict(seed=1111, fit=common.pr.fingerprint(data.ids), clocks=[1, 2])
        def ld(src, stats, ix, *args, seed, collator, shuffle=False, **kw):
            rows = clips if ix is None else [clips[i] for i in ix]
            return torch.utils.data.DataLoader(rows, batch_size=4, shuffle=shuffle,
                generator=torch.Generator().manual_seed(seed), collate_fn=collator)
        with tempfile.TemporaryDirectory(dir=common.PKG) as root, patch.object(common, 'ROOT', Path(root)), \
             patch.object(fit, 'identity', return_value=ident), patch.object(fit, 'prepared', return_value=data), \
             patch.object(fit.dat, 'make_loader', side_effect=ld), patch.object(fit, 'fit_role_statistics', return_value={}), \
             patch.object(fit.base, 'load_tokenizer', return_value=Tokenizer()), \
             patch.object(fit, 'build', side_effect=lambda *_: tiny(arm)):
            dest = common.folder(key)
            device = torch.device('cpu')
            fit.fit(key, device)
            expected = common.npz(common.verified(dest, 'valid.npz'))
            cp = tr._load(common.verified(dest, 'checkpoint.pt'))
            tr._seed(1111)
            restore = tiny(arm)
            tr._restore(restore, cp['weights'])
            result = fit.train.predict_rows(restore, ld(data, {}, None, seed=1111, collator=collate))
            for k in expected:
                np.testing.assert_array_equal(expected[k], result[k])
            (dest / 'fit.json').unlink()
            with patch.object(fit, 'save', side_effect=InterruptedError), self.assertRaises(InterruptedError):
                fit.fit(key, device)
            self.assertTrue((dest / 'last.pt').exists())
            fit.fit(key, device)
            resumed = common.npz(common.verified(dest, 'valid.npz'))
            self.assertFalse((dest / 'last.pt').exists())
            for k in expected:
                np.testing.assert_array_equal(expected[k], resumed[k])
            final = tr._load(common.verified(dest, 'checkpoint.pt'))
            for k, p in cp['weights'].items():
                self.assertTrue(torch.equal(p, final['weights'][k]), k)
            history = common.read(dest / 'fit.json')['history']
            self.assertEqual([r['joint'] for r in history], [True, arm == 'B1_NoSSD'])

    def test_archive_compatibility(self):
        common.check_base()
        for ds in common.DATA:
            train_ids = np.asarray(fit.prepared(ds, 'train', 'T').ids)
            folds = grouped_plan(train_ids)
            for kind, i in common.FITS:
                info, b1 = [common.identity((arm, ds, kind, i)) for arm in common.ARMS]
                self.assertEqual(dict(info, arm='B1_NoSSD'), b1)
                self.assertLessEqual(*info['clocks'])
                fit_ids = train_ids if kind == 'deploy' else train_ids[folds[i]['refit']]
                self.assertEqual(common.pr.fingerprint(fit_ids.tolist()), info['fit'])
                if kind == 'oof':
                    held = train_ids[folds[i]['outer_held']]
                    self.assertEqual(common.pr.fingerprint(held.tolist()), info['held'])
            for split in ('valid', 'test'):
                ids, z, presence, _, refs = assess.references(ds, split)
                self.assertEqual(set(refs), {'V3', 'B1', 'B4', 'T'})
                source = fit.prepared(ds, split, 'T') if split == 'valid' else common.test_source(ds, 'T')
                np.testing.assert_array_equal(ids, source.ids)
                np.testing.assert_allclose(z, np.asarray(source.labels)/common.pr.DATASETS[ds]['scale'], atol=1e-6)
            for seed in common.SEEDS:
                old, _ = assess.donor_plan(ds, seed, ids)
                np.testing.assert_allclose(old['y'], z[old['ix']] * common.pr.DATASETS[ds]['scale'], atol=1e-6)
                self.assertTrue(presence[old['ix']].all())


    def test_natural_windows_vs_frozen_steps(self):
        # Zero-length modalities, explicit absence, and an entire empty microbatch.
        b = collate([clip(0, 5), clip(1, 4, vision=0), clip(2, 3, audio=0), clip(3, 8)])
        b['presence'][3] = False
        b['presence'][1:3] = True  # zero lengths must still override declared availability
        empty = collate([clip(4, 2, 0, 0)])
        expected = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=torch.bool)
        self.assertTrue(torch.equal(base.effective_presence(b, None), expected))
        window = [b, empty]
        for arm in common.ARMS:
            def setup():
                tr._seed(83)
                m = tiny(arm).train()
                return m, fit.train._make_clocks(m, 1, {'T': 6, 'M': 12})
            model, clocks = setup()
            ref, ref_clocks = setup()
            for joint in ([True, False] if arm == 'OP_NoSSD' else [True, True]):
                if not joint:
                    for m, c in ((model, clocks), (ref, ref_clocks)):
                        c['T'].install_ema()
                        m.freeze_text()
                rng = torch.get_rng_state()
                seen = []
                def capture(raw, ssd_actions):
                    self.assertIsNone(ssd_actions)
                    out = forward(raw, ssd_actions=ssd_actions)
                    seen.append(out['presence'])
                    return out
                forward = model.forward
                with patch.object(model, 'forward', side_effect=capture), \
                     patch.object(fit.train, 'sample_ssd', side_effect=AssertionError('SSD sampled')):
                    got = step_nossd(model, window, 'mosi', clocks, joint, arm)
                self.assertEqual(got[1:], (5, 2))
                self.assertEqual(len(seen), 2 if joint else 1)
                self.assertTrue(torch.equal(seen[0], expected))
                if joint:
                    self.assertFalse(seen[1].any())
                end = torch.get_rng_state()
                torch.set_rng_state(rng)
                # Action zero means keep all naturally available evidence.
                with patch.object(fit.train, 'sample_ssd', side_effect=lambda n, _: torch.zeros(n, dtype=torch.long)):
                    step = fit.train._window if arm == 'OP_NoSSD' else ensemble.ensemble_step
                    want = step(ref, window, 'mosi', ref_clocks, None, joint)
                self.assertEqual(got, want)
                self.assertTrue(torch.equal(end, torch.get_rng_state()))
                for key, p in model.named_parameters():
                    self.assertTrue(torch.equal(p, ref.get_parameter(key)), key)
                for role, clock in clocks.items():
                    for key, p in clock.shadow.items():
                        self.assertTrue(torch.equal(p, ref_clocks[role].shadow[key]), key)

    @torch.no_grad()
    def test_b1_single_head_and_oof_calibration(self):
        m = tiny('B1_NoSSD').eval()
        self.assertEqual(list(m.outputs), ['TAV'])
        out = m(collate([clip(0, 6), clip(1, 7, 0, 0)]))
        self.assertTrue(all(out[r] is out['TAV'] for r in ROLES))
        tab = synthetic_table()
        for arm in common.ARMS:
            if arm == 'B1_NoSSD':
                for role in ROLES:
                    tab[role] = tab['TAV']
                    tab['logits_' + role] = tab['logits_TAV']
            name = 'B1' if arm == 'B1_NoSSD' else 'OP_NoSSD'
            ctx, w = assess.calibrate(tab, 'mosi', arm)
            self.assertEqual(ctx, assess.sc.fit_context(tab, 'mosi', name))
            x, code = assess.sc.matrix(tab, 'mosi', name, ctx)
            expected = assess.sc.fit_mix(x, code, tab['z'], (0, 1, 2, 3), name)
            np.testing.assert_array_equal(w, expected)
            y = assess.predict(tab, 'mosi', ctx, w, arm)
            if name == 'B1':
                np.testing.assert_array_equal(y[:, 4], x[:, 3])
                np.testing.assert_array_equal(w, np.full((4, 4), .25))
            else:
                self.assertTrue((w[0] == [1, 0, 0, 0]).all())

    def test_factorial_bootstrap(self):
        ids = np.array(['a$_$0', 'b$_$0', 'a$_$1', 'c$_$0', 'c$_$1', 'c$_$2'])
        rng = np.random.default_rng(9)
        e = {k: rng.integers(20, size=(3, len(ids))) / 8 for k in
             ['V3', 'B1', 'OP_NoSSD', 'B1_NoSSD', 'T']}
        result = assess.contrasts(ids, e)
        d = (e['B1'] - e['B1_NoSSD']) - (e['V3'] - e['OP_NoSSD'])
        self.assertEqual(len(result), 6)
        observed = result['Delta_SSD']
        self.assertAlmostEqual(observed['estimate'], d.mean())
        np.testing.assert_array_equal(observed['by_seed'], d.mean(1))
        # Independent grouped bootstrap using repeated clip indices for unequal videos.
        groups = [[0, 2], [1], [3, 4, 5]]
        draws = np.random.default_rng(20261213).integers(3, size=(5000, 3))
        means = [d[:, groups[i] + groups[j] + groups[k]].mean() for i, j, k in draws]
        np.testing.assert_allclose([observed['low'], observed['high']], np.quantile(means, [.025, .975]))

    def test_queue_and_claims(self):
        with tempfile.TemporaryDirectory(dir=common.PKG) as tmp, patch.object(common, 'ROOT', Path(tmp)), \
             patch.dict(os.environ, SLURM_JOB_ID='test-job'):
            path = Path(tmp) / 'locks' / 'test.lock'
            with common.claim('test') as mine:
                self.assertTrue(mine)
                owner = common.read(path)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertGreater(owner['started'], 0.)
                self.assertEqual(owner, dict(key='test', pid=os.getpid(), host=socket.gethostname(),
                                             job='test-job', started=owner['started']))
                with common.claim('test') as other:
                    self.assertFalse(other)
                with patch.object(common, 'CLAIM_TIMEOUT', 0.01), self.assertRaises(TimeoutError):
                    with common.claim('test', blocking=True):
                        self.fail('Acquired an occupied claim')
                self.assertEqual(common.read(path), owner)
            self.assertFalse(path.exists())
            with self.assertRaises(InterruptedError):
                with common.claim('test', blocking=True) as mine:
                    self.assertTrue(mine)
                    raise InterruptedError()
            self.assertFalse(path.exists())

            sims = list(worker.jobs('sims'))
            mosi = list(worker.jobs('mosi'))
            self.assertEqual(len(sims), 16)
            self.assertEqual(len(mosi), 16)
            self.assertEqual(list(worker.jobs()), sims + mosi)
            self.assertEqual(sims + mosi, [(a, ds, k, i) for ds in ('sims', 'mosi')
                                          for k, i in common.FITS for a in common.ARMS])
            finished = set(sims[:-2])
            device = torch.device('cpu')
            with patch.object(worker, 'done', side_effect=finished.__contains__), \
                 patch.object(worker.fit, 'fit') as run_fit, patch.object(worker.assess, 'run') as run_assess:
                # Simulate two sibling workers holding the final CH-SIMS folds.
                with common.claim('OP_NoSSD-sims-oof-4') as op, common.claim('B1_NoSSD-sims-oof-4') as b1:
                    self.assertTrue(op and b1)
                    self.assertFalse(worker.once(device, 'sims'))
                    self.assertTrue(worker.once(device))
                    run_fit.assert_called_once_with(mosi[0], device)
                finished.add(sims[-2])
                self.assertEqual(next(worker.jobs()), ('OP_NoSSD', 'sims', 'assess', 0))
                self.assertTrue(worker.once(device))
                run_assess.assert_called_once_with('OP_NoSSD', 'sims', device)
                finished.update(mosi[::2])
                self.assertEqual(list(worker.jobs())[:2], [('OP_NoSSD', ds, 'assess', 0)
                                                          for ds in ('sims', 'mosi')])
            self.assertFalse(list(path.parent.glob('*.lock')))

    def test_assessment_to_report(self):
        tab = synthetic_table()
        labels = SimpleNamespace(ids=tab['ids'], labels=tab['z'] * 3)
        tables = dict.fromkeys(common.SEEDS, tab)
        original = np.zeros((3, len(tab['z']), 5))
        refs = dict.fromkeys(('V3', 'B1', 'B4', 'T'), original[:, :, -1])
        archive = tab['ids'], tab['z'], tab['presence'], original, refs
        with tempfile.TemporaryDirectory(dir=common.PKG) as tmp, patch.object(common, 'ROOT', Path(tmp)), \
             patch.object(report, 'ROOT', Path(tmp)), patch.object(status, 'ROOT', Path(tmp)), \
             patch.object(assess, 'ROOT', Path(tmp)), patch.object(assess, 'references', return_value=archive), \
             patch.object(assess, 'test_source', return_value=labels), patch.object(assess, 'prepared', return_value=labels):
            for arm in common.ARMS:
                if arm == 'B1_NoSSD':
                    for role in ROLES:
                        tab[role], tab['logits_'+role] = tab['TAV'], tab['logits_TAV']
                dest = common.folder((arm, 'mosi', 'assess', 0))
                ctx, w = assess.calibrate(tab, 'mosi', arm)
                r = {s: assess.evaluate(arm, 'mosi', s, dest, tables, ctx, w) for s in ('valid', 'test')}
                assess.lock_json(dest / 'valid.json', r['valid'])
                with self.assertRaises(ValueError):
                    assess.lock_json(dest / 'valid.json', {})
                common.save(dest / 'fit.json', dict(**r, swaps={},
                            sha256={f.name: common.sha(f) for f in dest.glob('*.npz')}))
            legacy = Path(tmp) / 'locks' / 'report.lock'
            legacy.parent.mkdir()
            legacy.touch()
            with patch.object(common, 'CLAIM_TIMEOUT', 0.01):
                worker.summarize('mosi')
            self.assertEqual(list(legacy.parent.iterdir()), [legacy])
            result = common.read(Path(tmp) / 'interaction_mosi.json')['test']
            self.assertAlmostEqual(result['contrasts']['Delta_SSD']['estimate'],
                                   result['mae']['OP_NoSSD'] - result['mae']['B1_NoSSD'])
            self.assertEqual(len((Path(tmp) / 'interactions.csv').read_text().splitlines()), 13)
            self.assertEqual(len((Path(tmp) / 'comparisons.csv').read_text().splitlines()), 17)
            self.assertIn('Delta_SSD', (Path(tmp) / 'report.md').read_text())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
