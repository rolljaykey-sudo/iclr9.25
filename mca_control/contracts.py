"""CPU contracts on synthetic clips plus read-only archive compatibility checks."""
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
from . import assess, bench, common, fit, worker, report
from .model import MCADirect, build_mca_geometry, make_mca_collator


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 1

    def encode(self, s, add_special_tokens=False):
        if s.startswith("Please"):
            return [50, 51, 52]
        return [2 + i % 40 for i in range(len(s))]

    def __call__(self, texts, *, add_special_tokens, truncation, max_length):
        return {"input_ids": [self.encode(t)[:max_length] for t in texts]}


collate = make_mca_collator(Tokenizer(), "mosi")


def clip(i, length, audio=5, vision=7):
    g = torch.Generator().manual_seed(812 + i)
    return dict(id=f"v{i}$_$1", raw_text="w" * length,
                audio=torch.randn(audio, 5, generator=g), audio_lengths=torch.tensor(audio),
                vision=torch.randn(vision, 20, generator=g), vision_lengths=torch.tensor(vision),
                labels=torch.tensor(float(i % 5 - 2)), presence=torch.tensor([audio > 0, vision > 0]),
                quality=torch.tensor([.6 if audio else 0., .8 if vision else 0.]))


def tiny(cls=MCADirect, *, checkpointing=False):
    layers = 4
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=200, attention_dropout=0.)
    cfg._attn_implementation = "eager"
    return cls(Qwen2Model(cfg), "mosi", prompt_ids=[50, 51, 52],
                          split_at=2, refresh_at=1,
                          checkpointing=checkpointing)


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

    def test_geometry(self):
        clips = [clip(i, n) for i, n in enumerate((0, 4, 32, 128, 141))]
        batch = collate(clips)
        orig = base.make_collator(Tokenizer(), 'mosi')(clips)
        c = batch['clean_width']
        self.assertEqual(c, 132)
        self.assertEqual(batch['input_ids'].shape[1], c + 15)
        self.assertTrue(torch.equal(batch['input_ids'][:, :c], orig['input_ids'][:, :c]))
        self.assertTrue(batch['input_ids'][:, c:].eq(1).all())
        self.assertEqual(batch['n_words'].tolist(), [0, 4, 32, 128, 128])
        self.assertFalse(batch['n_replay'].any())
        for action in range(5):
            present = base.effective_presence(batch, action)
            masks, positions = build_mca_geometry(batch, present)
            ref, pos = base.build_geometry(orig, present)
            self.assertLess(int(positions.max()), c + 15)
            self.assertTrue(torch.equal(positions[:, :c+13], pos[:, :c+13]))
            self.assertTrue(torch.equal(masks[:, :, :c+13], ref[:, :, :c+13, :c+15]))
            for i, t in enumerate(batch['t_idx'].tolist()):
                for j in (0, 1):
                    q = c + 13 + j
                    active = bool(present[i].all())
                    expected = [*range(1, t+1), *range(c, c+9), *range(c+13, q+1)] if active else [q]
                    self.assertEqual(masks[i, 0, q].nonzero().flatten().tolist(), expected)
                    self.assertEqual(positions[i, q].item(), t+9+j if active else 0)

    @torch.no_grad()
    def test_matched_parameters_spans_refresh(self):
        ref = tiny(base.OnePassModelV3)
        # embedding_rms is computed from the frozen backbone and is nonpersistent.
        torch.manual_seed(471)
        m = tiny()
        self.assertEqual([(k, p.shape, p.requires_grad) for k,p in ref.named_parameters()],
                         [(k, p.shape, p.requires_grad) for k,p in m.named_parameters()])
        self.assertEqual(sum(p.numel() for p in ref.parameters()), sum(p.numel() for p in m.parameters()))
        m.load_state_dict(ref.state_dict(), strict=True)
        clips = [clip(0, 128), clip(1, 17)]
        batch = collate(clips)
        c = batch['clean_width']
        spans = []
        for adapter in m.layers[-1].self_attn.q_proj.adapters.values():
            adapter.register_forward_pre_hook(lambda _, args: spans.append(args[0].shape[1]))
        out = m.eval()(batch)
        self.assertEqual(np.cumsum(spans).tolist(), [c, c+9, c+11, c+13, c+15])
        orig = ref.eval()(base.make_collator(Tokenizer(), 'mosi')(clips))
        for role in ROLES[:3]:
            for k in ('score', 'logits'):
                torch.testing.assert_close(out[role][k], orig[role][k], atol=2e-6, rtol=1e-5)
        x = torch.zeros(1, c+15, 1)
        y = m._readout_refresh(x, c, None, None, lambda h, *_: h + 1)
        self.assertEqual(y.flatten().nonzero().flatten().tolist(), [c+10, c+12, c+14])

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

    def test_epoch_recovery(self):
        clips = [clip(i, 128 if i == 0 else i+4) for i in range(8)]
        data = SimpleNamespace(ids=[x['id'] for x in clips])
        key = 'mosi', 'deploy', 1111
        ident = dict(seed=1111, fit=common.pr.fingerprint(data.ids), clocks=[1, 2])
        def ld(src, stats, ix, *args, seed, collator, shuffle=False, **kw):
            rows = clips if ix is None else [clips[i] for i in ix]
            return torch.utils.data.DataLoader(rows, batch_size=4, shuffle=shuffle,
                generator=torch.Generator().manual_seed(seed), collate_fn=collator)
        with tempfile.TemporaryDirectory() as root, patch.object(common, 'ROOT', Path(root)), \
             patch.object(fit, 'identity', return_value=ident), patch.object(fit, 'prepared', return_value=data), \
             patch.object(fit.dat, 'make_loader', side_effect=ld), patch.object(fit, 'fit_role_statistics', return_value={}), \
             patch.object(fit.base, 'load_tokenizer', return_value=Tokenizer()), \
             patch.object(fit, 'build_mca_model', side_effect=lambda *_: tiny()):
            dest = common.folder(key)
            device = torch.device('cpu')
            fit.fit(key, device)
            expected = common.npz(common.verified(dest, 'valid.npz'))
            cp = tr._load(common.verified(dest, 'checkpoint.pt'))
            tr._seed(1111)
            restore = tiny()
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

    def test_queue_and_claims(self):
        with tempfile.TemporaryDirectory() as root, patch.object(common, 'ROOT', Path(root)):
            with common.claim('test') as first, common.claim('test') as other:
                self.assertTrue(first and not other)
            with common.claim('test') as again:
                self.assertTrue(again)
            jobs = list(worker.jobs())
            self.assertEqual(len(set(jobs)), 16)
            self.assertFalse(list(worker.jobs(True)))
            for key in jobs[:2]:
                common.save(common.folder(key) / 'fit.json', {})
            self.assertEqual(list(worker.jobs(True)), [common.BENCH])
            for key in jobs:
                if key[0] == 'mosi':
                    common.save(common.folder(key) / 'fit.json', {})
            self.assertIn(('mosi', 'assess', 0), list(worker.jobs()))
            self.assertNotIn(('sims', 'assess', 0), list(worker.jobs()))

    def test_calibration(self):
        tab = synthetic_table()
        ctx, weights = assess.calibrate(tab, 'mosi')
        np.testing.assert_allclose(weights.sum(1), 1.)
        self.assertTrue((weights >= 0).all())
        out = assess.predict(tab, 'mosi', ctx, weights)
        self.assertEqual(out.shape, (40, 5))
        self.assertTrue(np.isfinite(out).all())

    @torch.no_grad()
    def test_benchmark_calls(self):
        m = tiny(base.OnePassModelV3).eval()
        rows = [clip(0, 7), clip(1, 45)]
        raw = base.make_collator(Tokenizer(), 'mosi')(rows)
        original = bench.Benchmark(m, raw, 'cpu')
        for method in bench.METHODS:
            with bench.Flops() as count:
                out = MCADirect.forward(m, collate(rows)) if method == 'MCA' else original(method)
            self.assertGreater(count.total, 0)
            self.assertTrue(torch.isfinite(out['TAV']['score']).all())

    def test_assessment_report(self):
        tab = synthetic_table()
        labels = SimpleNamespace(ids=tab['ids'], labels=tab['z'] * 3)
        ctx, weights = assess.calibrate(tab, 'mosi')
        tables = dict.fromkeys(common.SEEDS, tab)
        expected = assess.predict(tab, 'mosi', ctx, weights)
        reference = np.stack([expected] * 3)
        refs = dict.fromkeys(('V3', 'B1', 'B4', 'T'), reference[:, :, -1])
        archive = tab['ids'], tab['z'], tab['presence'], reference, refs
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, 'ROOT', Path(tmp)), \
             patch.object(report, 'ROOT', Path(tmp)), patch.object(assess, 'references', return_value=archive), \
             patch.object(assess, 'test_source', return_value=labels):
            dest = common.folder(('mosi', 'assess', 0))
            result = assess.evaluate('mosi', 'test', dest, tables, ctx, weights)
            self.assertEqual(result['comparisons']['V3']['high'], 0.)
            lock = dest / 'valid.json'
            assess.lock_json(lock, result)
            assess.lock_json(lock, result)
            with self.assertRaises(ValueError):
                assess.lock_json(lock, {})
            common.save(dest / 'fit.json', dict(valid=result, test=result, swaps={},
                        sha256={'valid.json': common.sha(lock)}))
            report.write()
            self.assertEqual(len((Path(tmp) / 'comparisons.csv').read_text().splitlines()), 9)
            self.assertEqual(len((Path(tmp) / 'metrics.csv').read_text().splitlines()), 3)

    def test_archive_compatibility(self):
        common.check_base()
        for ds in common.DATA:
            train_ids = np.asarray(fit.prepared(ds, 'train', 'T').ids)
            folds = grouped_plan(train_ids)
            for kind, i in common.FITS:
                info = common.identity((ds, kind, i))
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


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
