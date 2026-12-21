"""Small CPU forward passes and integrity contracts for frozen artifacts."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import LlamaConfig, LlamaModel, Qwen2Config, Qwen2Model

from . import OUT, common as c, llama_swaps as llama, profile_clean as profile, swaps, zero_gpu as zero
from . import interventions as iv, locked_swaps as locked
from acl_p0 import models
from comor_v2.stage3_v3 import model as base


class Tokenizer:
    bos_token_id = 0
    eos_token_id = 1

    def encode(self, s, add_special_tokens=False):
        return [50, 51, 52] if s.startswith('Please') else [2+i%40 for i in range(len(s))]

    def __call__(self, texts, *, add_special_tokens, truncation, max_length):
        return {'input_ids': [self.encode(t)[:max_length] for t in texts]}


def clips():
    rows = []
    for i, length in enumerate((70, 7, 35, 17)):
        rows.append(dict(id=f'v{i}$_$0', raw_text='w'*length, audio=torch.randn(i+4,5),
                         audio_lengths=torch.tensor(i+4), vision=torch.randn(9-i,20),
                         vision_lengths=torch.tensor(9-i), presence=torch.ones(2, dtype=torch.bool),
                         quality=torch.tensor([.1*i, .2])))
    return rows


def backend(llama=False):
    config, cls = (LlamaConfig, LlamaModel) if llama else (Qwen2Config, Qwen2Model)
    cfg = config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=6,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg._attn_implementation = 'eager'
    model = cls(cfg)
    if llama:
        models.rotary(model, 'cpu', torch.float32)
    return base.Qwen25(model)


class Math(unittest.TestCase):
    def test_calibrate_and_alias(self):
        rng = np.random.default_rng(311)
        z = np.linspace(-.9,.9,48)
        codes = np.arange(len(z))%4
        tab = dict(z=z, presence=np.column_stack([codes&1, codes>>1]).astype(bool),
                   quality=rng.random((len(z),2)))
        for role in c.ROLES:
            tab[role] = z+rng.normal(0,.17,len(z))
            tab['logits_'+role] = -7*(tab[role][:,None]-np.linspace(-1,1,31))**2
        with patch.object(c.sc, 'read', side_effect=AssertionError('Leaked OOF calibration')):
            ctx = zero.fit(tab, 'mosi')
        ref = c.sc.rr._fit_preprocessing(c.sc.rr._rows(tab,'mosi'),z)[0]
        for k in ctx:
            np.testing.assert_allclose(ctx[k], ref[k])
        for k in (0, 1):
            fixed = zero.fit(tab, 'mosi', dict(temperatures=ctx['temperatures'], kappa=k))
            scores = zero.predict(tab, 'mosi', fixed)
            for j in range(4):
                np.testing.assert_array_equal(scores[:,j], scores[np.arange(len(z)), codes&j])
            np.testing.assert_allclose(np.sum(fixed['static_simplex'],1), 1.)
            if k==0:
                np.testing.assert_array_equal(scores[:,0],tab['T'])

    def test_weighted_median_and_paired_ci(self):
        a, b = np.ones(5), np.zeros(5)
        for y, target in [(np.arange(5)/4,.5), (a*2,1), (-a,0)]:
            self.assertEqual(zero.text_weight(a,b,y), target)
        ids = np.array(['a$_$1','a$_$2','b$_$1','c$_$1','c$_$2'])
        scores = np.ones((3,5))*np.arange(3)[:,None]
        r = zero.paired('mosi', ids, b, scores, scores*0)
        np.testing.assert_allclose([r[k] for k in ('mae','seed_sd','delta_mae','low','high')],3)
        # Unequal clusters and variable errors distinguish source resampling from IID.
        scores[:, :2] = 0
        scores[:, 2] = 1
        scores[:, 3:] = 2
        rng = np.random.default_rng(20261213)
        ix = rng.integers(3, size=(5000,3))
        draws = np.array([0.,3.,12.])[ix].sum(1)/np.array([2,1,2])[ix].sum(1)
        r = zero.paired('mosi',ids,b,scores,scores*0)
        np.testing.assert_allclose([r['low'],r['high']], np.quantile(draws,[.025,.975]))

    def test_qj_and_binary(self):
        q, j, loss = zero.qj(np.array([[[-1.,1.,-2.,2.]]]), np.zeros(1), np.full(4,.25))
        np.testing.assert_allclose(q,1.5)
        np.testing.assert_allclose(j,q)
        np.testing.assert_allclose(loss,0.)
        z, y = np.array([-1,0,1]), np.array([[-1,-1,1]])
        draft, cica = (zero.binary(z,y,v) for v in (False,True))
        np.testing.assert_allclose(draft['Acc2'],100.)
        np.testing.assert_allclose(cica['macro_F1'],200/3)
        np.testing.assert_allclose(cica['weighted_F1'],200/3)


class Inference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_llama_donors(self):
        rows, tok = clips(), Tokenizer()
        model = base.OnePassModelV3(backend(True),'mosi',prompt_ids=[50,51,52],split_at=2,refresh_at=3).eval()
        plan = dict(ids=np.array([r['id'] for r in rows]), ix=np.arange(4),
                    donor=np.array([1,2,3,0]), y=np.zeros(4))
        ctx = dict(temperatures=[1.]*4, kappa=.4, static_simplex=np.ones((4,4))/4)
        batch = models.collator('llama','v3','mosi',tok)
        out = llama.infer(model, rows, plan, batch, 'mosi', ctx, 'cpu', 2)
        details, p = swaps.audit(out, out['weights'], 'mosi', 1, 'tiny')
        self.assertEqual(len(details), 15)
        self.assertEqual(p['max_excluded_shift'], 0.)
        self.assertLess(p['max_residual'], 1e-12)
        self.assertEqual(rows[0]['quality'][0],0)
        self.assertGreater(sum(d['mean_shift'] for d in details if not d['excluded']), 0)
        # A leakage failure, even when the fused column is still consistent.
        out['A'][0,0] += .1
        out['A'][0,4] += .025
        with self.assertRaises(ValueError):
            swaps.audit(out, out['weights'], 'mosi', 1, 'bad')

    @torch.no_grad()
    def test_all_paths(self):
        core = backend()
        systems = profile.paths(core, 'mosi', [50,51,52], 'cpu', {})
        for m in systems.values():
            self.assertIs(m.backend.decoder.embed_tokens.weight, core.decoder.embed_tokens.weight)
        self.assertEqual(list(systems['B1'].outputs), ['TAV'])
        self.assertIsNot(systems['OnePass'].cues, systems['OnePassDirect'].cues)
        run, _ = profile.calls(systems, Tokenizer(), 'mosi', clips(), 'cpu')
        ref = run['OnePass']()
        for name in profile.METHODS:
            with profile.Flops() as counter:
                out = run[name]()
            self.assertGreater(counter.total,0)
            if name in ('Batch4','SharedKV'):
                for role in c.ROLES:
                    torch.testing.assert_close(out[role]['score'],ref[role]['score'], atol=1e-4,rtol=0)
        with profile.Flops() as count:
            torch.ones(4,5) @ torch.ones(5,6)
        self.assertEqual(count.total,240)

    def test_groups_and_format(self):
        groups = list(profile.select('sims', np.arange(40), np.ones(40)))
        self.assertEqual([ix[0] for name, ix in groups], [10]*3+[20]*3+[30]*3)
        lengths = np.repeat([39,40,64,65,128,129], 4)
        for name, ix in profile.select('mosei', np.arange(len(lengths)), lengths):
            low, high = map(int,name.split('_')[1:])
            self.assertTrue(((lengths[ix]>=low)&(lengths[ix]<=high)).all())
        with self.assertRaises(ValueError):
            list(profile.select('mosei', [1,2], [50,88]))
        stats = {k:dict(ms=[2 if k=='OnePass' else 4]*10, peak=2**21,
                        extra=2**20, flops=3*10**12) for k in profile.METHODS}
        rows = list(profile.format_rows(stats, dict(batch=8), ['B1']))
        r = rows[1]
        self.assertEqual([r[k] for k in ('ratio_vs_onepass','speedup_over_onepass','TFLOPs',
                         'extra_MiB','peak_MiB','clips_per_sec','synthetic_weights')], [2,.5,3,1,2,2000,True])


class Archives(unittest.TestCase):
    def test_guards_and_resume(self):
        with patch.dict(os.environ, SLURM_JOB_ID=''):
            with self.assertRaises(ValueError):
                c.gpu()
        with c.claim('cpu-contract'):
            with self.assertRaises(FileExistsError):
                with c.claim('cpu-contract'):
                    self.fail('Double claim')
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            file = Path(temp)/'test.npz'
            self.assertIsNone(llama.resume(file, {}))
            c.data.save_npz(file, ids=['x'])
            c.save(file.with_suffix('.json'), dict(inputs={}, sha256=c.sha(file)))
            self.assertEqual(llama.resume(file,{})['ids'][0], 'x')
            with self.assertRaises(ValueError):
                llama.resume(file, {'changed':True})
            file.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                llama.resume(file,{})
        with self.assertRaises(ValueError):
            c.align(dict(ids=['a','b']), ['b','a'])

    def test_actual_batches_and_checkpoints(self):
        c.protocol_check()
        c.backbone('qwen')
        tok = models.tokenizer('qwen')
        # Meta tensors validate all parameter names, shapes and dtypes without allocating 7B weights.
        cfg = Qwen2Config.from_pretrained(models.QWEN, local_files_only=True)
        cfg.max_position_embeddings = 256
        cfg._attn_implementation = 'eager'
        with torch.device('meta'):
            core = base.Qwen25(Qwen2Model(cfg))
        for ds in (*c.SMALL,'mosei'):
            bundles = profile.load(ds)
            self.assertEqual(len(bundles), 2 if ds=='mosei' else 4)
            with torch.no_grad(), torch.device('meta'):
                systems = profile.paths(core, ds, [50,51], 'meta', bundles)
            self.assertEqual(len(systems), 4)
            groups = list(profile.validation_groups(ds,tok))
            self.assertEqual(len(groups), 6 if ds=='mosei' else 9)
            self.assertEqual([len(g[-1]) for g in groups],list(profile.BATCHES)*(len(groups)//3))

    def test_llama_archives(self):
        c.protocol_check()
        c.backbone('llama')
        cfg = LlamaConfig.from_pretrained(models.LLAMA, local_files_only=True)
        cfg._attn_implementation = 'eager'
        tok = models.tokenizer('llama')
        for ds in c.SMALL:
            root = c.ACL/'llama/v3'/ds
            src = c.source(ds, 'test', 'G')
            presence = np.column_stack([s.index[:,2]>0 for s in src.sequences.values()])
            z = src.labels.astype(float)/c.scale(ds)
            ctx = c.readout(root)['context']['full']
            ref = zero.acl_test(root, src.ids, z)
            with torch.device('meta'), patch.object(models, 'llama', return_value=base.Qwen25(LlamaModel(cfg))):
                model = models.build('llama', 'v3', ds, tok, 'meta')
            for i, seed in enumerate(c.SEEDS):
                c.tr._restore(model, c.checkpoint(root,seed)['weights'])
                plan, _ = c.donor(ds,seed,src.ids,z,presence)
                self.assertEqual(len(plan['ids']), presence.all(1).sum())
                raw = c.align(c.npz(c.artifact(root/'assess/0',f'test_{seed}.npz')),src.ids,presence=presence)
                np.testing.assert_allclose(zero.predict(raw,ds,ctx)[:,4],ref['full'][i],atol=1e-12,rtol=0)

    def test_all_oof_and_subsets(self):
        c.protocol_check()
        self.assertEqual(len(zero.csv_rows(c.P0/'subsets.csv')),240)
        self.assertEqual(len(zero.nossd()),64)
        for ds in c.DS:
            train = zero.oof(c.V3/ds,ds)
            frozen = c.read(c.verify(c.V3/ds/'readouts/fits.json'))
            self.assertEqual(len(train['ids']),frozen['n_oof'])
            for split in ('valid','test'):
                tabs, refs = zero.deploy(ds,split)
                self.assertFalse(set(tabs[0]['ids']).intersection(train['ids']))
                for raw, ref in zip(tabs,refs):
                    np.testing.assert_allclose(zero.predict(raw,ds,frozen['preprocessing']),ref,atol=1e-9,rtol=0)


class InterventionTests(unittest.TestCase):
    def test_sign_and_decomposition(self):
        t = np.array([-1., 0., 1., -0.])
        f = np.array([.3, .5, -.4, .7])
        np.testing.assert_array_equal(locked.lock(t, f), [-.3, 0, .4, 0])
        m, s = locked.components(f, t)
        np.testing.assert_allclose(s, [.6, 0, .8, 0])
        np.testing.assert_allclose(m+s, abs(f-t), rtol=0, atol=1e-15)
        ids = np.array(['a$_$0','a$_$1','b$_$0','b$_$1'])
        clean = np.tile(t, (3,1))
        swap = np.tile(f, (3,1))
        r = locked.metrics(ids, t, clean, clean, swap)
        self.assertAlmostEqual(r['delta_M']+r['delta_S'],r['delta_free_mae'],14)
        self.assertAlmostEqual(r['locked_gain_clean']-r['locked_gain_swap'],r['delta_locked_mae'],14)
        self.assertEqual(r['n_groups'],2)

    def test_published_polarity(self):
        for ds in c.DS:
            ref = c.npz(c.verify(c.TEST/ds/'readouts/test_1111.npz'))
            ix = np.flatnonzero(ref['presence'].all(1))
            for bb in (('qwen','llama') if ds in c.SMALL else ('qwen',)):
                text = locked.independent(bb, ds, ref['ids'], ref['z'])
                checks = locked.parity(bb, ds, ix, text)
                self.assertEqual(len(checks), 2)
                self.assertLess(max(r['max_seed_error'] for r in checks), 1e-14)

    def test_within_and_zero(self):
        ids = np.array(['a$_$0','b$_$0','a$_$1','b$_$1','b$_$2','c$_$0'])
        mask = iv.eligible(ids)
        np.testing.assert_array_equal(mask, [1,1,1,1,1,0])
        with self.assertRaises(ValueError):
            iv.derangement(ids,1111)
        g = c.sc.rr._groups(ids[mask])
        for seed in c.SEEDS:
            d = iv.derangement(ids[mask],seed)
            np.testing.assert_array_equal(d,iv.derangement(ids[mask],seed))
            np.testing.assert_array_equal(g[d],g)
            self.assertTrue((d!=np.arange(5)).all())
            np.testing.assert_array_equal(np.sort(d),np.arange(5))
        rows = clips()
        r = rows[2]
        for j, name in enumerate(('audio','vision')):
            zero = iv.transform(r,iv.ZERO,'AV'[j])
            self.assertTrue(zero['presence'].all())
            self.assertTrue(torch.equal(zero['quality'],r['quality']))
            self.assertEqual(zero[name+'_lengths'],len(r[name]))
            self.assertFalse(zero[name].any())
            removed = iv.transform(r,iv.REMOVE,'AV'[j])
            self.assertFalse(removed['presence'][j])
            self.assertEqual(removed['quality'][j],0)
            self.assertEqual(removed[name+'_lengths'],0)
            self.assertTrue(r['presence'].all() and r[name].any())
            other = iv.transform(r,iv.WITHIN,'AV',rows[0])
            self.assertIs(other[name],rows[0][name])
            self.assertEqual(other['id'],r['id'])

    @torch.no_grad()
    def test_tiny_interventions(self):
        torch.manual_seed(171)
        rows = clips()
        for i, row in enumerate(rows):
            row['id'] = f'group{i//2}$_${i}'
        ids = np.array([r['id'] for r in rows])
        d = iv.derangement(ids, 1111)
        tok = Tokenizer()
        ctx, _ = iv.calibration('OnePass','mosi')
        w = np.array(ctx['static_simplex'])
        net = base.OnePassModelV3(backend(),'mosi',prompt_ids=[50,51,52],split_at=2,refresh_at=3).eval()
        for model in ('OnePass','C3'):
            if model == 'C3':
                iv.controls.configure(net,'C3')
            batches = iv.layout(rows, tok, model)
            def run(batch):
                return iv.forward(net,batch,batches,base.make_collator(tok,'mosi'),'mosi',ctx,'cpu')
            clean, code = run(rows)
            self.assertTrue((code==3).all())
            for condition in (iv.WITHIN, iv.ZERO, iv.REMOVE):
                if model=='C3' and condition==iv.REMOVE:
                    continue
                x = iv.simulate(run,rows,clean,condition,np.ones(len(rows),bool),d)
                iv.validate(dict(x,ids=ids),model,condition,w)
                leak = abs(x['A'][:,2]-clean[:,2]).max()
                self.assertEqual(leak==0, model=='OnePass')
                if condition == iv.REMOVE:
                    for mode, expected in [('A',2),('V',1),('AV',0)]:
                        p, actual = run([iv.transform(r,condition,mode) for r in rows])
                        self.assertTrue((actual==expected).all())
                        np.testing.assert_allclose(p[:,4],p[:,:4]@w[expected],rtol=0,atol=1e-12)
                    np.testing.assert_array_equal(x['AV'][:,4],clean[:,0])

    def test_matched_archives(self):
        for ds, count in [('mosi',685),('sims',452)]:
            ids, z, plans = locked.plans(ds)
            text = locked.independent('qwen',ds,ids,z)
            for model in (('OnePass','C3') if ds=='sims' else ('OnePass',)):
                ctx, _ = iv.calibration(model,ds)
                weights = np.array(ctx['static_simplex'])
                blocks = []
                for seed,(plan,_) in zip(c.SEEDS, plans):
                    scores,_ = iv.cross_source(model,ds,seed,plan)
                    paired = iv.eligible(plan['ids'])
                    self.assertEqual(paired.sum(),count)
                    x = dict(**scores, paired=paired, codes=[3]*4, weights=weights[[3]*4],
                             **{k:plan[k] for k in ('ids','ix','y')})
                    iv.validate(x,model,iv.CROSS,weights)
                    blocks.append(x)
                    if model=='C3':
                        c.checkpoint(c.P0/model/ds, seed)
                rows, polarity = iv.summarize(model,ds,{iv.CROSS:blocks},text)
                self.assertEqual((len(rows),len(polarity)),(3,6))
                self.assertTrue(all(r['n_clips']==count for r in rows+polarity))
                self.assertIn('Mixed differences', iv.report(rows,polarity))

    def test_condition_resume(self):
        # Exercise NPZ and receipt publication using an additive CPU fixture.
        # One real plan ensures that the five singleton recipients are filtered correctly.
        _, _, plans = locked.plans('sims')
        plan, digest = plans[0]
        ctx, fit_hash = iv.calibration('OnePass', 'sims')
        args = ('OnePass', 'sims', 1111, plan, digest, ctx, fit_hash)
        weights = np.array(ctx['static_simplex'])
        calls = []

        def fixture(root, seed, plan):
            calls.append(seed)
            rows = []
            for i in range(len(plan['ids'])):
                rows.append(dict(audio=torch.tensor([i+1.]), vision=torch.tensor([i+2.]),
                                 audio_lengths=torch.tensor(1), vision_lengths=torch.tensor(1),
                                 presence=torch.ones(2,dtype=torch.bool), quality=torch.ones(2)))

            def run(batch):
                code = np.stack([r['presence'].numpy() for r in batch]) @ np.array([1,2])
                a, v = [np.array([r[k].item() for r in batch])/500 for k in ('audio','vision')]
                h = np.column_stack((np.zeros_like(a),a,v,a+v))
                return np.column_stack((h,(h*weights[code]).sum(1))), code
            return run, rows

        with tempfile.TemporaryDirectory(dir=OUT) as tmp, patch.object(iv,'DEST',Path(tmp)), \
                patch.dict(os.environ,SLURM_JOB_ID='cpu-fixture'), patch('builtins.print'):
            x = iv.collect_seed(*args,fixture)
            self.assertEqual([len(b['ids']) for b in x.values()], [457,452,457,457])
            y = iv.collect_seed(*args,fixture)
            self.assertEqual(calls,[1111])
            for k in x:
                np.testing.assert_array_equal(x[k]['mixed_F'],y[k]['mixed_F'])
            (Path(tmp)/'OnePass/sims/fixed_zeros/1111.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                iv.collect_seed(*args,fixture)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
