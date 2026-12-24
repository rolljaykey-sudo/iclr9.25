"""CPU-only tests. The native test instantiates a tiny random GLM, never the 6B weights."""
import importlib.util
import json
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import norm, wasserstein_distance
import torch
from torch import nn

from comor_tier1 import audit, trainer
from comor_tier1.backbone import load_local, native_classes
from comor_tier1.data import BACKBONE, BASE, Corpus, collate, embedding_rms, repair, SPECS
from comor_tier1.math_utils import diagnostics, hl_gauss, losses, loss_terms, wasserstein
from comor_tier1.metrics import metrics
from comor_tier1.model import (CoMoR, ExactGELU, PairwiseRouter, Router, VARIANTS, FullRankTokenProjector, TemporalModalityEncoder,
                               SharedBasisTokenProjector, compact_left_padding, null_directions, rotate)

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def synthetic(n, shift=0.):
    rng = np.random.default_rng(5200 + n)
    result = dict(id=[f"v{i % 3}$_${i}" for i in range(n)],
                  raw_text=[("hey" * (i + 1)).encode() for i in range(n)],
                  regression_labels=np.linspace(-1, 1, n, dtype=np.float32))
    for sensor, dim in (("audio", 3), ("vision", 5)):
        x = rng.normal(size=(n, 7, dim)).astype(np.float32) + shift
        x[:, 5:] = 0
        x[0, 0, 0] = np.inf
        x[1, 2, 1] = np.nan
        x[:, :5, -1] = 8 + shift
        result[sensor] = x
        result[sensor + "_lengths"] = np.full(n, 3)
    return result


class NativeTest(unittest.TestCase):
    def test_native_small_model_bf16(self):
        Config, Model, Tokenizer = native_classes(BACKBONE)
        tok = Tokenizer(vocab_file=str(BACKBONE / "tokenizer.model"))
        self.assertEqual(tok.get_prefix_tokens(), [64790, 64792])
        cfg = Config(num_layers=28, hidden_size=16, num_attention_heads=2,
                     kv_channels=8, ffn_hidden_size=32, padded_vocab_size=65024,
                     seq_length=256, multi_query_attention=True, multi_query_group_num=2,
                     original_rope=True, torch_dtype=torch.float32)
        llm = Model(cfg, empty_init=False)
        for name, p in llm.named_parameters():
            if "layernorm" in name:
                nn.init.ones_(p)
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            for name in ("modeling_chatglm.py", "configuration_chatglm.py",
                         "tokenization_chatglm.py", "tokenizer.model"):
                shutil.copyfile(BACKBONE / name, Path(work) / name)
            llm.half().save_pretrained(work, safe_serialization=False)
            llm, tok = load_local(work, torch.device("cpu"))
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in llm.parameters()))
            self.assertFalse((Path(work) / "__pycache__").exists())
        model = CoMoR(llm, tok, [3, 5], 3, "en")
        batch = collate([dict(ids="abc", labels=torch.tensor(.6), text_ids=torch.tensor([5, 7]),
                              audio=torch.randn(4, 3), vision=torch.randn(4, 5),
                              audio_mask=torch.ones(4, dtype=torch.bool),
                              vision_mask=torch.ones(4, dtype=torch.bool))])
        result = model(batch)
        result["loss"].backward()
        self.assertEqual(result["logits"].shape, (1, 31))
        self.assertGreater(model.encoders[0].queries.grad.norm().item(), 0)
        self.assertGreater(model.router.net[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in llm.parameters()))


class Tokenizer:
    @staticmethod
    def get_command(s):
        return {"[gMASK]": 64790, "sop": 64792}[s]

    @staticmethod
    def encode(s, add_special_tokens):
        assert not add_special_tokens
        return [ord(t) % 80 + 1 for t in s]


class TinyRMSNorm(nn.Module):
    def forward(self, x):
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype)


class TinyBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.calls = 0
        self.input_layernorm = TinyRMSNorm()
        self.proj = nn.Linear(h, h, bias=False)

    def forward(self, h, mask):
        self.calls += 1
        x = self.input_layernorm(h)
        x = self.proj(x).float() * mask
        return h + (.15 * x.cumsum(0) / mask.cumsum(0).clamp_min(1)).to(h.dtype)


class TinyGLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(64794, 16)
        nn.init.normal_(self.words.weight, std=.0175)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(TinyBlock(16) for _ in range(28))
        self.encoder.final = TinyRMSNorm()
        self.calls = []

    def get_input_embeddings(self):
        return self.words

    def forward(self, input_ids, position_ids, attention_mask, inputs_embeds, use_cache,
                output_hidden_states, return_dict):
        b, s = input_ids.shape
        assert tuple(inputs_embeds.shape) == (s, b, 16)
        assert inputs_embeds.dtype == torch.bfloat16
        assert not use_cache and output_hidden_states and return_dict
        assert torch.equal(position_ids, (attention_mask.cumsum(-1) - 1).clamp_min(0))
        assert (attention_mask.diff() >= 0).all()
        assert not self.training
        self.calls.append((torch.is_grad_enabled(), inputs_embeds.detach(), attention_mask))
        states = [inputs_embeds]
        for layer in self.encoder.layers:
            states.append(layer(states[-1], attention_mask.T[..., None]))
        return SimpleNamespace(hidden_states=tuple(states), last_hidden_state=self.encoder.final(states[-1]))


class TinyLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16)
        self.transformer = TinyGLM()
        self.bfloat16()


class Fixture(unittest.TestCase):
    def setUp(self):
        trainer.seed_all(1111)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.raw = dict(train=synthetic(9), valid=synthetic(5, 80), test=synthetic(6, -40))
        self.path = self.folder / "clips.pkl"
        self.corpus = self.load()
        self.model = CoMoR(TinyLLM(), Tokenizer(), [3, 5], 1., "cn")
        self.batch = collate([self.corpus.train[i] for i in range(4)])
        self.config = dict(seed=1111, dataset="sims", variant="full", epochs=4, patience=2,
                           microbatch=4, accum=2, lr=3e-4)

    def load(self, stats=None):
        with self.path.open("wb") as f:
            pickle.dump(self.raw, f)
        return Corpus(self.path, Tokenizer(), stats)


class DataTest(Fixture):
    def test_train_only_and_padding(self):
        self.assertEqual(len(self.corpus.train), 9)
        self.assertEqual(set(self.corpus.loaded), {"train"})
        for key in ("audio", "vision"):
            values = self.corpus.train.sensors[key].numpy()
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue((values[:, 5:] == 0).all())
            self.assertTrue((values[:, :5, -1] == 0).all())
            self.assertEqual(self.corpus.stats[key]["std"][-1], 1e-6)
            expected = self.raw["train"][key][:, :5].astype(float)
            expected[~np.isfinite(expected)] = 0
            np.testing.assert_allclose(self.corpus.stats[key]["mean"], expected.mean((0, 1)))
            np.testing.assert_allclose(values[:, :5, :-1].std((0, 1)), 1, atol=1e-6)
            self.assertTrue(self.batch[key + "_mask"].all())
            for split in ("valid", "test"):
                self.assertLessEqual(self.corpus.split(split).sensors[key].abs().max(), 5)
            self.raw["test"][key] *= 99
            self.raw["valid"][key] += 999
            other = self.load()
            torch.testing.assert_close(self.corpus.train.sensors[key], other.train.sensors[key])
        self.raw["train"]["audio"] += 10
        reused = self.load(self.corpus.stats)
        self.assertEqual(float(reused.train.sensors["audio"][0, 1, -1]), 5.)

    def test_effective_length(self):
        x = np.zeros((4, 6, 2))
        x[2, 4] = -1
        x[3, 5] = -np.inf
        _, valid = repair(x, [0, 99, 2, 3])
        np.testing.assert_array_equal(valid.sum(1), [1, 6, 5, 3])
        self.assertTrue((np.diff(valid.astype(int)) <= 0).all())

    def test_tokenization_and_rms(self):
        self.raw["train"]["raw_text"][0] = ("情" * 555).encode()
        data = self.load().train
        self.assertEqual(len(data.text[0]), 512)
        self.assertEqual(data.text[0][0], ord("情") % 80 + 1)
        self.assertTrue(self.batch["text_mask"][:, -1].all())
        self.assertEqual(self.batch["text_mask"].dtype, torch.bool)
        self.assertEqual(self.batch["labels"].dtype, torch.float32)
        emb = self.model.llm.transformer.words
        expected = emb(torch.cat(data.text)).double().square().mean().sqrt()
        self.assertAlmostEqual(embedding_rms(emb, data), expected.item(), places=7)
        self.assertEqual(self.batch["ids"][0], "v0$_$0")
        self.assertEqual([s.scale for s in SPECS.values()], [3, 1, 3, 1])

    def test_compact(self):
        x = torch.arange(10.).view(2, 5, 1).requires_grad_()
        mask = torch.tensor([[1, 0, 1, 0, 1], [0, 0, 1, 1, 1]], dtype=torch.bool)
        y, valid, pos = compact_left_padding(x, mask)
        self.assertEqual(y[0, :, 0].tolist(), [0, 0, 0, 2, 4])
        self.assertEqual(pos[0].tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(valid.sum().item(), 6)
        y.sum().backward()
        torch.testing.assert_close(x.grad.squeeze(-1), mask.float())


class MathTest(unittest.TestCase):
    def test_gelu_derivative(self):
        x = torch.linspace(-5, 5, 1280).view(4, 64, 5).requires_grad_()
        y = ExactGELU()(x)
        y.sum().backward()
        a = x.detach().numpy()
        np.testing.assert_allclose(y.detach(), a * norm.cdf(a), atol=5e-7)
        np.testing.assert_allclose(x.grad, norm.cdf(a) + a * norm.pdf(a), atol=5e-7)

    def test_hl_gauss_and_loss(self):
        a = torch.linspace(-1, 1, 31)
        z = torch.tensor([-1., -.55, 0., .55, 1.])
        q = hl_gauss(z, a)
        edges = np.r_[-1., (a.numpy()[1:] + a.numpy()[:-1]) / 2, 1.]
        mass = np.diff(norm.cdf((edges[None] - z.numpy()[:, None]) / .05))
        np.testing.assert_allclose(q, mass / mass.sum(-1, keepdims=True), atol=3e-7)
        torch.testing.assert_close(q.sum(-1), torch.ones(5))
        torch.testing.assert_close(q, q.flip([0, 1]))
        self.assertAlmostEqual((q[-1] @ a).item(), .96324, places=4)
        fused = torch.zeros(5, 31)
        diag = torch.zeros(5, 3, 31, requires_grad=True)
        presence = torch.tensor([[1, 1, 0]] * 5, dtype=torch.bool)
        main, aux = losses(fused, diag, z * 3, presence, a, 3)
        self.assertAlmostEqual(main.item(), (2 * .95 + 2 * .5) / 5 + .2 * np.log(31), places=5)
        torch.testing.assert_close(main, aux)
        aux.backward()
        self.assertEqual(diag.grad[:, 2].abs().sum(), 0)
        self.assertGreater(diag.grad[:, :2].abs().sum(), 0)

    def test_w1_entropy_and_presence(self):
        a = np.linspace(-1, 1, 31)
        p, q = torch.randn(2, 10, 31).softmax(-1)
        for v, u, w in zip(p, q, wasserstein(p, q)):
            self.assertAlmostEqual(w.item(), wasserstein_distance(a, a, v.numpy(), u.numpy()) / 2, places=6)
        self.assertAlmostEqual(wasserstein(torch.eye(31)[0], torch.eye(31)[-1]).item(), 1.)
        presence = torch.tensor([[True, False, True]])
        p, c, u = diagnostics(torch.zeros(1, 3, 31), presence)
        torch.testing.assert_close(u, presence.float())
        torch.testing.assert_close(c, torch.zeros_like(c))
        self.assertTrue(torch.allclose(p, torch.full_like(p, 1/31)))

    def test_all_routers_and_ablation_features(self):
        present = torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.bool)
        logits = torch.randn(2, 3, 31, requires_grad=True)
        p, c, u = diagnostics(logits, present)
        self.assertEqual(c[1, 0], 0)
        self.assertEqual(c[1, 2], 0)
        for variant in VARIANTS:
            r = Router(variant)
            x = r.features(p, c, u, present)
            self.assertEqual(x.shape, (2, 102))
            self.assertFalse(x.requires_grad)
            torch.testing.assert_close(x[:, 93:96], c*int(variant not in ("no_conflict", "no_cu")))
            torch.testing.assert_close(x[:, 96:99], u*int(variant not in ("no_uncertainty", "no_cu")))
            w = r(p, c, u, present)
            torch.testing.assert_close(w, present.float() / present.sum(1, keepdim=True))
            override = torch.tensor([[.1, .2, .7], [.5, 0, .5]])
            torch.testing.assert_close(r(p, c, u, present, override), override)
            if variant != "uniform":
                w[:, 0].sum().backward()
                self.assertIsNone(logits.grad)
                self.assertGreater(sum(v.grad.abs().sum() for v in r.parameters()), 0)
            with self.assertRaises(ValueError):
                r(p, c, u, present, torch.ones_like(w)/3)
            with self.assertRaises(ValueError):
                r(p, c, u, torch.zeros_like(present))

    def test_temporal_padding_independent_slots(self):
        encoder = TemporalModalityEncoder(5).eval()
        x = torch.randn(2, 8, 5)
        mask = torch.arange(8)[None] < torch.tensor([4, 6])[:, None]
        pooled = encoder(x, mask)
        x[~mask] = 1.e5
        torch.testing.assert_close(encoder(x, mask), pooled)
        torch.testing.assert_close(encoder(x[:1, :4], mask[:1, :4]), pooled[:1])
        p = FullRankTokenProjector(hidden_size=16)
        self.assertTrue(all(m.bias is None for m in p.slots))
        z = p(pooled, .0175)
        self.assertEqual(torch.linalg.matrix_rank(z[0]), 4)
        torch.testing.assert_close(z.square().mean(-1).sqrt(), torch.full((2, 4), .0175))
        self.assertTrue(torch.isfinite(encoder(x, torch.zeros_like(mask))).all())

    def test_directional_gate(self):
        n = null_directions(16)
        flat = n.flatten(0, 1)
        torch.testing.assert_close(flat @ flat.T, torch.eye(8))
        self.assertTrue(torch.equal(n, null_directions(16)))
        z = torch.randn(4, 2, 4, 16, requires_grad=True)
        w = torch.tensor([[1., 0., 0.], [0., 1., 0.], [.9, .1, 0.], [.1, .9, 0.]], requires_grad=True)
        r = rotate(z, w, n, .0175)
        self.assertEqual(r.dtype, torch.float32)
        torch.testing.assert_close(r.square().mean(-1).sqrt(), torch.full((4, 2, 4), .0175))
        torch.testing.assert_close(r[0], n * .07)
        self.assertLess((r[1, 0] * n[0]).sum(-1).abs().max(), 1e-6)
        r.sum().backward()
        self.assertGreater(w.grad[:, 1].abs().max(), 0)
        self.assertGreater(z.grad.norm(), 0)
        self.assertEqual(w.grad[:, 0].abs().max(), 0)
        self.assertTrue(torch.isfinite(rotate(torch.zeros_like(z), w, n, .0175)).all())


class ModelTest(Fixture):
    def test_layout_and_checkpoint_backward(self):
        model = self.model.train()
        core = model.llm.transformer
        self.assertFalse(any(m.training for m in model.llm.modules()))
        self.assertTrue(core.encoder.gradient_checkpointing)
        self.assertTrue(model.readout.training)
        views = []
        hook = model.readout.register_forward_pre_hook(lambda _, inputs: views.append(inputs[0]))
        out = model(self.batch)
        hook.remove()
        self.assertEqual(len(views), 3)
        self.assertEqual([v[0].requires_grad for v in views], [False, True, True])
        self.assertEqual([c[0] for c in core.calls], [False, True, True])
        self.assertEqual([c[1].shape[1] for c in core.calls], [4, 8, 4])
        self.assertEqual(out["logits_diag"].shape, (4, 3, 31))
        self.assertEqual(out["logits"].dtype, torch.float32)
        torch.testing.assert_close(model.readout.beta.softmax(0), torch.full((3,), 1/3))
        torch.testing.assert_close(out["loss"], out["fused_loss"] + .3 * out["diagnostic_loss"])
        torch.testing.assert_close(out["y_hat"], out["p_fused"] @ model.anchors)
        for _, inputs, masks in core.calls:
            for i in range(len(masks)):
                real = inputs[:, i][masks[i].bool()]
                torch.testing.assert_close(real[:2], core.words(model.prefix))
        for i, key in enumerate(("diag_prompt", "diag_prompt", "fused_prompt")):
            tail = core.words(getattr(model, key))
            torch.testing.assert_close(core.calls[i][1][-len(tail):, 0], tail)
        for layer in core.encoder.layers:
            self.assertEqual(layer.block.calls, 3)
        out["loss"].backward()
        for layer in core.encoder.layers:
            self.assertEqual(layer.block.calls, 5)
        for group in (model.encoders, model.projectors, model.readout, model.router):
            self.assertTrue(all(p.dtype == torch.float32 and p.grad is not None for p in group.parameters()))
            self.assertGreater(sum(p.grad.norm() for p in group.parameters()), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.llm.parameters()))
        self.assertEqual(model.router.net[0].weight.grad.norm(), 0)
        self.assertGreater(model.router.net[-1].weight.grad.norm(), 0)
        self.assertFalse(model.null_dirs.requires_grad)
        self.assertGreater(trainer.directional_distance(model, self.batch), .05)
        self.assertFalse(core.encoder.gradient_checkpointing)

    def test_no_leakage_absent_and_override(self):
        self.model.eval()
        present = torch.tensor([[1, 1, 0]] * 4, dtype=torch.bool)
        with torch.no_grad():
            ref = self.model(self.batch, presence=present)
            self.batch["vision"].normal_(0, 10)
            other = self.model(self.batch, presence=present)
            torch.testing.assert_close(ref["logits"], other["logits"])
            self.assertEqual(ref["weights"][:, 2].max(), 0)
            w = torch.tensor([[0., 1., 0.]] * 4)
            changed = self.model(self.batch, presence=present, weights_override=w)
            self.assertGreater((ref["logits"] - changed["logits"]).abs().max(), 0)
            torch.testing.assert_close(changed["logits_diag"], other["logits_diag"])
            self.batch["audio"].normal_()
            new = self.model(self.batch)
            torch.testing.assert_close(ref["logits_diag"][:, 0], new["logits_diag"][:, 0])
            absent_text = torch.tensor([[0, 1, 1]] * 4, dtype=torch.bool)
            a = self.model(self.batch, presence=absent_text)
            self.batch["text_ids"].fill_(44)
            b = self.model(self.batch, presence=absent_text)
            torch.testing.assert_close(a["logits"], b["logits"])

    def test_preflight_and_state(self):
        info = trainer.preflight(self.model, self.corpus, self.config)
        self.assertTrue(info["checkpoint_parity"])
        self.assertGreater(info["gradient_norms"]["router.net.0"], 0)
        ck = trainer.checkpoint(self.model, self.corpus.stats, self.config, 7, .305)
        self.assertFalse(any(k.startswith("llm.") for k in ck["model"]))
        self.assertTrue("null_dirs" in ck["model"] and "rho" in ck["model"])
        self.assertEqual(ck["stats"].keys(), {"audio", "vision"})
        del ck["model"]["anchors"]
        with self.assertRaises(ValueError):
            trainer.restore(self.model, ck)

    def test_constant_router_training(self):
        for variant in ("uniform", "global"):
            self.model.router = Router(variant)
            result = trainer.preflight(self.model, self.corpus, self.config)
            self.assertEqual("router" in result["gradient_norms"], variant == "global")


class MetricsTest(unittest.TestCase):
    def test_against_metrics_top(self):
        path = BASE / "MSE-Adapter/MSE-ChatGLM3-6B/utils/metricsTop.py"
        spec = importlib.util.spec_from_file_location("reference_metrics", path)
        reference = importlib.util.module_from_spec(spec)
        with patch.object(sys, "dont_write_bytecode", True):
            spec.loader.exec_module(reference)
        original = reference.MetricsTop(SimpleNamespace(train_mode="regression"))
        rng = np.random.default_rng(14)
        edges = [-4., -2.5, -1.5, -1., -.7, -.4, -.1, 0., .1, .4, .7, 1., 2.5, 3.5]
        for dtype in (np.float32, np.float64):
            y = np.r_[edges, rng.normal(size=1000)].astype(dtype)
            p = np.r_[edges[::-1], rng.normal(size=1000)].astype(dtype)
            for ds in SPECS:
                ref = original.getMetics(ds)(torch.from_numpy(p), torch.from_numpy(y))
                actual = metrics(ds, p, y)
                for key in ref:
                    self.assertAlmostEqual(float(ref[key]), actual[key], places=10, msg=f"{ds} {key}")
                a, b = (p, y) if SPECS[ds].scale == 3 else (p.clip(-1, 1), y.clip(-1, 1))
                self.assertEqual(actual["MAE_unrounded"], np.mean(np.abs(a.astype(float)-b.astype(float))))
        self.assertIsNone(metrics("sims", np.ones(3), np.arange(3.))["Corr"])

    def test_cross_source_and_shuffle(self):
        ids = [f"video{i%3}$_${i}" for i in range(15)]
        idx = audit.cross_source(ids)
        self.assertTrue((idx == audit.cross_source(ids)).all())
        self.assertEqual(sorted(idx), list(range(15)))
        self.assertTrue((idx % 3 != np.arange(15) % 3).all())
        with self.assertRaises(ValueError):
            audit.cross_source(["a$_$0", "a$_$1"])
        presence = np.asarray([[1, 1, 1], [1, 0, 1]] * 4)
        order = audit.shuffle_indices(presence, 1111)
        np.testing.assert_array_equal(presence[order], presence)
        shift = audit.change("mosi", [1, 1], [1, 1], [0, 1])
        self.assertEqual(shift["delta_mae"], .5)
        self.assertEqual(shift["polarity_flip_rate"], .5)

    def test_token_summary(self):
        x = np.random.default_rng(325).normal(size=(5, 20))
        units = x / np.linalg.norm(x, axis=1, keepdims=True)
        stats = audit.token_summary(len(x), x.sum(0), np.square(x).sum(), units.sum(0))
        self.assertAlmostEqual(stats["relative_variation"], np.sqrt(x.var(0).mean()/np.square(x).mean()))
        self.assertAlmostEqual(stats["pairwise_cosine"], (units @ units.T)[~np.eye(len(x), dtype=bool)].mean())


class TrainingTest(Fixture):
    def test_cli_defaults_and_overwrite_guard(self):
        from scripts import run
        for ds in SPECS:
            with patch.object(sys, "argv", ["run.py", "train", "--dataset", ds, "--arch", "tier1"]):
                args = run.arguments()
                self.assertEqual((args.microbatch * args.accum, args.epochs, args.patience), (16, 25, 6))
                self.assertEqual((args.lr, args.seed, args.variant), (.0003, 1111, "full"))
                result = self.folder / ds / "full/seed_1111/result.json"
                result.parent.mkdir(parents=True)
                result.write_text('{"status": "complete"}')
                with patch.object(run, "OUTPUTS", self.folder), self.assertRaises(FileExistsError):
                    run.main()
                self.assertEqual(json.loads(result.read_text())["status"], "complete")

    def test_selection_and_decay(self):
        select = trainer.Selection(2)
        for epoch, score in enumerate([.40004, .40003, .40003, .400031], 1):
            changed = select.consider(epoch, {"metrics": {"MAE": .4, "MAE_unrounded": score}})
            self.assertEqual(changed, epoch in (1, 2))
            self.assertEqual(select.stopped(epoch), epoch == 4)
        self.assertEqual(select.epoch, 2)
        opt = trainer.optimizer_for(self.model)
        no_decay = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
        self.assertIn(id(self.model.readout.norms[1].weight), no_decay)
        self.assertIn(id(self.model.router.net[0].bias), no_decay)
        self.assertNotIn(id(self.model.router.net[0].weight), no_decay)
        self.assertEqual(opt.defaults["eps"], 1e-8)

    def test_last_group_average(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.rho = nn.Parameter(torch.ones(()))

            def forward(self, batch):
                return dict(loss=self.rho * batch["labels"].mean())

        toy = Toy()
        opt = torch.optim.SGD(toy.parameters(), lr=.5)
        value = trainer.update(toy, opt, self.corpus.train, [0, 1, 2, 3, 4], 4)
        self.assertAlmostEqual(value, -.5)
        self.assertAlmostEqual(toy.rho.item(), 1.25)

    def test_fit_reload_audit(self):
        # Force equal rounded MAEs but select epoch 2. The test split is accessed once.
        scores = iter([.40004, .40003, .40003, .40005])
        saved = {}
        def validation(model, ds, data, size, prior):
            self.assertIs(data, self.corpus.loaded["valid"])
            self.assertNotIn("test", self.corpus.loaded)
            self.assertTrue(model.training)
            score = next(scores)
            if score == .40003 and not saved:
                saved["head"] = model.readout.head[-1].weight.detach().clone()
            return {"metrics": {"MAE_unrounded": score}}, None, None

        with patch.object(trainer, "evaluate", side_effect=validation), \
             patch.object(audit, "evaluate", wraps=audit.evaluate) as evaluate, \
             patch.object(audit, "intervene", wraps=audit.intervene) as intervene, \
             patch("builtins.print"):
            result = trainer.fit(self.model, self.corpus, self.config, self.folder)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(intervene.call_count, 28)
        self.assertEqual(result["best_epoch"], 2)
        torch.testing.assert_close(saved["head"], self.model.readout.head[-1].weight)
        self.assertEqual(result["selection_split"], "valid")
        self.assertEqual(len(json.loads((self.folder / "history.json").read_text())), 4)
        reports = json.loads((self.folder / "audit.json").read_text())
        self.assertEqual(len(reports["test"]["shuffled"]["mae"]), 10)
        self.assertEqual(set(reports["test"]["swaps"]), {"A", "V", "AV"})
        self.assertEqual(len((self.folder / "predictions.csv").read_text().splitlines()), 12)
        self.assertTrue((self.folder / "result.json").exists())
        self.assertTrue((self.folder / "best_valid_mae.pt").exists())

    def test_aggregate(self):
        for seed, score in zip((1111, 1113, 1115), (.3, .31, .32)):
            run = self.folder / "sims" / "full" / f"seed_{seed}"
            run.mkdir(parents=True)
            scores = {k + "_unrounded": score for k in ("MAE", "Acc2", "Corr", "F1")}
            audit.write_json(run / "result.json", dict(status="complete", selection_split="valid",
                                                       config=dict(self.config, seed=seed), test=scores))
            new = self.folder / "sims" / "tier1_1_full" / f"seed_{seed}"
            new.mkdir(parents=True)
            row = json.loads((run / "result.json").read_text())
            row["config"]["arch"] = "tier1_1"
            audit.write_json(new / "result.json", row)
        both = trainer.aggregate(self.folder)
        self.assertEqual(set(both), {"sims/full", "sims/tier1_1_full"})
        report = both["sims/full"]
        self.assertAlmostEqual(report["metrics"]["MAE"]["sample_sd"], .01)
        self.assertTrue(report["beats_target"])
        self.assertAlmostEqual(report["difference"], -.039)
        self.assertTrue((self.folder / "summary.md").exists())


class PairwiseTest(unittest.TestCase):
    def setUp(self):
        self.anchors = torch.linspace(-1, 1, 31)
        self.p = torch.eye(31)[[3, 9, 24]].repeat(4, 1, 1).requires_grad_()
        self.c = torch.tensor([[.2, .7, .5]] * 4, requires_grad=True)
        self.u = torch.tensor([[.8, .6, .3]] * 4, requires_grad=True)
        self.mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=torch.bool)
        self.args = self.p, self.c, self.u, self.mask, self.anchors

    def test_features_missingness_and_variants(self):
        phi, valid = PairwiseRouter.features(*self.args)
        self.assertFalse(phi.requires_grad)
        self.assertEqual(phi.dtype, torch.float32)
        torch.testing.assert_close(phi[0], torch.tensor([
            [-.8, -.4, .8, .8, .6, .2, .5, .04],
            [-.8, .6, .8, .8, .3, .7, .5, .35]]))
        self.assertTrue(valid[0].all())
        self.assertFalse(valid[1, 0, 6])
        self.assertFalse(valid[1, 1].any() or valid[2].any())
        self.assertEqual(valid[3].sum(), 2)
        self.assertTrue(valid[3, :, 6].all())
        for variant in VARIANTS:
            router = PairwiseRouter(variant)
            w, g, r, stats = router(*self.args)
            torch.testing.assert_close(g, self.mask[:, 1:].float() / 3)
            torch.testing.assert_close(w[0], torch.tensor([.5, .25, .25]))
            self.assertEqual(w[~self.mask].count_nonzero(), 0)
            self.assertEqual(sum(x.numel() for x in router.parameters()),
                             {"global": 2, "uniform": 0}.get(variant, 18))
            self.assertTrue(all(not x.requires_grad for x in stats))
            torch.testing.assert_close(stats[2], valid.sum(0))
            torch.testing.assert_close(stats[0], (phi * valid).sum(0))
            torch.testing.assert_close(stats[1], (phi.square() * valid).sum(0))
            self.assertFalse(router.ema_init.any())
            if variant != "uniform":
                g.sum().backward()
                self.assertTrue((router.b.grad > 0).all())
            if router.theta.requires_grad:
                disabled = {"no_conflict": [5, 6, 7], "no_uncertainty": [3, 4, 7],
                            "no_cu": [3, 4, 5, 6, 7]}.get(variant, [])
                self.assertTrue((router.theta.grad.norm(dim=1) > 0).all())
                self.assertEqual(router.theta.grad[:, disabled].count_nonzero(), 0)
                router.ema_init.fill_(True)
                router.ema_mean.fill_(.11)
                router.ema_sq.fill_(.11**2)
                actual = router.standardize(phi, valid)
                expected = ((phi - .11) / .05).masked_fill(~valid, 0.)
                expected[..., disabled] = 0.
                torch.testing.assert_close(actual, expected)
                with torch.no_grad():
                    router.theta.fill_(.01)
                w, g, r, _ = router(*self.args)
                torch.testing.assert_close(r, router.b + .01 * expected.sum(-1))
                torch.testing.assert_close(g[0], w[0, 1:] / (w[0, :1] + w[0, 1:]))
        self.assertTrue(all(x.grad is None for x in self.args[:3]))

    def test_ema_zero_singleton_init_and_eval(self):
        router = PairwiseRouter()
        count = torch.tensor([[0, 1, 2, 3, 4, 1, 0, 2]] * 2)
        router.update_stats(count * 2., count * 5., count)
        torch.testing.assert_close(router.ema_init, count >= 2)
        torch.testing.assert_close(router.ema_mean, torch.where(count >= 2, 2., 0.))
        torch.testing.assert_close(router.ema_sq, torch.where(count >= 2, 5., 1.))
        n = torch.tensor([[1, 2, 0, 1, 2, 0, 0, 1]] * 2)
        router.update_stats(n * 4., n * 17., n)
        torch.testing.assert_close(router.ema_mean[0], torch.tensor([0., 4., 2., 2.1, 2.1, 0., 0., 2.1]))
        torch.testing.assert_close(router.ema_sq[0], torch.tensor([1., 17., 5., 5.6, 5.6, 1., 1., 5.6]))
        before = {k: v.clone() for k, v in router.named_buffers()}
        router.eval()
        router.update_stats(n * 9., n * 81., n)
        router(*self.args)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, getattr(router, k)))

    def test_override(self):
        router = PairwiseRouter()
        g = self.mask[:, 1:].float() * .9
        torch.testing.assert_close(router(*self.args, gates_override=g)[1], g)
        for bad in (g[:, :1], g + .01, g * 2, -g, g * float("nan")):
            with self.assertRaises(ValueError):
                router(*self.args, gates_override=bad)

    def test_ce_only_av(self):
        fused = torch.randn(4, 31)
        diag = torch.randn(4, 3, 31, requires_grad=True)
        labels = torch.tensor([-3., -.5, .25, 2.])
        z = labels / 3
        q = hl_gauss(z, self.anchors)
        args = fused, diag, labels, self.mask, self.anchors, 3.
        vec, mat = loss_terms(*args, arch="tier1_1")
        ce = -.2 * (q[:, None] * diag.log_softmax(-1)).sum(-1)
        torch.testing.assert_close(mat[:, 1:], ce[:, 1:])
        original, aux = loss_terms(*args)
        torch.testing.assert_close(vec, original)
        torch.testing.assert_close(mat[:, 0], aux[:, 0])
        self.assertGreater((mat[:, 1:] - aux[:, 1:]).abs().sum(), 0)
        mat.sum().backward()
        torch.testing.assert_close(diag.grad[:, 1:], .2 * (diag[:, 1:].softmax(-1) - q[:, None]))

    def test_alignment(self):
        present = np.ones((3, 3), bool)
        present[2, 1] = False
        for a, b, expected in (([1, 1], [2, 2], 1.), ([1, 0], [0, 1], 0.),
                               ([1, 1], [1, 1], None), ([1, -1], [-1, 1], None)):
            actual = audit.alignment_ratio([a, b, [77, 11]], present)
            self.assertAlmostEqual(actual, expected)


class Tier11Test(Fixture):
    def setUp(self):
        super().setUp()
        self.model = CoMoR(TinyLLM(), Tokenizer(), [3, 5], 1., "cn", arch="tier1_1")
        self.config.update(arch="tier1_1", av_dropout=.2, router_lr=.003, epochs=1)

    def test_missing_streams(self):
        model = self.model.eval()
        for row in ([1, 0, 1], [1, 1, 0], [1, 0, 0]):
            model.zero_grad(set_to_none=True)
            mask = torch.tensor([row] * 4, dtype=torch.bool)
            out = model(self.batch, presence=mask)
            changed = self.batch.copy()
            for i, sensor in enumerate(("audio", "vision")):
                if not row[i + 1]:
                    changed[sensor] = torch.randn_like(changed[sensor]) * 100
                    self.assertEqual(out["gates"][:, i].count_nonzero(), 0)
            with torch.no_grad():
                other = model(changed, presence=mask)
                for key in ("logits", "logits_diag", "gates", "loss"):
                    self.assertTrue(torch.equal(other[key], out[key]))
            self.assertTrue(torch.isfinite(out["loss"]))
            out["loss"].backward()
            for i in range(2):
                for module in (model.encoders[i], model.projectors[i]):
                    for p in module.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
                        if not row[i + 1]:
                            self.assertEqual(p.grad.count_nonzero(), 0)
            if sum(row) == 1:
                self.assertEqual(out["phi_stats"][2].sum(), 0)
                torch.testing.assert_close(out["diagnostic_loss"], out["diag_loss_mat"][:, 0].mean())

    def test_preflight_and_optimizer(self):
        opts = trainer.optimizer_for(self.model, router_lr=.004)
        params = {id(p): (g["lr"], g["weight_decay"]) for g in opts.param_groups for p in g["params"]}
        self.assertEqual(params[id(self.model.router.b)], (.004, 0.))
        self.assertEqual(params[id(self.model.router.theta)], (.004, .01))
        self.assertEqual(params[id(self.model.readout.beta)][0], .0003)
        self.assertEqual(len(params), sum(p.requires_grad for p in self.model.parameters()))
        self.config["av_dropout"] = 1.
        for variant in VARIANTS:
            self.model.router = PairwiseRouter(variant)
            self.config["variant"] = variant
            info = trainer.preflight(self.model, self.corpus, self.config)
            self.assertTrue(info["checkpoint_parity"])
            self.assertTrue(self.model.router.ema_init.all())
            grad = info["gradient_norms"]
            self.assertEqual("router.b" in grad, variant != "uniform")
            if variant not in ("uniform", "global"):
                for m in ("A", "V"):
                    self.assertGreater(grad["router.theta." + m], 0.)
                disabled = self.model.router.DISABLED.get(variant, ())
                self.assertEqual(self.model.router.theta[:, disabled].count_nonzero(), 0)

    def test_legacy_restore_and_cli(self):
        from scripts import run
        legacy = CoMoR(TinyLLM(), Tokenizer(), [3, 5], 1., "cn")
        state = trainer.checkpoint(legacy, {}, {"variant": "full"}, 4, .35)
        self.assertNotIn("arch", state["config"])
        trainer.restore(legacy, state)
        with self.assertRaises(ValueError):
            trainer.restore(self.model, state)
        for command in ("train", "preflight"):
            with patch.object(sys, "argv", ["run.py", command, "--dataset", "sims"]):
                args = run.arguments()
                self.assertEqual((args.arch, args.av_dropout, args.router_lr), ("tier1_1", .2, .003))
                if command == "train":
                    file = self.folder / "sims/tier1_1_full/seed_1111/result.json"
                    file.parent.mkdir(parents=True)
                    file.write_text("{}")
                    with patch.object(run, "OUTPUTS", self.folder), self.assertRaises(FileExistsError):
                        run.main()
                sys.argv.extend(["--arch", "tier1"])
                args = run.arguments()
                self.assertEqual((args.av_dropout, args.router_lr), (0., .0003))

    def test_partition_and_seeded_presence(self):
        import copy
        # Hold feature dropout fixed to isolate accumulation and modality sampling.
        for layer in self.model.modules():
            if isinstance(layer, nn.Dropout):
                layer.eval()
        mask = torch.ones(8, 3, dtype=torch.bool)
        mask[:, 1:] = torch.rand(8, 2, generator=torch.Generator().manual_seed(101114)) >= .2
        self.assertTrue((~mask).any())
        data = self.corpus.train
        with torch.no_grad():
            ref = self.model(collate([data[i] for i in range(8)]), presence=mask)
        models = []
        for micro in (4, 2):
            model = copy.deepcopy(self.model)
            observed = []
            def collect(module, args, output):
                observed.append(output["presence"])
                self.assertFalse(module.router.ema_init.any())
            model.register_forward_hook(collect)
            opt = torch.optim.SGD(model.parameters(), lr=.001)
            with patch.object(model.router, "update_stats", wraps=model.router.update_stats) as commit:
                loss = trainer.update(model, opt, data, list(range(8)), micro,
                                      av_dropout=.2, generator=trainer.presence_rng(1111))
            self.assertEqual(commit.call_count, 1)
            self.assertTrue(torch.equal(torch.cat(observed), mask))
            self.assertAlmostEqual(loss, ref["loss"].item(), places=6)
            for actual, expected in zip(commit.call_args.args, ref["phi_stats"]):
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
            models.append(model)
        for key, value in models[0].state_dict().items():
            torch.testing.assert_close(value, models[1].state_dict()[key], atol=1e-7, rtol=1e-6, msg=key)

    def test_exact_adamw_reduction(self):
        # Exact binary inputs isolate reduction order from BF16 and feature dropout.
        class FixedViews(nn.Module):
            arch = "tier1_1"

            def __init__(self):
                super().__init__()
                self.rho = nn.Parameter(torch.tensor(.25))
                self.router = PairwiseRouter("global")
                self.draws = []

            def forward(self, batch, presence):
                self.draws.append(presence)
                x = batch["labels"] + 1
                phi = x[:, None, None].expand(-1, 2, 8)
                valid = presence[:, 1:, None].expand_as(phi).clone()
                valid[:, :, 6] = presence[:, 1:].all(1, keepdim=True)
                stats = ((phi * valid).sum(0), (phi.square() * valid).sum(0), valid.sum(0))
                return dict(fused_loss_vec=x * self.rho, diag_loss_mat=x[:, None] * self.rho,
                            phi_stats=stats)

        models = []
        for micro in (4, 2):
            model = FixedViews()
            opt = trainer.optimizer_for(model)
            generator = trainer.presence_rng(1111)
            for indices in (list(range(8)), [8, 4, 2, 1, 3]):
                trainer.update(model, opt, self.corpus.train, indices, micro,
                               av_dropout=.2, generator=generator)
            models.append(model)
        self.assertTrue(torch.equal(torch.cat(models[0].draws), torch.cat(models[1].draws)))
        for key, value in models[0].state_dict().items():
            self.assertTrue(torch.equal(value, models[1].state_dict()[key]), key)
        self.assertNotEqual(models[0].rho.item(), .25)
        self.assertTrue(models[0].router.ema_init.all())

    def test_probe_rng(self):
        train = list(range(300))
        class Rows(list):
            ids = train
            labels = torch.arange(300)
        before = torch.random.get_rng_state()
        expected = np.random.default_rng(20261213).choice(300, 256, replace=False).tolist()
        first = trainer.train_probe(Rows(train))
        self.assertEqual(first.indices, expected)
        self.assertEqual(first.labels.tolist(), expected)
        self.assertEqual(trainer.train_probe(Rows(train)).indices, expected)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_fit_probe_and_direct_interventions(self):
        draws = []
        for variant in ("full", "global"):
            outdir = self.folder / variant
            masks = []
            def collect(module, args, output):
                if module.training:
                    masks.append(output["presence"])
            handle = self.model.register_forward_hook(collect)
            self.model.router = PairwiseRouter(variant)
            self.config["variant"] = variant
            with patch("builtins.print"), patch.object(audit, "intervene", wraps=audit.intervene) as calls:
                trainer.fit(self.model, self.corpus, self.config, outdir)
            handle.remove()
            draws.append(torch.cat(masks))
            self.assertEqual(calls.call_count, 28)
            for call in calls.call_args_list:
                self.assertNotIn("weights", call.kwargs)
                if "donor" not in call.kwargs:
                    self.assertEqual(call.kwargs["gates"].shape[1], 2)
            history = json.loads((outdir / "history.json").read_text())
            for view in ("valid", "train_probe"):
                entry = history[0][view]
                self.assertEqual(entry["n"], 5 if view == "valid" else 9)
                self.assertEqual(len(entry["router"]["theta_norms"]), 2)
                self.assertEqual(np.shape(entry["router"]["theta"]), (2, 8))
                self.assertEqual(len(entry["router"]["b"]), 2)
                self.assertEqual(len(entry["alpha"]), 3)
                self.assertIn("CE", entry["diagnostic"]["T"])
                self.assertIn("mean", entry["entropy"]["A"])
                self.assertIn("std", entry["gates"]["V"])
            reports = json.loads((outdir / "audit.json").read_text())
            for report in reports.values():
                self.assertIn("entropy_error_corr", report["diagnostic"]["V"])
                self.assertIn("R", report["log_odds"])
                self.assertEqual(report["router"], entry["router"])
                if variant == "global":
                    self.assertIsNone(report["log_odds"]["R"])
                    self.assertAlmostEqual(report["shuffled"]["shuffle_delta_mae"], 0.)
                    self.assertEqual(report["mean_gate"]["delta_mae"], 0.)
            self.assertTrue((outdir / "predictions.csv").read_text().splitlines()[0].endswith("g_A,g_V,r_A,r_V"))
            ck = torch.load(outdir / "best_valid_mae.pt", map_location="cpu")
            self.assertEqual(ck["config"]["arch"], "tier1_1")
            for key in ("ema_mean", "ema_sq", "ema_init"):
                self.assertTrue(torch.equal(ck["model"]["router." + key], getattr(self.model.router, key)))
        self.assertTrue(torch.equal(*draws))


class AblationTest(Fixture):
    def build(self, loss="hybrid", projector="independent", arch="tier1_1"):
        return CoMoR(TinyLLM(), Tokenizer(), [3, 5], 1., "cn", arch=arch,
                     diag_loss=loss, projector=projector)

    def test_basis_projection(self):
        project = SharedBasisTokenProjector()
        self.assertEqual(sum(p.numel() for p in project.parameters()), 278528)
        self.assertTrue(all(m.bias is None for m in [project.basis, *project.slots]))
        x, rho = torch.randn(3, 4, 64), torch.tensor(.0175)
        z = project(x, rho)
        self.assertEqual(z.shape, (3, 4, 4096))
        raw = torch.stack([project.basis(slot(x[:, j])) for j, slot in enumerate(project.slots)], 1)
        torch.testing.assert_close(z, rho * raw / (raw.square().mean(-1, keepdim=True).sqrt() + 1e-6))
        torch.testing.assert_close(z.square().mean(-1).sqrt(), rho.expand(3, 4), atol=1e-7, rtol=1e-5)
        self.assertEqual(project(torch.zeros_like(x), rho).count_nonzero(), 0)

    def test_real_width_trainable_counts_and_paired_rng(self):
        # Only construct the trainable modules at production width.
        for dims, expected in (([5, 20], 3230452), ([33, 709], 3276340)):
            models, states = [], []
            for projector in ("independent", "shared_basis"):
                trainer.seed_all(1111)
                llm = TinyLLM()
                llm.config.hidden_size = 4096
                model = CoMoR(llm, Tokenizer(), dims, 1., "cn", arch="tier1_1",
                              projector=projector, diag_loss="hybrid")
                models.append(model)
                states.append(torch.get_rng_state())
            self.assertTrue(torch.equal(*states))
            self.assertEqual([sum(p.numel() for p in m.projectors.parameters()) for m in models],
                             [2097152, 557056])
            self.assertEqual([sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models],
                             [expected, expected - 1540096])
            for key, p in models[0].named_parameters():
                if p.requires_grad and not key.startswith("projectors."):
                    self.assertTrue(torch.equal(p, models[1].get_parameter(key)), key)

    def test_view_losses_and_defaults(self):
        fused, diag = torch.randn(4, 31), torch.randn(4, 3, 31)
        mask = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=torch.bool)
        anchors, labels = self.model.anchors, torch.tensor([-3., -.1, .5, 3.])
        args = fused, diag, labels, mask, anchors, 3.
        logits = torch.cat([fused[:, None], diag], dim=1)
        z = labels / 3
        ce = -.2 * (hl_gauss(z, anchors)[:, None] * logits.log_softmax(-1)).sum(-1)
        hybrid = ce + nn.functional.smooth_l1_loss(logits.softmax(-1) @ anchors,
                                                   z[:, None].expand_as(ce), beta=.1, reduction="none")
        for arch, option, use_ce in (("tier1", None, False), ("tier1_1", None, True),
                                     ("tier1_1", "hybrid", False), ("tier1_1", "ce_av", True)):
            expected = hybrid.clone()
            if use_ce:
                expected[:, 2:] = ce[:, 2:]
            main, aux = loss_terms(*args, arch=arch, diag_loss=option)
            torch.testing.assert_close(main, expected[:, 0])
            torch.testing.assert_close(aux, expected[:, 1:])
            torch.testing.assert_close(losses(*args, arch=arch, diag_loss=option),
                                       (main.mean(), aux[mask].mean()))
        with self.assertRaises(ValueError):
            loss_terms(*args, diag_loss="unknown")
        for kw in (dict(loss="bad"), dict(projector="bad"), dict(arch="tier1", loss="ce_av"),
                   dict(arch="tier1", projector="shared_basis")):
            with self.assertRaises(ValueError):
                self.build(**kw)

    def test_group_preflight_and_forward(self):
        for project in ("independent", "shared_basis"):
            model = self.build(projector=project)
            cfg = dict(self.config, arch="tier1_1", av_dropout=0., router_lr=.003)
            info = trainer.preflight(model, self.corpus, cfg)
            self.assertTrue(info["checkpoint_parity"])
            for i in range(2):
                prefix = f"projectors.{i}."
                for j in range(4):
                    self.assertGreater(info["gradient_norms"][prefix + f"slots.{j}"], 0)
                if project == "shared_basis":
                    self.assertGreater(info["gradient_norms"][prefix + "basis"], 0)
            out = model(self.batch)
            ref = losses(out["logits"], out["logits_diag"], self.batch["labels"],
                         out["presence"], model.anchors, model.scale, arch="tier1")
            torch.testing.assert_close(out["loss"], ref[0] + .3 * ref[1])

    def test_checkpoint_options(self):
        for arch, default in (("tier1", "hybrid"), ("tier1_1", "ce_av")):
            model = self.build(None, arch=arch)
            ck = trainer.checkpoint(model, {}, {}, 1, .4)
            self.assertEqual(ck["config"].pop("diag_loss"), default)
            self.assertEqual(ck["config"].pop("projector"), "independent")
            trainer.restore(self.build(None, arch=arch), ck)
        ck = trainer.checkpoint(self.build(), {}, {}, 1, .4)
        with self.assertRaisesRegex(ValueError, "diagnostic loss"):
            trainer.restore(self.build("ce_av"), ck)
        with self.assertRaisesRegex(ValueError, "projector"):
            trainer.restore(self.build(projector="shared_basis"), ck)

    def test_folder_cli_and_aggregate(self):
        from scripts import run
        combos = [("tier1", "hybrid", "independent", "full"),
                  ("tier1_1", "ce_av", "independent", "tier1_1_full"),
                  ("tier1_1", "hybrid", "independent", "hybrid_full"),
                  ("tier1_1", "hybrid", "shared_basis", "basis_full"),
                  ("tier1_1", "ce_av", "shared_basis", "ce_basis_full")]
        for arch, loss, project, folder in combos:
            self.assertEqual(trainer.variant_folder(arch, "full", loss, project), folder)
            for seed in (1111, 1113, 1115):
                path = self.folder / "sims" / folder / f"seed_{seed}" / "result.json"
                path.parent.mkdir(parents=True)
                cfg = dict(self.config, seed=seed, arch=arch, av_dropout=0.)
                if seed != 1111 or folder not in ("full", "tier1_1_full"):
                    cfg.update(diag_loss=loss, projector=project)
                if arch == "tier1" and seed == 1111:
                    del cfg["arch"]
                scores = {k + "_unrounded": .3 for k in ("MAE", "Acc2", "Corr", "F1")}
                audit.write_json(path, dict(status="complete", selection_split="valid", config=cfg, test=scores))
            argv = ["run.py", "train", "--dataset", "sims", "--arch", arch, "--av-dropout", "0"]
            if folder not in ("full", "tier1_1_full"):
                argv.extend(["--diag-loss", loss, "--projector", project])
            with patch.object(run, "OUTPUTS", self.folder), patch.object(sys, "argv", argv):
                args = run.arguments()
                self.assertEqual((args.diag_loss, args.projector), (loss, project))
                with self.assertRaisesRegex(FileExistsError, f"/{folder}/seed_1111"):
                    run.main()
        self.assertEqual(set(trainer.aggregate(self.folder)), {"sims/" + c[-1] for c in combos})
        original = json.loads(path.read_text())
        for mismatch in (dict(diag_loss="hybrid"), dict(projector="independent")):
            audit.write_json(path, dict(original, config=dict(original["config"], **mismatch)))
            with self.assertRaisesRegex(ValueError, "Mislabeled"):
                trainer.aggregate(self.folder)

    def test_basis_fit_metadata(self):
        model = self.build(projector="shared_basis")
        cfg = dict(self.config, epochs=1, av_dropout=0.)
        with patch("builtins.print"):
            trainer.fit(model, self.corpus, cfg, self.folder)
        saved = torch.load(self.folder / "best_valid_mae.pt", map_location="cpu")
        result = json.loads((self.folder / "result.json").read_text())
        self.assertEqual(saved["config"], result["config"])
        self.assertEqual(result["config"]["diag_loss"], "hybrid")
        self.assertEqual(result["config"]["projector"], "shared_basis")
        self.assertEqual(result["config"]["av_dropout"], 0.)


class V2Test(Fixture):
    def build(self, variant="full", dims=(3, 5), width=None):
        # Exercise the local GLM's actual RoPE, grouped KV expansion, and SDPA.
        Config, Model, NativeTokenizer = native_classes(BACKBONE)
        tok = NativeTokenizer(vocab_file=str(BACKBONE / "tokenizer.model"))
        cfg = Config(num_layers=28, hidden_size=32, num_attention_heads=4, kv_channels=8,
                     ffn_hidden_size=64, padded_vocab_size=65024, seq_length=256,
                     multi_query_attention=True, multi_query_group_num=2,
                     original_rope=True, torch_dtype=torch.float32)
        llm = Model(cfg, empty_init=False)
        for name, p in llm.named_parameters():
            if "layernorm" in name:
                nn.init.ones_(p)
        if width:
            # Only count trainable modules at production width, never load 6B.
            llm.config.hidden_size = width
        return CoMoR(llm.bfloat16(), tok, dims, 1., "cn", arch="v2", variant=variant)

    def test_native_attention_and_mask_only_checkpoint(self):
        from comor_tier1.backbone import CheckpointBlock, RoutedCoreAttention
        model = self.build()
        layers = model.llm.transformer.encoder.layers
        for layer in layers:
            core = layer.block.self_attention.core_attention
            self.assertIsInstance(core, RoutedCoreAttention)
            self.assertFalse(core.inner.training)
            self.assertEqual(list(core.parameters()), [])
        q, k, v = torch.randn(3, 7, 2, 4, 8).bfloat16()
        blocked = torch.ones(2, 1, 7, 7, dtype=torch.bool).triu(1)
        for mask in (blocked, None):
            self.assertTrue(torch.equal(core(q, k, v, mask), core.inner(q, k, v, mask)))
        bias = torch.zeros_like(blocked, dtype=torch.float32).masked_fill(blocked, -torch.inf)
        self.assertTrue(torch.equal(core(q, k, v, bias), core.inner(q, k, v, blocked)))
        bias.requires_grad_()
        block = CheckpointBlock(core)
        block.enabled = True
        from comor_tier1 import backbone
        with patch.object(backbone, "checkpoint", wraps=backbone.checkpoint) as cp:
            block(q, k, v, bias).float().square().sum().backward()
            cp.assert_called_once()
        self.assertTrue(bias.grad.isfinite().all())
        self.assertGreater(bias.grad.norm(), 0)

    def test_mask_edges_and_gradient(self):
        from comor_tier1.model import routed_mask
        valid = torch.arange(15)[None, :] >= torch.tensor([[2], [0]])
        log_g = torch.tensor([[-.4, -.9], [-1., -2.]], requires_grad=True)
        active = torch.tensor([[True, False], [True, True]])
        mask = routed_mask(valid, 2, log_g, active)
        self.assertEqual(mask.shape, (2, 1, 15, 15))
        self.assertEqual(mask.dtype, torch.float32)
        self.assertTrue((mask == 0).any(-1).all())
        for b in range(2):
            for i in range(15):
                for j in range(15):
                    allowed = j <= i and valid[b, j] if valid[b, i] else i == j
                    if 9 <= i < 13 and 5 <= j < 9:
                        allowed = False
                    bias = 0.
                    if i >= 13 and 5 <= j < 13:
                        m = (j - 5) // 4
                        allowed = active[b, m]
                        bias = log_g[b, m].item()
                    self.assertEqual(mask[b, 0, i, j].item(), bias if allowed else -torch.inf)
        mask[mask.isfinite()].sum().backward()
        torch.testing.assert_close(log_g.grad, torch.tensor([[8., 0.], [8., 8.]]))

    def test_comparative_features_and_ablations(self):
        from comor_tier1.model import ComparativeRouter
        p = torch.randn(4, 3, 31).softmax(-1)
        c = torch.rand(4, 3, requires_grad=True)
        u = torch.rand(4, 3, requires_grad=True)
        present = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 0, 1], [0, 1, 1]]).bool()
        args = p, c, u, present, self.model.anchors
        for variant in VARIANTS:
            router = ComparativeRouter(variant)
            phi, valid = router.features(*args)
            self.assertFalse(phi.requires_grad)
            for m in range(2):
                du = u[:, 0] - u[:, m+1]
                torch.testing.assert_close(phi[:, m], torch.stack(
                    (c[:, m], c[:, 2], du, c[:, m] * du), -1))
            self.assertFalse(valid[2, :, 1].any())
            self.assertTrue(valid[3, :, 1].all())
            self.assertFalse(valid[3, :, (0, 2, 3)].any())
            w, g, r, log_g, stats = router(*args)
            torch.testing.assert_close(g, present[:, 1:].float() / 3)
            torch.testing.assert_close(log_g, r.sigmoid().log())
            self.assertEqual(w[~present].count_nonzero(), 0)
            router.update_stats(*stats)
            self.assertTrue(router.ema_init.all())
            x = router.standardize(phi, valid)
            self.assertEqual(x[~valid].count_nonzero(), 0)
            if variant in router.DISABLED:
                self.assertEqual(x[..., router.DISABLED[variant]].count_nonzero(), 0)
            override = present[:, 1:].float() * .8
            _, gates, _, logs, _ = router(*args, gates_override=override)
            self.assertTrue(torch.equal(override, gates))
            self.assertTrue(logs.isfinite().all())
            with self.assertRaises(ValueError):
                router(*args, gates_override=torch.ones_like(g))

    def test_preflight_and_zero_boundary(self):
        model = self.build()
        checks = trainer.preflight(model, self.corpus, self.config)
        for key in ("anchor_max_diff", "text_max_diff", "audio_to_vision_max_diff",
                    "vision_to_audio_max_diff"):
            self.assertEqual(checks[key], 0.)
        self.assertGreater(checks["gate_response"], .001)
        self.assertTrue(checks["checkpoint_parity"])
        self.assertTrue(model.router.ema_init.all())
        for key in ("router.b", "router.theta.A", "router.theta.V"):
            self.assertGreater(checks["gradient_norms"][key], 0.)
        self.assertTrue(all(p.grad is None for p in model.llm.parameters()))
        self.assertFalse(hasattr(model, "null_dirs"))
        with torch.no_grad():
            gates = torch.tensor([[0., .7], [0., 0.], [.5, 0.], [0., 0.]])
            reference = model(self.batch, gates_override=gates)
            altered = dict(self.batch)
            for i, key in enumerate(("audio", "vision")):
                altered[key] = self.batch[key].clone()
                altered[key][gates[:, i] == 0] *= -1
            other = model(altered, gates_override=gates)
            self.assertTrue(torch.equal(reference["logits"], other["logits"]))
            self.assertTrue(torch.equal(other["logits"][1::2], other["logits_diag"][1::2, 0]))

    def test_layout_and_clean_routing(self):
        from comor_tier1.model import range_query
        model = self.build().train()
        tok = native_classes(BACKBONE)[2](vocab_file=str(BACKBONE / "tokenizer.model"))
        self.assertEqual(model.diag_prompt.tolist(), tok.encode(
            "\n请预测情感强度，范围为-1（非常消极）到+1（非常积极），0表示中性。\n情感分数：",
            add_special_tokens=False))
        self.assertEqual(range_query("en", 3.),
                         "\nPredict the sentiment intensity from -3 (very negative) to +3 "
                         "(very positive), with 0 meaning neutral.\nSentiment score:")
        with self.assertRaises(ValueError):
            range_query("en", 1.)
        model.encoders.eval()  # Hold sensor representations fixed to isolate readout dropout.
        calls = []
        transformer = model.llm.transformer
        with torch.no_grad(), patch.object(transformer, "forward", wraps=transformer.forward) as spy:
            model.router.theta.fill_(.5)
            first = model(self.batch)
            calls = [call.kwargs for call in spy.call_args_list]
        self.assertEqual(len(calls), 3)
        t, av, f = calls
        self.assertNotIn("full_attention_mask", t)
        self.assertNotIn("full_attention_mask", av)
        q = len(model.diag_prompt)
        self.assertEqual(av["input_ids"].shape, (8, 6 + q))
        self.assertTrue(torch.equal(t["position_ids"][:, :-q], f["position_ids"][:, :-q-8]))
        self.assertTrue(torch.equal(t["position_ids"][:, -q:], f["position_ids"][:, -q:]))
        self.assertTrue(torch.equal(f["position_ids"][:, -q], self.batch["text_mask"].sum(1) + 10))
        self.assertTrue(torch.equal(f["inputs_embeds"][-q-8:-q].transpose(0, 1),
                                    first["tokens"].flatten(1, 2).bfloat16()))
        with torch.no_grad():
            second = model(self.batch)
            reference = model.eval()(self.batch)
        self.assertFalse(torch.equal(first["logits_diag"], second["logits_diag"]))
        for key in ("p", "conflicts", "entropy", "gates"):
            self.assertTrue(torch.equal(first[key], second[key]), key)
            self.assertTrue(torch.equal(first[key], reference[key]), key)

    def test_paired_init_production_counts_and_lr(self):
        for dims, count in (((5, 20), 2702060), ((33, 709), 2747948)):
            trainer.seed_all(1111)
            full = self.build(width=4096, dims=dims)
            rng = torch.get_rng_state()
            trainer.seed_all(1111)
            global_model = self.build("global", dims=dims, width=4096)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            paired = global_model.state_dict()
            for key, value in full.state_dict().items():
                self.assertTrue(torch.equal(value, paired[key]), key)
            for model, size in ((full, count), (global_model, count - 8)):
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), size)
                self.assertEqual(sum(p.numel() for p in model.readout.head.parameters()), 528415)
                opt = trainer.optimizer_for(model)
                params = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
                norms = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertNotIn(id(p), params)
                        continue
                    lr = 1.5e-4 if name.startswith(("encoders.", "projectors.")) else 3e-4
                    if name == "readout.beta" or name.startswith("router."):
                        lr = 1e-3
                    exempt = id(p) in norms or name.endswith(".bias") or name in ("readout.beta", "router.b")
                    self.assertEqual(params[id(p)], (lr, 0. if exempt else .01), name)

    def test_v2_cli_and_restore(self):
        from scripts import run
        for action in ("train", "preflight"):
            argv = ["run.py", action, "--dataset", "mosi", "--arch", "v2"]
            with patch.object(sys, "argv", argv):
                args = run.arguments()
            self.assertEqual((args.diag_loss, args.projector, args.router_lr, args.av_dropout),
                             ("hybrid", "independent", .001, 0.))
        self.assertEqual(trainer.variant_folder("v2", "global"), "v2_global")
        self.assertEqual(trainer.variant_folder("v2", "full", projector="shared_basis"), "v2_basis_full")
        with self.assertRaises(ValueError):
            trainer.variant_folder("v2", "full", "ce_av")
        model = self.build()
        ck = trainer.checkpoint(model, {}, self.config, 1, .3)
        for bad in (dict(variant="global"), dict(arch="tier1_1"), dict(av_dropout=.2),
                    dict(diag_loss="ce_av"), dict(projector="shared_basis")):
            with self.assertRaises(ValueError):
                trainer.restore(model, dict(ck, config=dict(ck["config"], **bad)))
        self.assertEqual(ck["config"]["arch"], "v2")
        self.assertTrue(all(not k.startswith("llm.") for k in ck["model"]))
        trainer.restore(self.build(), ck)

    def test_v2_effective_batch_moments_and_missing_sensors(self):
        model = self.build()
        optimizer = trainer.optimizer_for(model)
        with self.assertRaises(ValueError):
            trainer.update(model, optimizer, self.corpus.train, range(4), 2, av_dropout=.2)
        with patch.object(model.router, "update_stats", wraps=model.router.update_stats) as commit:
            trainer.update(model, optimizer, self.corpus.train, range(5), 2)
            commit.assert_called_once()
            total, squared, count = commit.call_args.args
            self.assertTrue((count == 5).all())
            torch.testing.assert_close(model.router.ema_mean, total / 5)
            torch.testing.assert_close(model.router.ema_sq, squared / 5)
        with torch.no_grad():
            before = model.router.ema_mean.clone()
            present = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]).bool()
            out = model.eval()(self.batch, presence=present)
            self.assertTrue(torch.equal(before, model.router.ema_mean))
            self.assertEqual(out["gates"][~present[:, 1:]].count_nonzero(), 0)
            self.assertTrue(torch.equal(out["logits"][0], out["logits_diag"][0, 0]))
            self.assertTrue(out["loss"].isfinite())
            altered = dict(self.batch)
            for m, key in enumerate(("audio", "vision")):
                altered[key] = self.batch[key].clone()
                altered[key][~present[:, m+1]] *= -1
            other = model(altered, presence=present)
            for key in ("p", "gates", "logits"):
                self.assertTrue(torch.equal(out[key], other[key]))

    def test_fit_paired_order_audits_and_aggregate(self):
        orders = []
        orig = trainer.update
        def record(model, optimizer, data, indices, *args, **kwargs):
            orders[-1].extend(indices)
            return orig(model, optimizer, data, indices, *args, **kwargs)

        for variant in ("full", "global"):
            trainer.seed_all(1111)
            model = self.build(variant)
            cfg = dict(self.config, variant=variant, epochs=1)
            root = self.folder / "sims" / ("v2_" + variant)
            run = root / "seed_1111"
            orders.append([])
            with patch.object(trainer, "update", side_effect=record), patch("builtins.print"), \
                    patch.object(self.corpus, "split", wraps=self.corpus.split) as split:
                result = trainer.fit(model, self.corpus, cfg, run)
            self.assertEqual([c.args[0] for c in split.call_args_list], ["valid", "valid", "test"])
            self.assertEqual(result["selection_split"], "valid")
            self.assertEqual(result["config"]["av_dropout"], 0.)
            self.assertEqual(result["config"]["router_lr"], .001)
            self.assertEqual(result["best_valid_mae"], result["valid"]["MAE_unrounded"])
            history = json.loads((run / "history.json").read_text())
            self.assertIn("router", history[0]["train_probe"])
            self.assertIn("g_A,g_V,r_A,r_V", (run / "predictions.csv").read_text().splitlines()[0])
            reports = json.loads((run / "audit.json").read_text())
            for name in ("valid", "test"):
                report = reports[name]
                self.assertEqual(len(report["router"]["theta"][0]), 4)
                self.assertIn("R", report["log_odds"])
                self.assertEqual(len(report["shuffled"]["mae"]), 10)
                self.assertEqual(set(report["swaps"]), {"A", "V", "AV"})
                if variant == "global":
                    self.assertIsNone(report["log_odds"]["R"])
                    self.assertAlmostEqual(report["shuffled"]["shuffle_delta_mae"], 0.)
                    self.assertEqual(report["mean_gate"]["delta_mae"], 0.)
            for seed in (1113, 1115):
                folder = root / f"seed_{seed}"
                folder.mkdir()
                audit.write_json(folder / "result.json", dict(result, config=dict(result["config"], seed=seed)))
        self.assertEqual(orders[0], orders[1])
        expected = torch.randperm(9, generator=torch.Generator().manual_seed(1111 + 200003))
        self.assertEqual(orders[0], expected.tolist())
        self.assertEqual(set(trainer.aggregate(self.folder)), {"sims/v2_full", "sims/v2_global"})


class V21Test(Fixture):
    def build(self, dropout=None, dims=(3, 5), width=None, variant="full"):
        Config, Model, NativeTokenizer = native_classes(BACKBONE)
        tok = NativeTokenizer(vocab_file=str(BACKBONE / "tokenizer.model"))
        cfg = Config(num_layers=28, hidden_size=32, num_attention_heads=4, kv_channels=8,
                     ffn_hidden_size=64, padded_vocab_size=65024, seq_length=256,
                     multi_query_attention=True, multi_query_group_num=2,
                     original_rope=True, torch_dtype=torch.float32)
        llm = Model(cfg, empty_init=False)
        for name, p in llm.named_parameters():
            if "layernorm" in name:
                nn.init.ones_(p)
        if width:
            llm.config.hidden_size = width  # Count trainable parameters only.
        return CoMoR(llm.bfloat16(), tok, dims, 1., "cn", arch="v2_1", variant=variant,
                     sensor_dropout=dropout)

    def test_prefix_mask_every_edge_and_gradient(self):
        from comor_tier1.model import routed_prefix_mask
        padding = [3, 0, 2, 5]
        valid = torch.arange(18)[None] >= torch.tensor(padding)[:, None]
        active = torch.tensor([[1, 1], [0, 1], [1, 0], [0, 0]]).bool()
        logs = torch.tensor([[-.4, -.9]] * 4, requires_grad=True)
        mask = routed_prefix_mask(valid, logs, active)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask.shape, (4, 1, 18, 18))
        self.assertTrue((mask == 0).any(-1).all())
        for b, pad in enumerate(padding):
            # Independent reference over physical query/key indices.
            for i in range(18):
                for j in range(18):
                    allowed = (i == j) if i < pad else (pad <= j <= i)
                    if pad + 6 <= i < pad + 10 and pad + 2 <= j < pad + 6:
                        allowed = False
                    expected = 0.
                    if i >= pad + 10 and pad + 2 <= j < pad + 10:
                        m = int(j >= pad + 6)
                        expected = logs[b, m].item()
                        allowed = active[b, m]
                    self.assertEqual(mask[b, 0, i, j].item(), expected if allowed else -torch.inf)
        mask[mask.isfinite()].sum().backward()
        torch.testing.assert_close(logs.grad, 4. * (valid.sum(1) - 10)[:, None] * active)

    def test_native_positions_and_shared_banks(self):
        from comor_tier1.backbone import RoutedCoreAttention
        model = self.build().train()
        glm = model.llm.transformer
        for layer in glm.encoder.layers:
            self.assertIsInstance(layer.block.self_attention.core_attention, RoutedCoreAttention)
        with torch.no_grad(), patch.object(glm, "forward", wraps=glm.forward) as spy:
            out = model(self.batch)
        t, av, fused = [c.kwargs for c in spy.call_args_list]
        q = len(model.diag_prompt)
        lengths = self.batch["text_mask"].sum(1).tolist()
        self.assertEqual(len(set(lengths)), 4)
        self.assertEqual(tuple(av["position_ids"].shape), (8, q + 6))
        self.assertTrue(torch.equal(av["position_ids"], torch.arange(q + 6).expand(8, -1)))
        self.assertNotIn("full_attention_mask", t)
        self.assertNotIn("full_attention_mask", av)
        self.assertEqual(fused["full_attention_mask"].shape[-1], max(lengths) + 10 + q)
        for b, length in enumerate(lengths):
            pad = max(lengths) - length
            native = [0] * pad + list(range(2 + length + q))
            positions = [0] * pad + [0, 1] + [2, 3, 4, 5] * 2 + list(range(2, 2 + length + q))
            self.assertEqual(t["position_ids"][b].tolist(), native)
            self.assertEqual(fused["position_ids"][b].tolist(), positions)
            x = fused["inputs_embeds"][:, b]
            self.assertTrue(torch.equal(x[:pad+2], t["inputs_embeds"][:pad+2, b]))
            self.assertTrue(torch.equal(x[pad+10:], t["inputs_embeds"][pad+2:, b]))
            for m in range(2):
                start = pad + 2 + 4*m
                bank = x[start:start+4]
                self.assertTrue(torch.equal(bank, av["inputs_embeds"][2:6, 2*b+m]))
                self.assertTrue(torch.equal(bank, out["tokens"][b, m].bfloat16()))

    def test_preflight_and_muted_streams(self):
        model = self.build()
        checks = trainer.preflight(model, self.corpus, self.config)
        for name in ("audio_to_vision_max_diff", "vision_to_audio_max_diff", "anchor_max_diff",
                     "anchor_score_max_diff", "zero_gate_invariance_max_diff",
                     "audio_zero_invariance_max_diff"):
            self.assertEqual(checks[name], 0., name)
        self.assertGreater(checks["text_conditioned_change"], .001)
        self.assertGreater(checks["gate_response"], .001)
        self.assertTrue(checks["checkpoint_parity"])
        self.assertTrue(model.router.ema_init.all())
        for key in ("router.b", "router.theta.A", "router.theta.V"):
            grad = checks["gradient_norms"][key]
            self.assertTrue(np.isfinite(grad) and grad > 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.llm.parameters()))
        with torch.no_grad():
            gates = torch.tensor([[0., .5], [.5, 0.], [0., 0.], [.7, 0.]])
            ref = model(self.batch, gates_override=gates)
            other = dict(self.batch)
            for m, name in enumerate(("audio", "vision")):
                other[name] = other[name].clone()
                other[name][gates[:, m] == 0] *= -1
            changed = model(other, gates_override=gates)
            self.assertTrue(torch.equal(ref["logits"], changed["logits"]))
            self.assertTrue(torch.equal(ref["logits"][2], ref["logits_diag"][2, 0]))

    def test_post_pool_dropout_and_depths(self):
        states = tuple(torch.full((2, 3, 32), float(i)) for i in range(29))
        output = SimpleNamespace(hidden_states=states, last_hidden_state=states[28] + 100)
        self.assertEqual([x[0, 0] for x in self.model._last(output)], [14., 21., 128.])
        for rate in (.2, 0.):
            model = self.build(rate)
            self.assertEqual([x[0, 0] for x in model._last(output)], [19., 26., 128.])
            presence = torch.ones(4, 3, dtype=torch.bool)
            for train in (True, False):
                model.train(train)
                model.encoders.eval()  # Hold frame dropout fixed.
                before, after = [], []
                def capture_encoder(module, inputs, value):
                    before.append(value)
                def capture_projector(module, inputs):
                    after.append(inputs[0])
                handles = [m.register_forward_hook(capture_encoder) for m in model.encoders]
                handles += [m.register_forward_pre_hook(capture_projector) for m in model.projectors]
                try:
                    with torch.no_grad():
                        model.diagnose(self.batch, presence)
                        model.diagnose(self.batch, presence)
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(len(after), 4)
                for raw, dropped in zip(before, after):
                    if train and rate:
                        zeros = dropped == 0
                        self.assertTrue(zeros.any())
                        self.assertTrue(torch.equal(zeros.any(1), zeros.all(1)))
                        torch.testing.assert_close(dropped, raw.masked_fill(zeros, 0.) / (1 - rate))
                    else:
                        self.assertTrue(torch.equal(raw, dropped))
                self.assertEqual(torch.equal(after[0], after[2]), not (train and rate))

    def test_v21_counts_and_optimizer(self):
        for dims, expected in (((5, 20), 2702060), ((33, 709), 2747948)):
            for rate in (0., .2):
                model = self.build(rate, dims, width=4096)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), expected)
                self.assertEqual(sum(p.numel() for p in model.router.parameters()), 10)
                opt = trainer.optimizer_for(model)
                groups = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
                norms = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertNotIn(id(p), groups)
                        continue
                    rate_lr = .00015 if name.startswith(("encoders.", "projectors.")) else .0003
                    if name == "readout.beta" or name.startswith("router."):
                        rate_lr = .001
                    exempt = id(p) in norms or name.endswith(".bias") or name in ("readout.beta", "router.b")
                    self.assertEqual(groups[id(p)], (rate_lr, 0. if exempt else .01), name)

    def test_v21_cli_folders_and_validation(self):
        from scripts import run
        for action in ("train", "preflight"):
            argv = ["run.py", action, "--dataset", "mosi", "--arch", "v2_1"]
            for value, expected, folder in ((None, .2, "v21_full"), (0., 0., "v21_d0_full"),
                                            (.35, .35, "v21_d35_full")):
                args = argv + ([] if value is None else ["--sensor-dropout", str(value)])
                with patch.object(sys, "argv", args):
                    parsed = run.arguments()
                self.assertEqual((parsed.diag_loss, parsed.projector, parsed.router_lr,
                                  parsed.av_dropout, parsed.sensor_dropout),
                                 ("hybrid", "independent", .001, 0., expected))
                self.assertEqual(trainer.variant_folder("v2_1", "full", sensor_dropout=value), folder)
        self.assertEqual(trainer.variant_folder("v2_1", "global"), "v21_global")
        for rate in (-.01, 1., float("nan")):
            with self.assertRaises(ValueError):
                trainer.variant_folder("v2_1", "full", sensor_dropout=rate)
        for kwargs in (dict(projector="shared_basis"), dict(diag_loss="ce_av")):
            with self.assertRaises(ValueError):
                trainer.variant_folder("v2_1", "full", **kwargs)
        for arch in ("tier1", "tier1_1", "v2"):
            with self.assertRaises(ValueError):
                trainer.variant_folder(arch, "full", sensor_dropout=.2)
            with patch.object(sys, "argv", ["run.py", "train", "--dataset", "sims", "--arch", arch]):
                self.assertEqual(run.arguments().sensor_dropout, 0.)

    def test_v21_checkpoint_compatibility(self):
        model = self.build()
        self.assertEqual(model.sensor_dropout, .2)
        state = trainer.checkpoint(model, {}, self.config, 2, .5)
        self.assertEqual(state["config"]["sensor_dropout"], .2)
        clone = self.build()
        # Production restores always load the same external backbone. Our tiny
        # backbones start randomly and are deliberately absent from checkpoints.
        self.assertFalse(any(k.startswith("llm.") for k in state["model"]))
        clone.llm.load_state_dict(model.llm.state_dict())
        trainer.restore(clone, state)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.eval()(self.batch)["logits"], clone(self.batch)["logits"]))
        with self.assertRaisesRegex(ValueError, "sensor_dropout"):
            trainer.restore(self.build(0.), state)
        for bad in (dict(sensor_dropout=.1), dict(av_dropout=.2), dict(arch="v2")):
            with self.assertRaises(ValueError):
                trainer.checkpoint(model, {}, dict(self.config, **bad), 1, .5)
            with self.assertRaises(ValueError):
                trainer.restore(clone, dict(state, config=dict(state["config"], **bad)))
        with self.assertRaises(ValueError):
            trainer.update(model, trainer.optimizer_for(model), self.corpus.train, range(4), 2,
                           generator=trainer.presence_rng(1111), av_dropout=.2)
        legacy = V2Test.build(self)
        legacy_ck = trainer.checkpoint(legacy, {}, self.config, 2, .5)
        self.assertNotIn("sensor_dropout", legacy_ck["config"])
        trainer.restore(legacy, legacy_ck)
        with self.assertRaisesRegex(ValueError, "architecture"):
            trainer.restore(model, legacy_ck)

    def test_v21_paired_fit_audit_and_aggregate(self):
        orders = []
        orig = trainer.update
        def record(model, optimizer, data, indices, *args, **kwargs):
            orders[-1].extend(indices)
            return orig(model, optimizer, data, indices, *args, **kwargs)

        for rate, folder in ((.2, "v21_full"), (0., "v21_d0_full")):
            trainer.seed_all(1111)
            model = self.build(rate)
            cfg = dict(self.config, epochs=1, microbatch=6)
            root = self.folder / "sims" / folder
            run = root / "seed_1111"
            orders.append([])
            with patch.object(trainer, "update", side_effect=record), patch("builtins.print"), \
                    patch.object(self.corpus, "split", wraps=self.corpus.split) as split:
                result = trainer.fit(model, self.corpus, cfg, run)
            self.assertEqual([c.args[0] for c in split.call_args_list], ["valid", "valid", "test"])
            self.assertEqual(result["selection_split"], "valid")
            self.assertEqual(result["best_valid_mae"], result["valid"]["MAE_unrounded"])
            self.assertEqual(result["config"]["arch"], "v2_1")
            self.assertEqual(result["config"]["sensor_dropout"], rate)
            self.assertEqual(result["config"]["av_dropout"], 0.)
            saved = torch.load(run / "best_valid_mae.pt", map_location="cpu")
            self.assertEqual(saved["config"], result["config"])
            self.assertTrue(saved["model"]["router.ema_init"].all())
            history = json.loads((run / "history.json").read_text())
            self.assertEqual(history[0]["train_probe"]["training_sensor_dropout"], rate)
            reports = json.loads((run / "audit.json").read_text())
            for name in ("valid", "test"):
                report = reports[name]
                self.assertEqual(report["training_sensor_dropout"], rate)
                self.assertEqual(len(report["router"]["theta"][0]), 4)
                self.assertIn("R", report["log_odds"])
                self.assertIn("mean_gate", report)
                self.assertEqual(len(report["shuffled"]["mae"]), 10)
                self.assertEqual(set(report["swaps"]), {"A", "V", "AV"})
            self.assertIn("g_A,g_V,r_A,r_V", (run / "predictions.csv").read_text().splitlines()[0])
            for seed in (1113, 1115):
                path = root / f"seed_{seed}"
                path.mkdir()
                audit.write_json(path / "result.json", dict(result, config=dict(result["config"], seed=seed)))
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(set(trainer.aggregate(self.folder)), {"sims/v21_full", "sims/v21_d0_full"})
        result["config"]["sensor_dropout"] = .2
        audit.write_json(run / "result.json", result)
        with self.assertRaisesRegex(ValueError, "Mislabeled"):
            trainer.aggregate(self.folder)


class V22Test(Fixture):
    def build(self, mode="log", dims=(3, 5), width=None, lang="cn", **options):
        Config, Model, NativeTokenizer = native_classes(BACKBONE)
        tok = NativeTokenizer(vocab_file=str(BACKBONE / "tokenizer.model"))
        cfg = Config(num_layers=28, hidden_size=32, num_attention_heads=4, kv_channels=8,
                     ffn_hidden_size=64, padded_vocab_size=65024, seq_length=256,
                     multi_query_attention=True, multi_query_group_num=2,
                     original_rope=True, torch_dtype=torch.float32)
        llm = Model(cfg, empty_init=False)
        for name, p in llm.named_parameters():
            if "layernorm" in name:
                nn.init.ones_(p)
        if width:  # Count production-width adapters without allocating the 6B model.
            llm.config.hidden_size = width
        return CoMoR(llm.bfloat16(), tok, dims, 3. if lang == "en" else 1., lang,
                     arch="v2_2", gate_mode=mode, **options)

    def test_v22_counts_rng_and_optimizer(self):
        for dims, count in (((5, 20), 3230452), ((33, 709), 3276340)):
            trainer.seed_all(1111)
            log = self.build(dims=dims, width=4096)
            rng = torch.get_rng_state()
            trainer.seed_all(1111)
            qr = self.build("qr", dims=dims, width=4096)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(hasattr(log, "null_dirs"))
            self.assertTrue(torch.equal(qr.null_dirs, null_directions(4096)))
            params = dict(log.named_parameters())
            self.assertEqual(set(params), set(dict(qr.named_parameters())))
            for model in (log, qr):
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
                opt = trainer.optimizer_for(model)
                groups = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups
                          for p in g["params"]}
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertNotIn(id(p), groups)
                        continue
                    self.assertTrue(torch.equal(p, params[name]), name)
                    lr = .00015 if name.startswith(("encoders.", "projectors.")) else .0003
                    if name.startswith("router.") or name == "readout.beta":
                        lr = .001
                    wd = 0. if p.ndim == 1 else .01
                    self.assertEqual(groups[id(p)], (lr, wd), name)

    def test_v22_shared_head_prompt_layers_and_stable_diagnostics(self):
        from comor_tier1.backbone import RoutedCoreAttention
        tok = native_classes(BACKBONE)[2](vocab_file=str(BACKBONE / "tokenizer.model"))
        for mode, lang, prompt in (("log", "en", "\nPredict the sentiment intensity:"),
                                   ("qr", "cn", "\n请预测情感强度：")):
            model = self.build(mode, lang=lang)
            self.assertEqual(model.diag_prompt.tolist(), tok.encode(prompt, add_special_tokens=False))
            self.assertFalse(hasattr(model, "start"))
            self.assertEqual((model.sensor_dropout, model.diag_loss, model.projector_type),
                             (.2, "hybrid", "independent"))
            self.assertIs(type(model.router), PairwiseRouter)
            self.assertEqual(sum(p.numel() for p in model.router.parameters()), 18)
            self.assertEqual(model.readout.input_dropout, 0.)
            self.assertEqual(model.readout.head[0].out_features, 256)
            self.assertEqual(model.readout.head[2].p, .1)
            for layer in model.llm.transformer.encoder.layers:
                self.assertIsInstance(layer.block.self_attention.core_attention, RoutedCoreAttention)
            states = [torch.full((2, 1, 1), i) for i in range(29)]
            out = SimpleNamespace(hidden_states=states, last_hidden_state=states[-1] + 100)
            self.assertEqual([t.item() for t in model._last(out)], [19, 26, 128])
            model.train()
            model.encoders.eval()
            model.sensor_dropout = 0.
            with torch.no_grad():
                model.router.theta.fill_(.1)
                a, b = model(self.batch), model(self.batch)
            self.assertFalse(torch.equal(a["logits_diag"], b["logits_diag"]))
            for key in ("p", "conflicts", "entropy", "gates"):
                self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_v22_padded_layout_and_only_one_gate_application(self):
        lengths = self.batch["text_mask"].sum(1).tolist()
        self.assertEqual(len(set(lengths)), 4)
        gates = torch.tensor([[0., .5], [.2, 0.], [.8, 1.], [.5, .3]])
        presence = torch.ones(4, 3, dtype=torch.bool)
        presence[1, 2] = False
        for mode in ("log", "qr"):
            trainer.seed_all(1111)
            model = self.build(mode).train()
            glm = model.llm.transformer
            with torch.no_grad(), patch.object(glm, "forward", wraps=glm.forward) as spy:
                out = model(self.batch, presence=presence, gates_override=gates)
            t, av, fused = [c.kwargs for c in spy.call_args_list]
            z = out["tokens"]
            if mode == "log":
                original = z
            else:
                self.assertTrue(torch.equal(z, original))
                z = rotate(z, gates, model.null_dirs, model.rho)
            mask = fused["full_attention_mask"]
            self.assertEqual(mask.dtype, torch.float32)
            self.assertTrue((mask == 0).any(-1).all())
            for b, length in enumerate(lengths):
                pad = max(lengths) - length
                tail = list(range(2, 2 + length + len(model.diag_prompt)))
                native = [0] * pad + [0, 1]
                self.assertEqual(t["position_ids"][b].tolist(), native + tail)
                self.assertEqual(fused["position_ids"][b].tolist(), native + [2, 3, 4, 5]*2 + tail)
                self.assertTrue(torch.equal(t["inputs_embeds"][pad+2:, b],
                                            fused["inputs_embeds"][pad+10:, b]))
                for m in range(2):
                    start = pad + 2 + 4*m
                    self.assertTrue(torch.equal(fused["inputs_embeds"][start:start+4, b],
                                                z[b, m].bfloat16()))
                    if presence[b, m+1]:
                        self.assertTrue(torch.equal(av["inputs_embeds"][2:6, 2*b+m],
                                                    out["tokens"][b, m].bfloat16()))
                    expected = gates[b, m].log().item() if mode == "log" else 0.
                    if not presence[b, m+1]:
                        expected = -torch.inf
                    self.assertTrue((mask[b, 0, pad+10:, start:start+4] == expected).all())
                self.assertTrue(mask[b, 0, pad+6:pad+10, pad+2:pad+6].isneginf().all())

    def test_v22_preflight_both_modes(self):
        for mode in ("log", "qr"):
            with self.subTest(mode=mode):
                trainer.seed_all(1111)
                model = self.build(mode)
                checks = trainer.preflight(model, self.corpus, self.config)
                for key in ("audio_to_vision_max_diff", "vision_to_audio_max_diff",
                            "zero_gate_invariance_max_diff", "audio_zero_invariance_max_diff"):
                    self.assertEqual(checks[key], 0., key)
                if mode == "log":
                    self.assertEqual(checks["anchor_max_diff"], 0.)
                    self.assertEqual(checks["anchor_score_max_diff"], 0.)
                else:
                    self.assertNotIn("anchor_max_diff", checks)
                    self.assertGreater(checks["minimum_direction_distance"], .05)
                self.assertGreater(checks["text_conditioned_change"], .001)
                self.assertGreater(checks["gate_response"], .001)
                self.assertTrue(checks["checkpoint_parity"])
                self.assertTrue(model.router.ema_init.all())
                for key in ("router.b", "router.theta.A", "router.theta.V"):
                    grad = checks["gradient_norms"][key]
                    self.assertTrue(np.isfinite(grad) and grad > 0)
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.llm.parameters()))

    def test_v22_log_bias_and_active_no_cu_features(self):
        model = self.build(variant="no_cu").eval()
        glm = model.llm.transformer
        with torch.no_grad(), patch.object(glm, "forward", wraps=glm.forward) as spy:
            model.router.b.fill_(-50.)
            model(self.batch)
            bias = spy.call_args.kwargs["full_attention_mask"]
            # Stable learned log gates must not be clipped at the override floor.
            self.assertEqual(bias[0, 0, -1].eq(-50.).sum().item(), 8)
            model.router.b.fill_(-np.log(2.))
        model.train()
        model(self.batch)["loss"].backward()
        norms = trainer.check_gradients(model)
        self.assertTrue(all(norms["router.theta." + m] > 0 for m in "AV"))
        self.assertEqual(model.router.theta.grad[:, 3:].count_nonzero(), 0)

    def test_v22_cli_and_folder_validation(self):
        from scripts import run
        for command in ("train", "preflight"):
            argv = ["run.py", command, "--dataset", "mosi", "--arch", "v2_2"]
            for flags, mode in (([], "log"), (["--gate-mode", "qr"], "qr")):
                with patch.object(sys, "argv", argv + flags):
                    parsed = run.arguments()
                self.assertEqual((parsed.gate_mode, parsed.diag_loss, parsed.projector, parsed.av_dropout,
                                  parsed.sensor_dropout, parsed.router_lr),
                                 (mode, "hybrid", "independent", 0., .2, .001))
                for variant in ("full", "global"):
                    for rate, tag in ((None, ""), (.2, ""), (0., "_d0"), (.35, "_d35")):
                        self.assertEqual(trainer.variant_folder("v2_2", variant, sensor_dropout=rate,
                                                                gate_mode=mode),
                                         f"v22_{mode}{tag}_{variant}")
        self.assertEqual(trainer.variant_folder("v2_2", "full"), "v22_log_full")
        for arch in ("tier1", "tier1_1", "v2", "v2_1"):
            with self.assertRaises(ValueError):
                trainer.variant_folder(arch, "full", gate_mode="qr")
        for kwargs in (dict(gate_mode="other"), dict(diag_loss="ce_av"), dict(projector="shared_basis")):
            with self.assertRaises(ValueError):
                trainer.variant_folder("v2_2", "full", **kwargs)

    def test_v22_checkpoint_and_reaudit_mode(self):
        from scripts import run
        log, qr = self.build(), self.build("qr")
        for model, other in ((log, qr), (qr, log)):
            state = trainer.checkpoint(model, {}, self.config, 1, .5)
            self.assertEqual(state["config"]["gate_mode"], model.gate_mode)
            self.assertEqual("null_dirs" in state["model"], model is qr)
            with self.assertRaisesRegex(ValueError, "gate_mode"):
                trainer.restore(other, state)
            missing = dict(state["config"])
            del missing["gate_mode"]
            with self.assertRaisesRegex(ValueError, "gate_mode"):
                trainer.restore(model, dict(state, config=missing))
            for bad in (dict(gate_mode=other.gate_mode), dict(av_dropout=.2)):
                with self.assertRaises(ValueError):
                    trainer.checkpoint(model, {}, dict(self.config, **bad), 1, .5)
                with self.assertRaises(ValueError):
                    trainer.restore(model, dict(state, config=dict(state["config"], **bad)))
            path = self.folder / "saved.pt"
            torch.save(state, path)
            argv = ["run.py", "audit", "--checkpoint", str(path), "--gate-mode", other.gate_mode]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "gate_mode"):
                run.main()

    def test_v22_paired_order_fit_audit_and_aggregate(self):
        update = trainer.update
        def record(model, optimizer, data, indices, *args, **kwargs):
            order.extend(indices)
            return update(model, optimizer, data, indices, *args, **kwargs)

        expected = torch.randperm(len(self.corpus.train),
                                  generator=torch.Generator().manual_seed(1111 + 200003)).tolist()
        for mode in ("log", "qr"):
            order = []
            trainer.seed_all(1111)
            model = self.build(mode)
            folder = self.folder / "sims" / f"v22_{mode}_full"
            run = folder / "seed_1111"
            cfg = dict(self.config, epochs=1, microbatch=6)
            with patch.object(trainer, "update", side_effect=record), patch("builtins.print"), \
                    patch.object(self.corpus, "split", wraps=self.corpus.split) as split:
                result = trainer.fit(model, self.corpus, cfg, run)
            self.assertEqual(order, expected)
            self.assertEqual([c.args[0] for c in split.call_args_list], ["valid", "valid", "test"])
            self.assertEqual(result["best_valid_mae"], result["valid"]["MAE_unrounded"])
            self.assertEqual(result["config"]["gate_mode"], mode)
            self.assertEqual(result["config"]["av_dropout"], 0.)
            saved = torch.load(run / "best_valid_mae.pt", map_location="cpu")
            self.assertEqual(saved["config"], result["config"])
            self.assertTrue(saved["model"]["router.ema_init"].all())
            history = json.loads((run / "history.json").read_text())
            self.assertEqual(history[0]["train_probe"]["gate_mode"], mode)
            reports = json.loads((run / "audit.json").read_text())
            for name in ("valid", "test"):
                report = reports[name]
                self.assertEqual(report["gate_mode"], mode)
                self.assertEqual(report["training_sensor_dropout"], .2)
                self.assertEqual(len(report["router"]["theta"][0]), 8)
                self.assertIn("mean_gate", report)
                self.assertEqual(len(report["shuffled"]["mae"]), 10)
                self.assertEqual(set(report["swaps"]), {"A", "V", "AV"})
            for seed in (1113, 1115):
                path = folder / f"seed_{seed}"
                path.mkdir()
                audit.write_json(path / "result.json", dict(result, config=dict(result["config"], seed=seed)))
        self.assertEqual(set(trainer.aggregate(self.folder)), {"sims/v22_log_full", "sims/v22_qr_full"})
        for bad in ("log", "bogus", None):
            result["config"]["gate_mode"] = bad
            audit.write_json(run / "result.json", result)
            with self.assertRaises(ValueError):
                trainer.aggregate(self.folder)


if __name__ == "__main__":
    unittest.main()
