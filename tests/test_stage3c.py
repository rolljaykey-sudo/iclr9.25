"""Stage 3C CPU controls using the existing tiny native 28-block BF16 model."""
import json
import math
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

from comor_tier1 import audit, trainer
from comor_tier1.math_utils import alternative_conflicts, diagnostics
from comor_tier1.model import CONTROLS, FeatureRouter
from scripts import run
from tests import test_comor_tier1 as base


class Stage3CTest(base.Fixture):
    build = base.V22Test.build

    def test_cli_and_output_contract(self):
        for command in ("preflight", "train"):
            argv = ["run.py", command, "--dataset", "mosi", "--arch", "v2_2"]
            for control in CONTROLS:
                flags = [] if control == "none" else ["--control", control]
                with patch.object(sys, "argv", argv + flags):
                    args = run.arguments()
                self.assertEqual(args.control, control)
                suffix = control if flags else "full"
                self.assertEqual(trainer.variant_folder("v2_2", "full", control=control),
                                 "v22_log_" + suffix)
            for flag, value in (("--arch", "v2_1"), ("--gate-mode", "qr"),
                                ("--router-variant", "global"), ("--projector", "shared_basis"),
                                ("--diag-loss", "ce_av"), ("--sensor-dropout", "0"),
                                ("--av-dropout", "0.2"), ("--control", "unknown")):
                with patch.object(sys, "argv", argv + ["--control", "js_conflict", flag, value]), \
                        patch("sys.stderr"), self.assertRaises(SystemExit):
                    run.arguments()
        with self.assertRaises(ValueError):
            trainer.variant_folder("v2_2", "uniform", control="feature_router")

    def test_counts_optimizer_and_paired_rng(self):
        for dims, baseline in (((5, 20), 3230452), ((33, 709), 3276340)):
            for control in CONTROLS:
                trainer.seed_all(1111)
                model = self.build(dims=dims, width=4096, control=control)
                if control == "none":
                    rng = torch.get_rng_state()
                    common = {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                params = {k: p for k, p in model.named_parameters() if p.requires_grad}
                delta = {"independent_heads": 3170397, "feature_router": 7754}.get(control, 0)
                self.assertEqual(sum(p.numel() for p in params.values()), baseline + delta)
                opt = trainer.optimizer_for(model)
                groups = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups
                          for p in g["params"]}
                for name, p in params.items():
                    if name in common and name != "router.theta":
                        self.assertTrue(torch.equal(p, common[name]), name)
                    if name.startswith(("diag_heads.", "router.")):
                        rate = .001 if name.startswith("router.") else .0003
                        self.assertEqual(groups[id(p)], (rate, .01 if p.ndim == 2 else 0.))

    def test_independent_copy_gradients_and_interleaving(self):
        model = self.build(control="independent_heads")
        for param_set in zip(model.readout.head.parameters(),
                             *(head.parameters() for head in model.diag_heads)):
            self.assertEqual(len({p.data_ptr() for p in param_set}), 4)
            self.assertTrue(all(torch.equal(p, param_set[0]) for p in param_set))
        with torch.no_grad():
            for i, head in enumerate(model.diag_heads):
                head[3].bias[i] += 5
        states = tuple(torch.randn(8, 32) for _ in range(3))
        mixed = model.readout.mix(states).view(4, 2, -1)
        heads = model.diag_heads[1:]
        hidden = torch.stack([h[1](h[0](mixed[:, i])) for i, h in enumerate(heads)], 1)
        rng = torch.get_rng_state()
        dropped = F.dropout(hidden.flatten(0, 1), .1).view_as(hidden)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        logits, clean = model._independent_logits(states, heads, True)
        self.assertTrue(torch.equal(torch.get_rng_state(), after))
        self.assertFalse(clean.requires_grad)
        for i, head in enumerate(heads):
            torch.testing.assert_close(logits[:, i], head[3](dropped[:, i]))
            torch.testing.assert_close(clean[:, i], head[3](hidden[:, i]))
        out = model(self.batch)
        out["diagnostic_loss"].backward()
        self.assertTrue(all(p.grad is None for p in model.readout.head.parameters()))
        for module in [*model.diag_heads, *model.encoders, *model.projectors, *model.readout.norms]:
            self.assertTrue(all(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()))
        self.assertGreater(model.readout.beta.grad.norm().item(), 0)
        self.assertEqual(trainer.v2_2_invariants(model, self.batch)["anchor_max_diff"], 0.)

    def test_conflict_values_and_masks(self):
        h = torch.tensor([[[1., 0.], [0., 1.], [-1., 0.]]], requires_grad=True)
        p = torch.tensor([[[1., 0.], [0., 1.], [.5, .5]]], requires_grad=True)
        present = torch.ones(1, 3, dtype=torch.bool)
        js_half = (.75 * math.log(4 / 3)) / math.log(2)
        for control, expected in (("cosine_conflict", [.5, 1., .5]),
                                  ("js_conflict", [1., js_half, js_half])):
            c = alternative_conflicts(control, p, h, present)
            torch.testing.assert_close(c, torch.tensor([expected]))
            self.assertFalse(c.requires_grad)
            same = alternative_conflicts(control, p[:, :1].expand_as(p), h[:, :1].expand_as(h), present)
            self.assertFalse(same.any())
            missing = alternative_conflicts(control, p, h, torch.tensor([[True, False, True]]))
            torch.testing.assert_close(missing, torch.tensor([[0., expected[1], 0.]]))

    def test_routed_conflicts_and_interactions(self):
        presence = torch.ones(4, 3, dtype=torch.bool)
        for control in ("none", "cosine_conflict", "js_conflict"):
            model = self.build(control=control).train()
            mixes = []
            mix = model.readout.mix

            def capture(states):
                h = mix(states)
                mixes.append(h.detach())
                return h

            with patch.object(model.readout, "mix", side_effect=capture), \
                    patch.object(model, "_states", wraps=model._states) as states, \
                    patch.object(model.router, "route", wraps=model.router.route) as routed:
                out = model(self.batch)
            self.assertEqual(states.call_count, 2)
            p, u = out["p"], out["entropy"]
            if control == "none":
                expected = diagnostics(p.log(), presence)[1]
            elif control == "js_conflict":
                expected = alternative_conflicts(control, p, None, presence)
            else:
                features = torch.cat((mixes[0][:, None], mixes[1].view(4, 2, -1)), 1)
                expected = alternative_conflicts(control, None, features, presence)
            torch.testing.assert_close(out["conflicts"], expected)
            phi = routed.call_args.args[0]
            torch.testing.assert_close(phi[:, :, 5], expected[:, :2])
            torch.testing.assert_close(phi[:, :, 6], expected[:, 2:].expand(-1, 2))
            torch.testing.assert_close(phi[:, :, 7], expected[:, :2] * (u[:, :1] - u[:, 1:]))

    def test_feature_detach_mask_and_step_gradients(self):
        router = FeatureRouter()
        self.assertEqual(sum(p.numel() for p in router.parameters()), 7772)
        f = torch.randn(8, 3, 256, requires_grad=True)
        presence = torch.ones(8, 3, dtype=torch.bool)
        presence[0, 1] = False
        presence[1, 2] = False
        opt = torch.optim.AdamW(router.parameters(), lr=.001)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            _, g, _, stats = router(f, presence)
            self.assertFalse(any(x.requires_grad for x in stats))
            self.assertFalse(g[~presence[:, 1:]].any())
            self.assertEqual(stats[2][0].tolist(), [7]*20 + [6]*10)
            self.assertEqual(stats[2][1].tolist(), [7]*10 + [6]*10 + [7]*10)
            (g * torch.arange(8)[:, None]).sum().backward()
            self.assertIsNone(f.grad)
            for layer in router.projections:
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertEqual(bool(layer.weight.grad.norm() > 0), step == 1)
            opt.step()
            router.update_stats(*stats)
        router.eval()
        ref = router(f, presence)[1]
        altered = f.detach().clone()
        altered[~presence] = 1e4
        torch.testing.assert_close(router(altered, presence)[1], ref, rtol=0, atol=0)
        mean = router.ema_mean.clone()
        router.update_stats(*stats)
        self.assertTrue(torch.equal(mean, router.ema_mean))

    def test_feature_sources_and_rng(self):
        for control in CONTROLS:
            trainer.seed_all(1111)
            model = self.build(control=control).train()
            with patch.object(model.projectors[0], "forward", wraps=model.projectors[0].forward) as a, \
                    patch.object(model.projectors[1], "forward", wraps=model.projectors[1].forward) as v, \
                    patch.object(model.router, "forward", wraps=model.router.forward) as router:
                out = model(self.batch)
            if control == "none":
                rng, tokens = torch.get_rng_state(), out["tokens"].detach()
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(torch.equal(tokens, out["tokens"]))
            if control == "feature_router":
                f = router.call_args.args[0]
                self.assertFalse(f.requires_grad)
                for i, spy in enumerate((a, v), 1):
                    self.assertTrue(torch.equal(f[:, i], spy.call_args.args[0].flatten(1)))
                text = model.readout.mix(model.text_states(self.batch, out["presence"]))
                torch.testing.assert_close(f[:, 0], model.readout.head[1](model.readout.head[0](text)))

    def test_feature_ema_partition_and_commit(self):
        router = FeatureRouter()
        x = torch.randn(8, 3, 256)
        mask = torch.rand(8, 3) > .25
        mask[:, 0] = True
        _, _, _, full = router(x, mask)
        parts = [router(a, b)[3] for a, b in zip(x.split(2), mask.split(2))]
        self.assertFalse(router.ema_init.any())
        for original, values in zip(full, zip(*parts)):
            torch.testing.assert_close(original, sum(values))
        model = self.build(control="feature_router")
        opt = trainer.optimizer_for(model)
        with patch.object(model.router, "update_stats", wraps=model.router.update_stats) as commit:
            trainer.update(model, opt, self.corpus.train, list(range(8)), 2)
        self.assertEqual(commit.call_count, 1)
        sums, sq, counts = commit.call_args.args
        self.assertTrue((counts == 8).all())
        torch.testing.assert_close(model.router.ema_mean, sums / counts)
        torch.testing.assert_close(model.router.ema_sq, sq / counts)

    def test_preflight_all_controls(self):
        for control in CONTROLS[1:]:
            with self.subTest(control=control):
                trainer.seed_all(1111)
                model = self.build(control=control)
                report = trainer.preflight(model, self.corpus, dict(self.config, control=control))
                for key in ("audio_to_vision_max_diff", "vision_to_audio_max_diff",
                            "zero_gate_invariance_max_diff", "audio_zero_invariance_max_diff",
                            "anchor_max_diff", "anchor_score_max_diff"):
                    self.assertEqual(report[key], 0.)
                self.assertGreater(report["text_conditioned_change"], .001)
                self.assertGreater(report["gate_response"], .001)
                self.assertTrue(report["checkpoint_parity"])
                self.assertTrue(model.router.ema_init.all())
                self.assertTrue(all(p.grad is None for p in model.llm.parameters()))
                norms = report["gradient_norms"]
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in norms.values()))
                for i in range(3):
                    if control == "feature_router":
                        self.assertIn(f"router.projections.{i}", norms)
                    if control == "independent_heads":
                        self.assertIn(f"diag_heads.{i}.3", norms)

    def test_checkpoint_compatibility_and_mismatch(self):
        model = self.build().eval()
        expected = model(self.batch)
        state = trainer.checkpoint(model, {}, self.config, 1, .2)
        self.assertEqual(state["format_version"], 1)
        del state["config"]["control"]
        legacy = self.build()
        # Adapter checkpoints deliberately omit the frozen backbone.
        legacy.llm.load_state_dict(model.llm.state_dict())
        trainer.restore(legacy, state)
        actual = legacy(self.batch)
        for k in ("logits", "logits_diag", "gates", "conflicts"):
            self.assertTrue(torch.equal(expected[k], actual[k]))
        cosine = self.build(control="cosine_conflict")
        with self.assertRaisesRegex(ValueError, "control"):
            trainer.restore(cosine, state)
        cfg = dict(self.config, control="js_conflict")
        with self.assertRaisesRegex(ValueError, "control"):
            trainer.model_config(cosine, cfg)
        other = trainer.checkpoint(self.build(control="js_conflict"), {}, cfg, 1, .2)
        self.assertEqual(set(state["model"]), set(other["model"]))
        with self.assertRaisesRegex(ValueError, "control"):
            trainer.restore(cosine, other)
        with self.assertRaisesRegex(ValueError, "control"):
            audit.audit(cosine, self.corpus, other["config"], self.folder, 1, .2)
        path = self.folder / "saved.pt"
        torch.save(other, path)
        argv = ["run.py", "audit", "--checkpoint", str(path), "--control", "cosine_conflict"]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "control"):
            run.main()

    def test_fit_audit_and_aggregate(self):
        expected = set()
        for control in CONTROLS:
            trainer.seed_all(1111)
            model = self.build(control=control)
            name = trainer.variant_folder("v2_2", "full", control=control)
            expected.add("sims/" + name)
            folder = self.folder / "sims" / name
            dest = folder / "seed_1111"
            cfg = dict(self.config, epochs=1, microbatch=6, control=control)
            with patch("builtins.print"):
                result = trainer.fit(model, self.corpus, cfg, dest)
            self.assertEqual(result["config"]["control"], control)
            self.assertEqual(result["best_valid_mae"], result["valid"]["MAE_unrounded"])
            ckpt = torch.load(dest / "best_valid_mae.pt", map_location="cpu")
            self.assertEqual(ckpt["config"], result["config"])
            other = self.build(control=control)
            other.llm.load_state_dict(model.llm.state_dict())
            trainer.restore(other, ckpt)
            restored = other.state_dict()
            for key, tensor in model.state_dict().items():
                if not key.startswith("llm."):
                    self.assertTrue(torch.equal(restored[key], tensor), key)
            reports = json.loads((dest / "audit.json").read_text())
            metric = {"cosine_conflict": "cosine", "js_conflict": "js"}.get(control, "w1")
            for split in ("test", "valid"):
                report = reports[split]
                self.assertEqual(report["control"], control)
                self.assertEqual(report["conflict_metric"], metric)
                self.assertEqual(set(report["conflicts"]), {"TA", "TV", "AV"})
                self.assertEqual(len(report["shuffled"]["mae"]), 10)
                self.assertIn("mean_gate", report)
                self.assertEqual(set(report["swaps"]), {"A", "V", "AV"})
            for seed in (1113, 1115):
                path = folder / f"seed_{seed}"
                path.mkdir()
                config = dict(result["config"], seed=seed)
                if control == "none":
                    del config["control"]
                audit.write_json(path / "result.json", dict(result, config=config))
        self.assertEqual(set(trainer.aggregate(self.folder)), expected)
        result["config"]["control"] = "js_conflict"
        audit.write_json(dest / "result.json", result)
        with self.assertRaises(ValueError):
            trainer.aggregate(self.folder)
