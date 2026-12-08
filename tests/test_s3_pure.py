"""CPU-only protocol, single-pass, optimization and corroboration regressions."""
import json
import io
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from comor_v2.stage3 import evaluation, protocol
from comor_v2.stage3.lora import projection_roles
from comor_v2.stage3_pure import grouped_plan, pooled_epoch, prepared, probe_v1
from comor_v2.stage3_pure import eval_combo1, probe, readout, runner, training
from comor_v2.stage3_pure.model import PureOnePassModel, PureRoleUpdate
from comor_v2.stage3_pure import model as pure_model


class TinyLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(self.self_attn, name, nn.Linear(width, width, bias=False))

    def forward(self, x, mask):
        a = self.self_attn
        weights = a.q_proj(x) @ a.k_proj(x).transpose(1, 2) / x.size(-1)**.5
        return x + .1 * (weights.masked_fill(~mask, -1e9).softmax(-1) @ a.v_proj(x))


class TinyBackend(nn.Module):
    width = 16

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(30, self.width)
        self.layers = nn.ModuleList(TinyLayer(self.width) for _ in range(28))
        self.norm = nn.LayerNorm(self.width)

    def embed(self, ids):
        return self.embedding(ids)

    def prepare(self, real, dtype):
        seq = real.size(1)
        return real[:, None, :] & torch.ones(seq, seq, dtype=torch.bool).tril(), None

    def run_layer(self, layer, hidden, mask, positions):
        return layer(hidden, mask)


def batch(n=4):
    gen = torch.Generator().manual_seed(42)
    t_idx = torch.arange(2, 2+n)
    slots = t_idx[:, None] + torch.arange(1, 9)
    m_idx = t_idx + 10
    pos = torch.arange(int(m_idx.max()) + 2)
    real = pos <= m_idx[:, None]
    return dict(id=[f"video{i}$_$0" for i in range(n)], t_idx=t_idx, m_idx=m_idx,
                input_ids=torch.randint(30, (n, len(pos)), generator=gen),
                slot_indices=slots.reshape(n, 2, 4), attention_mask=real,
                role_t_mask=pos <= t_idx[:, None], role_m_mask=(pos > t_idx[:, None]) & real,
                prompt_m_mask=(pos > t_idx[:, None]+8) & real,
                audio=torch.randn(n, 6, 5, generator=gen), vision=torch.randn(n, 6, 20, generator=gen),
                presence=torch.ones(n, 2, dtype=torch.bool), audio_lengths=torch.full((n,), 6),
                vision_lengths=torch.full((n,), 6), quality=torch.rand(n, 2, generator=gen),
                labels=torch.linspace(-1., 1., n))


def new_model():
    torch.manual_seed(51)
    return PureOnePassModel(TinyBackend(), "mosi")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_prefix_and_structured_gates(self):
        model, inp = new_model().eval(), batch()
        with torch.no_grad():
            reference = model(inp, return_diagnostics=True)
            other = dict(inp, audio=-inp["audio"], vision=inp["vision"].flip(1),
                         audio_lengths=torch.tensor([4, 0, 3, 6]),
                         presence=torch.tensor([[1, 1], [1, 1], [1, 0], [1, 1]], dtype=torch.bool))
            res = model(other, ssd_actions=torch.tensor([1, 2, 3, 4]), return_diagnostics=True)
            for key in ("score", "logits", "polarity"):
                self.assertTrue(torch.equal(reference["T"][key], res["T"][key]))
            self.assertFalse(torch.equal(reference["G"]["score"], res["G"]["score"]))
            self.assertEqual(res["effective_is_00"].tolist(), [False, True, True, True])
            self.assertEqual(res["gamma"].shape[1], 4)
            self.assertEqual(torch.count_nonzero(res["gamma"][1:]).item(), 0)
            self.assertTrue(torch.all(res["gamma"][0, :, -1] == 1.))
            for action, expect in enumerate(((.5,.5),(1.,1.),(1.,0.),(0.,1.),(0.,0.))):
                out = model(inp, ssd_actions=torch.full((4,), action), return_diagnostics=True)
                torch.testing.assert_close(out["gamma"][:, :, -1, :], torch.tensor(expect).expand(4, 4, 2))
            ratio = reference["residual_ratio"]
            active = reference["gamma"].any(-1)
            self.assertAlmostEqual(float(ratio[active].mean()), .05, delta=.008)
            self.assertAlmostEqual(float(ratio[:, :, -2:].mean()), .05, delta=.013)

    def test_sliced_lora_parity_and_visited_tokens(self):
        for n in (1, 4):
            inp = batch(n)
            x = torch.randn(n, inp["input_ids"].size(1), 16)
            layer = PureRoleUpdate(16, 10, 3, True).eval()
            seen = []
            for adapter in (layer.text, layer.multimodal):
                nn.init.normal_(adapter.up.weight)
            with torch.no_grad(), projection_roles(inp["role_t_mask"], inp["role_m_mask"]):
                layer.sliced_eval = False
                dense = layer(x)
                layer.sliced_eval = True
                for adapter in (layer.text, layer.multimodal):
                    adapter.register_forward_pre_hook(lambda m, args: seen.append(args[0].numel()//16))
                torch.testing.assert_close(layer(x), dense)
            self.assertEqual(seen, [int(inp[k].sum()) for k in ("role_t_mask", "role_m_mask")])
            model = new_model().eval()
            for adapter in model.modules():
                if isinstance(adapter, PureRoleUpdate) and adapter.text is not None:
                    nn.init.normal_(adapter.text.up.weight)
                    nn.init.normal_(adapter.multimodal.up.weight)
            with torch.no_grad():
                out = model(inp)
                for adapter in model.modules():
                    if isinstance(adapter, PureRoleUpdate):
                        adapter.sliced_eval = False
                dense = model(inp)
            for role in ("T", "G"):
                torch.testing.assert_close(out[role]["score"], dense[role]["score"])

    def test_checkpoint_replay_and_shared_histogram_gradients(self):
        model, inp = new_model().train(), batch(1)
        calls = [0] * 28
        def count(i):
            def hook(module, args):
                calls[i] += 1
            return hook
        for i, layer in enumerate(model.layers):
            layer.register_forward_pre_hook(count(i))
        out = model(inp, ssd_actions=torch.tensor([0]))
        self.assertEqual(calls, [1] * 28)
        out["G"]["logits"].square().mean().backward()
        self.assertTrue(all(c > 1 for c in calls))
        self.assertGreater(float(model.outputs["G"].trunk[1].weight.grad.norm()), 0)
        self.assertGreater(float(model.evidence[0].output.weight.grad.norm()), 0)
        self.assertFalse(any("signed_heads" in k or "private_histograms" in k for k,_ in model.named_parameters()))

    def test_fallback_window_denominator_and_detach(self):
        g = torch.tensor([.3, .2, -.9], requires_grad=True)
        t = torch.tensor([-.1, .1, -.1], requires_grad=True)
        mask = torch.tensor([True, False, True])
        loss = (training.null_consistency(g[:1], t[:1], mask[:1], 2)
                + training.null_consistency(g[1:], t[1:], mask[1:], 2))
        ref = .15 * nn.functional.smooth_l1_loss(g[mask], t.detach()[mask], beta=.1)
        torch.testing.assert_close(loss, ref)
        loss.backward()
        torch.testing.assert_close(g.grad, torch.tensor([.075, 0., -.075]))
        self.assertIsNone(t.grad)
        self.assertEqual(float(training.null_consistency(g,t,~torch.ones_like(mask),0)), 0.)


class TrainingTests(unittest.TestCase):
    def test_pilot_refit_and_deploy_use_their_own_roles_and_horizons(self):
        train = SimpleNamespace(ids=[f"video{i}$_$0" for i in range(30)])
        valid = SimpleNamespace(ids=[f"valid{i}$_$0" for i in range(5)])
        plans = grouped_plan(train.ids, inner_seed=2026)
        selections = [1, 2, 3, 2, 3]
        seen = []

        def prepare(ds, split, view):
            return {"train": train, "valid": valid}[split]

        def loader(part, stats, ix, *args, labels=False, **kwargs):
            return SimpleNamespace(ids=part.ids if ix is None else [part.ids[i] for i in ix], labeled=labels)

        def fit(**args):
            identity = args["identity"]
            seen.append((args["fit_loader"].ids, args["stop_loader"], args["limit"], args["seed"]))
            self.assertTrue(args["fit_loader"].labeled)
            if identity["kind"] == "pilot":
                k = identity["index"]
                self.assertTrue(args["stop_loader"].labeled)
                curve = [abs(e - selections[k]) for e in range(1, 7)]
                return dict(best_epoch=selections[k], history=[{"inner_native_mae":{"mean": v}} for v in curve])
            return dict(best_epoch=args["limit"])

        def predict(model, stream):
            self.assertFalse(stream.labeled)
            return {"ids": np.asarray(stream.ids)}

        with tempfile.TemporaryDirectory() as root, patch.object(runner, "OUT", Path(root)), \
                patch.object(runner, "prepared", side_effect=prepare), \
                patch.object(runner, "fit_role_statistics", return_value={}), \
                patch.object(runner, "load_tokenizer", return_value=None), \
                patch.object(pure_model, "build_model", side_effect=lambda *args: nn.Linear(1, 1)), \
                patch.object(runner, "make_loader", side_effect=loader), \
                patch.object(training, "run_training", side_effect=fit), \
                patch.object(training, "predict_rows", side_effect=predict):
            protocol.atomic_json(Path(root) / "protocol.json", {})
            for k, plan in enumerate(plans):
                runner._fit("mosei", "pilot", k, "cpu")
                ids, stop, horizon, seed = seen[-1]
                self.assertEqual((horizon, seed), (6, 2026 + k))
                self.assertEqual(ids, [train.ids[i] for i in plan["fit"]])
                self.assertEqual(stop.ids, [train.ids[i] for i in plan["early_stop"]])
                runner._fit("mosei", "oof", k, "cpu")
                self.assertEqual(seen[-1], ([train.ids[i] for i in plan["refit"]], None, selections[k], 12026+k))
            runner._fit("mosei", "deploy", 1111, "cpu")
            self.assertEqual(seen[-1], (train.ids, None, 2, 1111))
            with np.load(Path(root) / "mosei" / "deploy" / "1111" / "valid.npz") as predictions:
                np.testing.assert_array_equal(predictions["ids"], valid.ids)

    def test_last_applied_lr_and_ema_half_life(self):
        for total in (1, 2, 41, 511):
            m = new_model()
            opt, sch = training.make_optimizer(m, total)
            used = []
            for _ in range(total):
                used.append(opt.param_groups[0]["lr"] / opt.param_groups[0]["initial_lr"])
                opt.step()
                sch.step()
            self.assertAlmostEqual(used[-1], .05)
            if total > 1:
                self.assertAlmostEqual(max(used), 1.)
        for steps in (40, 511):
            m = nn.Linear(1, 1, bias=False)
            ema = training.EMAHelper(m, steps, warmup_steps=2)
            self.assertAlmostEqual(ema.decay**(.5*steps), .5)
            for step in (1, 2, 3):
                m.weight.data.fill_(step)
                ema.update(m, step)
            live = m.weight.detach().clone()
            with ema.apply(m):
                self.assertAlmostEqual(float(m.weight.item()), 3.-ema.decay, places=6)
            self.assertTrue(torch.equal(live, m.weight))

    def test_interrupted_resume_matches_uninterrupted(self):
        torch.set_num_threads(1)
        def run(path):
            model = new_model()
            loader = DataLoader([batch(2), batch(2)], batch_size=None, shuffle=True,
                                generator=torch.Generator().manual_seed(21))
            # Stop loader has its own generator, just as the real train/stop loaders do.
            stop = DataLoader([batch(2)], batch_size=None, generator=torch.Generator().manual_seed(22))
            report = training.run_training(model=model, fit_loader=loader, ds="mosi", limit=3, seed=123,
                                           identity={"kind":"pilot"}, resume_path=path, stop_loader=stop)
            return model, report
        save = training.save_torch
        def save_then_interrupt(path, value):
            save(path, value)
            raise InterruptedError
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.pt", Path(tmp)/"b.pt"
            uninterrupted, expected = run(a)
            with patch.object(training, "save_torch", side_effect=save_then_interrupt), self.assertRaises(InterruptedError):
                run(b)
            resumed, actual = run(b)
            self.assertEqual(expected["history"], actual["history"])
            for name, w in uninterrupted.named_parameters():
                self.assertTrue(torch.equal(w, dict(resumed.named_parameters())[name]))
            aa, bb = [torch.load(p, map_location="cpu", weights_only=True) for p in (a, b)]
            for key in ("live", "ema", "best_ema"):
                for name, value in aa[key].items():
                    self.assertTrue(torch.equal(value, bb[key][name]))
            self.assertTrue(torch.equal(aa["ssd_rng"], bb["ssd_rng"]))


def router_table(seed, n=50):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, n)
    t, g = (z + rng.normal(0, .25, n) for _ in range(2))
    p = rng.dirichlet(np.ones(7), size=(n, 3))
    ids = np.array([f"v{i//2}$_${i%2}" for i in range(n)])
    return dict(ids=ids, z=z, T=t, G=g, logits_T=rng.normal(size=(n, 31)),
                logits_G=rng.normal(size=(n, 31)), probabilities=p,
                presence=rng.random((n,2)) > .2, quality=rng.uniform(size=(n,2)),
                fold=(np.arange(n)//2)%5)


class ReadoutTests(unittest.TestCase):
    def test_fold_local_fit_canonical_metrics_controls_and_no_external_scores(self):
        train, valid = router_table(5), router_table(6)
        with patch.object(readout, "_preprocess", wraps=readout._preprocess) as fit_inputs:
            fits = readout.fit_readout(train, "sims")
        self.assertEqual(fit_inputs.call_count, 6)
        # The synthetic labels are unique row fingerprints, even after stripping IDs.
        for k, call in enumerate(fit_inputs.call_args_list):
            expected = train["z"][train["fold"] != k] if k < 5 else train["z"]
            np.testing.assert_array_equal(call.args[0]["z"], expected)
        tables = [dict(valid, G=valid["G"] + i*.01) for i in range(3)]
        rows, report = readout.evaluate_pure_valid(fits, tables, "sims", conflict=valid["z"] > 0)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["bootstrap_draws"], 5000)
        self.assertEqual(report["conflict"]["n"], int((valid["z"]>0).sum()))
        for seed, tab in zip(protocol.SEEDS, tables):
            r = rows[str(seed)]
            self.assertEqual(r["DG_R_CU_shuffle"].shape, (20, len(valid["z"])))
            for key in ("raw", "translated"):
                self.assertLessEqual(np.mean(evaluation.prepare_errors("sims",r["z"],r[key+"_segment_oracle"])),
                                     np.mean(evaluation.prepare_errors("sims",r["z"],r[key+"_endpoint_oracle"]))+1e-12)
            for key in readout.ROUTERS:
                pred, gate = readout.predict(fits,key,dict(tab,reference=np.full((len(tab["z"]),4), 999.)))
                np.testing.assert_allclose(r[key],pred)
                np.testing.assert_array_less(gate[:,0], np.full(len(gate),1.00000001))
                self.assertIn(f"{key} over {key}_mean", report["comparisons"])
                self.assertIn(f"{key} over {key}_shuffle", report["comparisons"])
            m = fits["models"]["DG_R_CU"]
            dgmean = r["G"] * (1+fits["models"]["U_four"]["a"]) + fits["models"]["U_four"]["b"]
            rv = readout.visual_residual(tab, {"mean":[0,0,fits["models"]["U_four"]["visual_center"]]})
            dgmean += m["train_mean_gate"][0]*(r["T"]-r["G"]) + m["train_mean_gate"][1]*rv
            np.testing.assert_allclose(dgmean, r["DG_R_CU_mean"])
            np.testing.assert_allclose(r["DG_R_CU_shuffle"][0],
                r["G"]*(1+fits["models"]["U_four"]["a"]) + fits["models"]["U_four"]["b"] +
                r["DG_R_CU_gate"][r["gate_donors"][0],0]*(r["T"]-r["G"]) +
                r["DG_R_CU_gate"][r["gate_donors"][0],1]*rv)

        # Exercise the normal result writer with paired, already-scored synthetic rows.
        historical = {k: np.zeros((3, len(valid["ids"]))) for k in
                      ("Mid14_S_static", "Mid14_U_four", "Mid14_R_anchor", "Dual7B_U_four")}
        with tempfile.TemporaryDirectory() as root, patch.object(eval_combo1, "ROOT", Path(root)), \
                patch.object(eval_combo1, "tables", return_value=(train, tables)), \
                patch.object(readout, "fit_readout", return_value=fits), \
                patch.object(readout, "evaluate_pure_valid", return_value=(rows, report)), \
                patch.object(eval_combo1, "sims_valid_conflict", return_value=valid["z"] > 0), \
                patch.object(eval_combo1, "historical_errors", return_value=historical):
            directory = Path(root) / "onepass_v2" / "sims"
            actual, errors, ids = eval_combo1.fit_and_evaluate("sims", directory, "v2", directory / "readouts")
            for i, seed in enumerate(protocol.SEEDS):
                repetitions = rows[str(seed)]["DG_R_CU_shuffle"]
                expected = evaluation.prepare_errors("sims", valid["z"], repetitions).mean(axis=0)
                np.testing.assert_allclose(errors["DG_R_CU_shuffle"][i], expected)
            np.testing.assert_array_equal(ids, valid["ids"])
            protocol.atomic_json(directory / "report.json", {"validation": actual})
            summary = eval_combo1.publish_summary(2)
            self.assertFalse(summary["complete"])
            self.assertFalse(summary["profile_complete"])
            self.assertIn("Gain over shuffled gate", (directory.parent / "summary_valid.md").read_text())

    def test_conflict_reader_skips_unrelated_payloads(self):
        ids = ["video0$_$0", "video1$_$1"]
        native = np.array([-.5, .8], np.float32)
        forbidden = b"hidden split sentinel " * 5000
        payload = pickle.dumps({"other": forbidden, "valid": {
            "id": ids[::-1], "regression_labels": native[::-1], "regression_labels_T": [.7, .2]}}, protocol=4)
        start = payload.index(forbidden)

        class Guard(io.BytesIO):
            def read(self, n=-1):
                if self.tell() < start + len(forbidden) and (n < 0 or self.tell() + n > start):
                    raise AssertionError("Read a payload outside the selected validation fields")
                return super().read(n)

        with patch.object(Path, "open", return_value=Guard(payload)) as opened:
            mask = eval_combo1.sims_valid_conflict(ids, native)
            opened.assert_called_once_with("rb", buffering=0)
        self.assertEqual(mask.tolist(), [True, False])

    def test_probe_masks_leave_unimodal_targets_and_contract_intact(self):
        torch.manual_seed(12)
        p = probe.CoalitionProbeV2(protocol.DATASETS["mosi"]).eval()
        inp = dict(batch(), text=torch.randn(4, 5, 768), text_mask=torch.ones(4,5,dtype=torch.bool))
        inp["presence"][0,1] = False
        f1, l1 = p(inp)
        f0, l0 = p(inp, torch.zeros_like(inp["presence"]))
        torch.testing.assert_close(l0,l1)
        self.assertFalse(torch.equal(f1,f0))
        self.assertEqual(l1.shape,(4,3,7))
        probe.probe_loss(f0,l0,inp,3.).backward()
        self.assertTrue(all(float(h.weight.grad.norm()) > 0 for h in p.heads))
        res=probe.infer_batch(p,inp,torch.device("cpu"))
        self.assertEqual(set(res),{"presence","quality","probabilities"})
        np.testing.assert_allclose(res["probabilities"].sum(-1), 1., atol=1e-6)

    def test_probe_crossfit_deploy_diagnostics_and_cache(self):
        rng = np.random.default_rng(31)
        def source(split, n):
            streams = {m: [rng.standard_normal((2, d)).astype("f") for _ in range(n)]
                       for m, d in (("audio", 5), ("vision", 20))}
            return SimpleNamespace(ids=[f"{split}{i}$_$0" for i in range(n)], view="probe", split=split,
                                   sequences=streams, labels=np.linspace(-3, 3, n, dtype="f"),
                                   quality=np.ones((n, 2), dtype="f"),
                                   text=rng.standard_normal((n, 2, 768)).astype("f"))

        sources = {"train": source("train", 15), "valid": source("valid", 5)}
        outer = grouped_plan(sources["train"].ids)
        def baseline(ds, split):
            ids = sources[split].ids
            p = dict(ids=np.asarray(ids), probabilities=np.full((len(ids), 3, 7), 1/7),
                     presence=np.ones((len(ids), 2), bool), quality=sources[split].quality)
            if split == "train":
                p["fold"] = np.empty(len(ids), dtype=int)
                for k, plan in enumerate(outer):
                    p["fold"][plan["outer_held"]] = k
            return p

        with tempfile.TemporaryDirectory() as root, patch.object(probe, "ROOT", Path(root)), \
                patch.object(probe, "PILOT_EPOCHS", 2), patch.object(probe, "probe_v1", side_effect=baseline), \
                patch.object(probe, "prepared", side_effect=lambda ds, split, view: sources[split]):
            manifest = probe.train_probe("mosi", "cpu")
            self.assertEqual(manifest["deploy_fit_ids"], sources["train"].ids)
            self.assertIn(manifest["K_deploy"], (1, 2))
            self.assertEqual(set(manifest["diagnostics"]), {"oof", "valid"})
            for split in sources:
                with np.load(Path(root) / "probes_v2" / "mosi" / f"{split}.npz") as p:
                    self.assertEqual(set(p.files), set(baseline("mosi",split)))
                    self.assertEqual(p["probabilities"].shape, (len(sources[split].ids), 3, 7))
                    if split == "train":
                        np.testing.assert_array_equal(p["fold"], baseline("mosi",split)["fold"])
            with patch.object(probe, "_fit", side_effect=AssertionError("retrained committed probe")):
                self.assertEqual(probe.train_probe("mosi", "cpu"), manifest)

    def test_split_guards_group_plans_and_hardware_claims(self):
        with patch.object(protocol,"read_json",side_effect=AssertionError("unexpected read")):
            for split in ("test","../valid","other"):
                with self.assertRaises(ValueError):
                    prepared("sims",split,"T")
                with self.assertRaises(ValueError):
                    probe_v1("sims",split)
            with self.assertRaises(ValueError):
                eval_combo1.tables("../mosi",Path("."),"v1")
        ids = [f"group{i//2}$_${i%2}" for i in range(60)]
        for plan in grouped_plan(ids):
            roles = {k:{ids[i].split("$_$")[0] for i in ix} for k,ix in plan.items()}
            self.assertFalse(roles["outer_held"] & roles["refit"])
            self.assertFalse(roles["fit"] & roles["early_stop"])
            self.assertEqual(roles["refit"],roles["fit"]|roles["early_stop"])
        self.assertEqual(pooled_epoch([[.1,.9],[.8,.1]], [1,10]), 2)
        self.assertEqual(pooled_epoch([[.1,.1]], [1]), 1)
        tasks = runner.plan_tasks(("mosei",))
        self.assertEqual(len(tasks["mosei/deploy/1111"]), 5)
        self.assertEqual(tasks["mosei/oof/2"], ("mosei/pilot/2",))
        self.assertFalse(runner.eligible("mosei/profile","NVIDIA A800"))
        self.assertTrue(runner.eligible("mosei/profile","GeForce RTX 3090"))
        self.assertTrue(runner.eligible("mosei/oof/2","RTX 4090"))
        self.assertEqual(runner.training_budget("mosei"),6)
        self.assertEqual(runner.training_budget("sims"),8)


if __name__ == "__main__":
    unittest.main()
