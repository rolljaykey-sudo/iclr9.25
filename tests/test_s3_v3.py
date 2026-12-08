"""CPU contracts on synthetic clips and a randomly initialized tiny Qwen."""
import multiprocessing
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import Qwen2Config, Qwen2Model

from comor_v2.stage3 import protocol
from comor_v2.stage3_v3 import ROLES, grouped_plan, prepared
from comor_v2.stage3_v3 import readout, runner, training
from comor_v2.stage3_v3.encoder import TemporalEncoder
from comor_v2.stage3_v3.model import OnePassModelV3, build_geometry, effective_presence, make_collator


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 1

    def encode(self, s, add_special_tokens=False):
        if s.startswith("Please"):
            return [50, 51, 52]
        return [2 + i % 40 for i in range(len(s))]

    def __call__(self, texts, *, add_special_tokens, truncation, max_length):
        return {"input_ids": [self.encode(t)[:max_length] for t in texts]}


collate = make_collator(Tokenizer(), "mosi")


def clip(i, length, audio=5, vision=7):
    g = torch.Generator().manual_seed(812 + i)
    return dict(id=f"v{i}$_$1", raw_text="w" * length,
                audio=torch.randn(audio, 5, generator=g), audio_lengths=torch.tensor(audio),
                vision=torch.randn(vision, 20, generator=g), vision_lengths=torch.tensor(vision),
                labels=torch.tensor(float(i % 5 - 2)), presence=torch.tensor([audio > 0, vision > 0]),
                quality=torch.tensor([.6 if audio else 0., .8 if vision else 0.]))


def tiny(layers=4, *, checkpointing=False):
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=200, attention_dropout=0.)
    cfg._attn_implementation = "eager"
    return OnePassModelV3(Qwen2Model(cfg), "mosi", prompt_ids=[50, 51, 52],
                          split_at=24 if layers == 28 else 2, refresh_at=14 if layers == 28 else 1,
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


def child_claim(path, sender):
    with runner.claim(path) as acquired:
        sender.send(acquired)
    sender.close()


def setUpModule():
    torch.set_num_threads(1)


class GeometryTests(unittest.TestCase):
    def test_zones_rope_and_reachability(self):
        rows = [clip(i, n) for i, n in enumerate((0, 31, 32, 33, 140))]
        b = collate(rows)
        c = b["clean_width"]
        self.assertEqual((c, b["input_ids"].shape[1]), (132, 179))
        allowed, pos = build_geometry(b, effective_presence(b))
        graph = allowed[:, 0]
        self.assertFalse(graph.triu(1).any())
        self.assertTrue(graph.diagonal(dim1=-1, dim2=-2).all())
        for i, n in enumerate((0, 31, 32, 33, 128)):
            r, t = min(n, 32), int(b["t_idx"][i])
            np.testing.assert_array_equal(pos[i, :t+1], np.arange(8, t+9))
            np.testing.assert_array_equal(pos[i, c:c+9], np.arange(9))
            np.testing.assert_array_equal(pos[i, c+13:c+13+r], 9+n-r+np.arange(r))
            np.testing.assert_array_equal(pos[i, -2:], n+np.array([9, 10]))
            self.assertEqual(graph[i, c+10, 1:c].sum(), t)
            self.assertFalse(graph[i, c+10, c+5:c+9].any())
            self.assertFalse(graph[i, c+12, c+1:c+5].any())
            self.assertEqual(graph[i, -1, 1:c].sum(), n-r)
            self.assertFalse(graph[i, -1, c+9:c+13].any())
            np.testing.assert_array_equal(b["input_ids"][i, c+13:c+13+r], b["input_ids"][i, 1+n-r:1+n])
            # Propagate the graph to include indirect paths through earlier blocks.
            reach = graph[i].numpy()
            for _ in range(5):
                reach = (reach.astype(np.float32) @ reach.astype(np.float32)) > 0
            self.assertFalse(reach[t, c:].any())
            self.assertFalse(reach[c+10, c+5:c+9].any())
            self.assertFalse(reach[c+12, c+1:c+5].any())
            self.assertFalse(reach[-1, n-r+1:c].any())
            self.assertFalse(reach[-1, c+9:c+13].any())
            self.assertFalse(reach[-1, c+13+r:-2].any())

    def test_two_zone_dispatch_and_batch_invariance(self):
        torch.manual_seed(429)
        model = tiny(28).eval()
        # Exercise nonzero role-specific updates as in a trained deployment.
        for name, p in model.named_parameters():
            if ".adapters." in name and name.endswith(".up.weight"):
                torch.nn.init.normal_(p, std=.012)
        rows = [clip(i, n) for i, n in enumerate((0, 2, 17, 33))]
        batch = collate(rows)
        c = batch["clean_width"]
        lengths, calls = {}, []
        handles = []
        for i, layer in enumerate(model.layers):
            handles.append(layer.register_forward_pre_hook(lambda m, args, i=i: calls.append(i)))
            for projection in ("q_proj", "v_proj"):
                adapters = getattr(layer.self_attn, projection).adapters
                for role, adapter in adapters.items():
                    def record(module, args, key=(i, projection, role)):
                        self.assertNotIn(key, lengths)
                        lengths[key] = args[0].shape[:2]
                    handles.append(adapter.register_forward_pre_hook(record))
        with torch.no_grad():
            outputs = model(batch)
        for h in handles:
            h.remove()
        self.assertEqual(calls, list(range(28)))
        for i in range(28):
            width = batch["input_ids"].shape[1] - c
            expected = {"T": c, "M": width} if i < 24 else {
                "T": c, "Mbank": 9, "TA": 2, "TV": 2, "TAV": width-13}
            for projection in ("q_proj", "v_proj"):
                self.assertEqual({r: tuple(v) for (j, p, r), v in lengths.items()
                                  if (i, projection) == (j, p)}, {r: (4, w) for r, w in expected.items()})
        with torch.no_grad():
            for i, row in enumerate(rows):
                single = model(collate([row]))
                for r in ROLES:
                    torch.testing.assert_close(outputs[r]["logits"][i], single[r]["logits"][0],
                                               atol=2e-6, rtol=1e-5)

    def test_excluded_sensor_and_missing_aliases(self):
        torch.manual_seed(707)
        model = tiny().eval()
        rows = [clip(0, 9), clip(1, 6, 0), clip(2, 3, vision=0), clip(3, 0, 0, 0)]
        batch = collate(rows)
        with torch.no_grad():
            base = model(batch)
            for j, name in enumerate(("audio", "vision")):
                changed = model(dict(batch, **{name: 20. - batch[name]}))
                for r in ("T", ("TV", "TA")[j]):
                    torch.testing.assert_close(base[r]["logits"], changed[r]["logits"], rtol=0, atol=0)
                for r in (("TA", "TV")[j], "TAV"):
                    self.assertGreater((base[r]["logits"][0] - changed[r]["logits"][0]).abs().max(), 1e-5)
            dropped = model(batch, ssd_actions=torch.tensor([2, 4, 3, 1]))
        for key in base["T"]:
            for i, r in ((1, "TV"), (2, "TA"), (3, "T")):
                torch.testing.assert_close(base["TAV"][key][i], base[r][key][i], rtol=0, atol=0)
            torch.testing.assert_close(dropped["TAV"][key][0], base["TA"][key][0])
            torch.testing.assert_close(dropped["TAV"][key][1:], base["T"][key][1:])

    def test_clean_branch_matches_standalone_native_decoder(self):
        torch.manual_seed(337)
        config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=160)
        config._attn_implementation = "eager"
        plain = Qwen2Model(config).eval()
        model = OnePassModelV3(deepcopy(plain), "mosi", prompt_ids=[50, 51, 52],
                               split_at=2, refresh_at=1).eval()
        batch = collate([clip(0, 0), clip(1, 7), clip(2, 33)])
        with torch.no_grad():
            out = model(batch)
            for i, t in enumerate(batch["t_idx"].tolist()):
                ids = batch["input_ids"][i:i+1, :t+1]
                hidden = plain(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
                expected = model.outputs["T"](hidden)
                for key in expected:
                    torch.testing.assert_close(out["T"][key][i], expected[key][0], atol=2e-6, rtol=1e-5)

    def test_gradient_firewall_and_phase_two_freeze(self):
        torch.manual_seed(471)
        model = tiny(checkpointing=True)
        batch = collate([clip(0, 5), clip(1, 3)])
        for freeze in (False, True):
            if freeze:
                model.freeze_text()
            model.train()
            model.zero_grad(set_to_none=True)
            out = model(batch)
            sum(out[r]["logits"].square().sum() for r in ROLES[1:]).backward()
            for n, p in model.named_parameters():
                if n in model.text_parameter_names():
                    self.assertTrue(p.grad is None or not p.grad.count_nonzero(), n)
                    self.assertEqual(p.requires_grad, not freeze)
            self.assertGreater(model.bank[0].weight.grad.abs().sum(), 0.)
            self.assertGreater(model.bank[1].weight.grad.abs().sum(), 0.)
        self.assertFalse(model.outputs["T"].training)
        self.assertFalse(model.layers[0].self_attn.q_proj.adapters["T"].training)
        left = out["T"]["logits"].detach()
        with torch.no_grad():
            torch.testing.assert_close(left, model(batch)["T"]["logits"], rtol=0, atol=0)

    def test_encoder_mask_short_stream_skip_and_wide_vision(self):
        enc = TemporalEncoder(709, 192).eval()
        x = torch.randn(3, 101, 709)
        lengths = torch.tensor([101, 1, 0])
        y = enc(x, lengths)
        self.assertEqual(tuple(y.shape), (3, 4, 192))
        self.assertEqual(y[2].count_nonzero(), 0)
        x[1:, 1:] = torch.nan
        torch.testing.assert_close(y, enc(x, lengths))
        for p in enc.parameters():
            p.data.zero_()
        enc.skip.weight.data[0, -1] = 1
        x[0, :, -1] = 3.
        self.assertTrue(torch.allclose(enc(x, lengths)[0, :, 0], torch.full((4,), 3.)))


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_table()
        cls.calibration_rows = []
        original = readout._fit_preprocessing
        def track(rows, z):
            cls.calibration_rows.append(z.copy())
            return original(rows, z)
        with patch.object(readout, "_fit_preprocessing", side_effect=track):
            cls.fit = readout.fit_readout(cls.table, "mosi")

    def test_preprocessing_is_crossfit_before_refit(self):
        t, f = self.table, self.fit
        for k in range(5):
            np.testing.assert_array_equal(self.calibration_rows[k], t["z"][t["fold"] != k])
        np.testing.assert_array_equal(self.calibration_rows[5], t["z"])
        self.assertEqual(len(self.calibration_rows), 6)
        self.assertEqual(f["ridge_grid"], [.03, .1, .3, 1., 3.])
        self.assertEqual(f["alpha_grid"], [0., .25, .5, 1.])
        self.assertTrue(all(.5 <= x <= 3 for x in f["preprocessing"]["temperatures"]))
        self.assertTrue(0 <= f["preprocessing"]["kappa"] <= 1)
        self.assertEqual(len(f["router_features"]["R_C"]), 15+4)
        self.assertEqual(len(f["router_features"]["R_U"]), 8+4)
        self.assertEqual(len(f["router_features"]["R_CU"]), 15+8+4)
        for name in readout.ROUTERS:
            self.assertEqual(np.asarray(f["cv"][name]["native_mae"]).shape, (5, 4))
        i, j, _ = readout._tune(np.ones((40, 5, 4)), np.arange(40)//2)
        self.assertEqual((i, j), (4, 0))
        folds = t["fold"].copy()
        folds[1] = (folds[0]+1) % 5
        with self.assertRaisesRegex(ValueError, "crosses"):
            readout.fit_readout(dict(t, fold=folds), "mosi")

    def test_controls_alias_and_deploy_label_independence(self):
        t = self.table
        unlabeled = {k: v for k, v in t.items() if k not in ("z", "fold", "ids")}
        pred, weights = readout.predict_readout(self.fit, unlabeled)
        alt, _ = readout.predict_readout(self.fit, dict(t, z=np.full(len(t["ids"]), np.nan),
                                                        hidden=np.ones((1, 1))), method="R_CU")
        np.testing.assert_array_equal(pred["R_CU"], alt["R_CU"])
        p = t["presence"]
        feasible = np.column_stack((np.ones(len(p), bool), p, p.all(axis=1)))
        for w in weights.values():
            np.testing.assert_allclose(w.sum(axis=1), 1)
            self.assertFalse(w[~feasible].any())
            self.assertTrue((w >= 0).all())
        rows, report = readout.evaluate_valid(self.fit, [t]*3, "mosi")
        first = rows["1111"]
        donors = first["gate_donors"]
        self.assertEqual(donors.shape, (20, len(p)))
        for draw in donors:
            self.assertTrue((draw != np.arange(len(p))).all())
            np.testing.assert_array_equal(p[draw], p)
        scores = np.column_stack([pred[r] for r in ROLES])
        np.testing.assert_allclose(abs(first["Oracle_4_hard"]-t["z"]),
                                   abs(scores-t["z"][:, None]).min(axis=1))
        np.testing.assert_array_equal(first["Oracle_4_segment"], np.clip(t["z"], scores.min(1), scores.max(1)))
        self.assertAlmostEqual(report["methods"]["R_CU"]["native_mae"], 3 * abs(pred["R_CU"]-t["z"]).mean())
        self.assertIn("R_CU over Static_Simplex", report["comparisons"])


class RunnerTests(unittest.TestCase):
    def test_synthetic_fits_through_summary_and_live_trace(self):
        """Run real scheduling, receipt I/O and inference against local tiny fixtures."""
        class Frames(list):
            @property
            def index(self):
                return np.array([[0, 0, len(x)] for x in self])

        def source(split, count):
            rows = [clip(i, i % 8 + 1) for i in range(count)]
            return SimpleNamespace(ids=[f"{split}{i//2}$_${i%2}" for i in range(count)],
                                   raw_text=[r["raw_text"] for r in rows], view="G", split=split,
                                   labels=np.array([r["labels"].item() for r in rows]),
                                   quality=np.stack([r["quality"].numpy() for r in rows]),
                                   sequences={m: Frames(r[m].numpy() for r in rows) for m in ("audio", "vision")})

        parts = dict(train=source("train", 40), valid=source("valid", 8))
        opened, fits = [], []
        def open_split(ds, split, view="G"):
            self.assertEqual(ds, "mosi")
            opened.append((split, view))
            return parts[split]

        def finish(model, fit_loader, stop_loader, **kwargs):
            identity = kwargs["identity"]
            fits.append((identity["kind"], identity["index"]))
            self.assertEqual(fit_loader.dataset.prepared.split, "train")
            self.assertEqual(stop_loader is not None, identity["kind"] == "pilot")
            if identity["kind"] == "pilot":
                self.assertFalse(set(fit_loader.dataset.indices) & set(stop_loader.dataset.indices))
            else:
                self.assertEqual(kwargs["clocks"], (1, 2))
            model.freeze_text()
            return {"k_t": 1, "k_m": 2}

        def one_timing(fn, device, **kwargs):
            with torch.inference_mode():
                self.assertTrue(np.isfinite(fn()).all())
            return {"mean_ms": 1., "median_ms": 1.}

        def small_reference(*args):
            cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, bos_token_id=1,
                              max_position_embeddings=256)
            cfg._attn_implementation = "eager"
            return Qwen2Model(cfg)

        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d, (
            patch.object(runner, "OUT", Path(d))
        ), patch.object(runner, "prepared", side_effect=open_split), patch.object(
            runner, "load_tokenizer", return_value=Tokenizer()
        ), patch.object(training, "fit_model", side_effect=finish), patch(
            "comor_v2.stage3_v3.model.build_model", side_effect=lambda ds, dev: tiny(28)
        ), patch("comor_v2.stage2.experts.stream_backbone", side_effect=small_reference), patch(
            "comor_v2.stage3.analysis._time_live", side_effect=one_timing
        ), patch("comor_v2.stage2.profile.timed", side_effect=one_timing), patch(
            "torch.cuda.get_device_name", return_value="RTX 3090 (synthetic)"
        ), patch("torch.cuda.max_memory_reserved", return_value=0), patch("builtins.print"):
            runner.run_worker(["mosi"], device)
            runner.run_worker(["mosi"], device)
            self.assertEqual(len(fits), 13)
            self.assertEqual(len(set(fits)), 13)
            self.assertTrue(all(split in ("train", "valid") for split, _ in opened))
            summary = protocol.read_json(Path(d)/"summary_valid.json")["datasets"]["mosi"]
            self.assertIn("R_CU", summary["validation"]["methods"])
            latency = summary["latency"]
            for n in ("1", "4"):
                self.assertEqual(latency["candidate"][n]["block_calls"], [1]*28)
                self.assertEqual(latency["reference"][n]["forwards_per_batch"], 2)
                self.assertEqual(latency["candidate"][n]["ids"], latency["reference"][n]["ids"])
            self.assertFalse(latency["meets_budget"])

    def test_protocol_isolation_dag_and_lockf(self):
        with patch("comor_v2.stage3_v3._prepared", side_effect=AssertionError("source opened")):
            with self.assertRaises(ValueError):
                prepared("mosi", "test")
        tasks = runner.plan_tasks(["mosi"])
        self.assertEqual(len([k for k in tasks if k.count("/") == 2]), 13)
        self.assertEqual(set(tasks["mosi/readout"]), {f"mosi/oof/{i}" for i in range(5)})
        self.assertEqual(tasks["mosi/oof/3"], ("mosi/pilot/3",))
        self.assertEqual(len(tasks["mosi/deploy/1111"]), 5)
        self.assertEqual(len(tasks["mosi/valid"]), 4)
        self.assertFalse(runner.eligible("mosi/profile", "RTX 4090"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "worker.lock"
            process = multiprocessing.get_context("fork")
            with runner.claim(path) as owner:
                self.assertTrue(owner)
                recv, send = process.Pipe(duplex=False)
                proc = process.Process(target=child_claim, args=(path, send))
                proc.start()
                send.close()
                try:
                    self.assertTrue(recv.poll(10))
                    self.assertFalse(recv.recv())
                finally:
                    proc.join(timeout=5)
                    recv.close()
                self.assertEqual(proc.exitcode, 0)
            with runner.claim(path) as owner:
                self.assertTrue(owner)

    def test_atomic_summary_and_protocol_collision(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner, "OUT", Path(d)):
            runner.register_protocol()
            runner.register_protocol()
            for ds in ("mosi", "sims"):
                protocol.atomic_json(runner._marker(ds + "/valid"),
                                     {"methods": {"R_CU": {"native_mae": .41}}})
                runner.publish_summary()
            self.assertEqual(set(protocol.read_json(Path(d)/"summary_valid.json")["datasets"]), {"mosi", "sims"})
            self.assertIn("sims | R_CU | 0.41000", (Path(d)/"summary_valid.md").read_text())
            protocol.atomic_json(Path(d)/"protocol.json", {"schema": "different"})
            with self.assertRaises(RuntimeError):
                runner.register_protocol()


class ToyFit(torch.nn.Module):
    """Cheap differentiable endpoints for testing real reduction, rewind and recovery."""
    def __init__(self):
        super().__init__()
        self.text = torch.nn.Linear(1, 33)
        self.multi = torch.nn.Linear(1, 99)
        self.frozen = False

    def named_fit_parameters(self):
        for n, p in self.named_parameters():
            yield ("T" if n.startswith("text") else "M"), "main", p.ndim > 1, n, p

    def freeze_text(self):
        self.frozen = True
        self.text.requires_grad_(False).eval()

    def forward(self, b, ssd_actions=None):
        x = b["audio"][:, 0, :1]
        h = torch.cat((self.text(x)[:, None], self.multi(x).reshape(-1, 3, 33)), dim=1)
        out = {r: dict(score=h[:, i, 0], logits=h[:, i, 1:32], polarity=h[:, i, 32])
               for i, r in enumerate(ROLES)}
        return dict(out, presence=effective_presence(b, ssd_actions))


class TrainingTests(unittest.TestCase):
    def test_two_clock_rewind_recovery_and_no_phase_two_text_loss(self):
        rows = [clip(i, i+1) for i in range(9)]
        def loader(seed, shuffle=False):
            return DataLoader(rows, batch_size=4, collate_fn=collate, shuffle=shuffle,
                              generator=torch.Generator().manual_seed(seed))
        def model():
            torch.manual_seed(87)
            return ToyFit()
        # A deterministic validation minimum at joint epoch 2 and frozen epoch 4.
        counters = {"T": 0, "M": 0}
        def stop_score(m, iterator, ds, role):
            counters[role] += 1
            return float(abs(counters[role] - 2))
        args = dict(ds="mosi", seed=323, identity={"dataset": "mosi"})
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            selected = model()
            with patch.object(training, "_inner_error", side_effect=stop_score):
                report = training.fit_model(selected, loader(2, True), loader(3), clocks=None,
                                            directory=d/"pilot", **args)
            self.assertEqual((report["k_t"], report["k_m"]), (2, 4))
            def refit(m, path):
                return training.fit_model(m, loader(2, True), None, clocks=(2, 4), directory=path, **args)
            fixed = model()
            refit(fixed, d/"fixed")
            for a, b in zip(selected.parameters(), fixed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            original = training._window
            steps = []
            def interrupt(*a, **kwargs):
                steps.append(a[-1])
                if len(steps) == 3:
                    raise InterruptedError("preempt")
                return original(*a, **kwargs)
            with patch.object(training, "_window", side_effect=interrupt), self.assertRaises(InterruptedError):
                refit(model(), d/"interrupt")
            self.assertEqual(steps, [True, True, False])
            resumed = model()
            with patch.object(training, "_endpoint_terms", wraps=training._endpoint_terms) as terms:
                resumed_report = refit(resumed, d/"interrupt")
            self.assertTrue(resumed.frozen)
            self.assertTrue(all(not p.requires_grad for p in resumed.text.parameters()))
            self.assertTrue(terms.called)
            self.assertEqual(resumed_report["history"][-1]["optimizer_steps"], {"T": 2, "M": 4})
            for a, b in zip(resumed.parameters(), fixed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            out = training.predict_rows(resumed, loader(5))
            self.assertEqual(out["ids"].tolist(), [r["id"] for r in rows])
            self.assertEqual(out["logits_TAV"].shape, (9, 31))
            with self.assertRaisesRegex(ValueError, "different fit"):
                training.fit_model(model(), loader(2, True), None, clocks=(2, 4), directory=d/"interrupt",
                                   ds="mosi", seed=1, identity=args["identity"])


if __name__ == "__main__":
    unittest.main()
