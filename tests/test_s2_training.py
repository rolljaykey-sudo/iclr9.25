"""CPU-only Round 11 regressions with random weights, generated labels and fake frame streams."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model

from comor_v2.model import LoRALinear
from comor_v2.oof_probe import CoalitionProbe
from comor_v2.stage15_model import Stage15Model
from comor_v2.stage2 import experts
from comor_v2.stage2.data import CACHE_SCHEMA, collate_batch
from comor_v2.stage2.profile import LiveProbe, probe_modalities, text_peer


@contextmanager
def temporary_project():
    with TemporaryDirectory(dir="/tmp") as name, patch("comor_v2.runtime.PROJECT", Path(name)):
        yield Path(name)


def tiny_decoder():
    conf = Qwen2Config(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                       num_hidden_layers=2, vocab_size=50, max_position_embeddings=32,
                       bos_token_id=1, eos_token_id=2)
    conf._attn_implementation = "eager"
    return Qwen2Model(conf)


class Scalar(nn.Module):
    def __init__(self, role):
        super().__init__()
        self.variant = role
        self.weight = nn.Parameter(torch.tensor(.13))
        self.seen = []

    def forward(self, batch, gate_override=None):
        self.seen.append(None if gate_override is None else gate_override.clone())
        pred = batch["x"] * self.weight
        return {"z_hat": pred, "polarity": pred}


def batch(ix):
    i = torch.as_tensor(ix)
    return {"id": [str(x) for x in ix], "labels": ((i % 5) - 2).float(), "x": torch.cos(i.float())}


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_streams_decoder_only_and_materializes_rotary(self):
        original = tiny_decoder()
        with TemporaryDirectory() as path:
            directory = Path(path)
            original.config.max_position_embeddings = 4096
            original.config.save_pretrained(directory)
            state = {"model." + name: p.to(torch.bfloat16) for name, p in original.state_dict().items()}
            # An intentionally absent LM-head shard proves the loader requests only decoder shards.
            save_file(state, str(directory / "decoder.safetensors"))
            weights = {k: "decoder.safetensors" for k in state}
            weights["lm_head.weight"] = "unused.safetensors"
            (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
            with patch.object(experts, "STREAM_BLOCK_BYTES", 256):
                actual = experts.stream_backbone(directory, torch.device("cpu")).eval()
        self.assertEqual(actual.config.max_position_embeddings, 4096)
        self.assertEqual(actual.layers[0].self_attn.rotary_emb.max_seq_len_cached, 256)
        expected = original.to(torch.bfloat16).eval()
        for name, param in actual.named_parameters():
            torch.testing.assert_close(param, expected.get_parameter(name))
            self.assertFalse(param.requires_grad)
        ids = torch.tensor([[1, 4, 10], [1, 5, 10]])
        with torch.inference_mode():
            torch.testing.assert_close(actual(ids, use_cache=False).last_hidden_state,
                                       expected(ids, use_cache=False).last_hidden_state)

    def test_lora_and_shared_storage_are_role_specific(self):
        model = Stage15Model(tiny_decoder(), 5, 6, variant="G").eval()
        peer = text_peer(model)
        self.assertEqual(peer.variant, "T")
        self.assertFalse(hasattr(peer, "vision_encoder"))
        for name, p in model.backbone.named_parameters():
            q = peer.backbone.get_parameter(name)
            self.assertEqual(p.data_ptr() == q.data_ptr(), not p.requires_grad)
        for layer in model.backbone.layers:
            for module in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                self.assertIsInstance(module, LoRALinear)
                self.assertEqual((module.lora_A.shape[0], module.scaling, module.dropout.p), (8, 2., .05))
        self.assertNotEqual(model.readout[-1].weight.data_ptr(), peer.readout[-1].weight.data_ptr())

    def test_sparse_sign_and_partial_window_match_effective_batch_gradient(self):
        chunks = [list(range(i, min(i + 4, 35))) for i in range(0, 35, 4)]
        a, b = Scalar("T"), Scalar("T")
        with temporary_project() as out:
            kw = dict(fixed=1, seed=13, scale=3., profile="mosi", device=torch.device("cpu"),
                      out=out, identity={"which": "test"})
            run = experts.train(a, list(map(batch, chunks)), **kw)
            with patch.object(experts, "CONFIG", replace(experts.CONFIG, accumulation=1)):
                same = experts.train(b, [batch(list(range(32))), batch(list(range(32, 35)))], **kw)
        torch.testing.assert_close(a.weight, b.weight, atol=1e-7, rtol=0.)
        self.assertEqual((run["scheduler_horizon_steps"], same["scheduler_horizon_steps"]), (16, 16))
        self.assertEqual(run["history"][0]["optimizer_steps"], 2)
        self.assertEqual(a.seen, [None] * 9)
        self.assertAlmostEqual(run["history"][0]["train_loss"], same["history"][0]["train_loss"], places=6)

    def test_preflight_records_worst_shapes_and_initialized_optimizer_window(self):
        sizes = {"audio": 9, "vision": 7}
        observed = []

        class WorstBatch(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(.03))

            def forward(self, b):
                observed.append((tuple(b["token_ids"].shape), b["audio"].shape[1],
                                 b["vision"].shape[1], bool(b["presence"].all())))
                pred = b["audio"][:, 0, 0] * self.weight
                return {"z_hat": pred, "polarity": pred}

        tokens = SimpleNamespace(bos=1, fixed_ids={k: torch.tensor([2]) for k in
                                 ("wrapper_before_ids", "wrapper_after_ids", "prompt_ids")})
        sequences = {m: SimpleNamespace(index=np.array([[0, 0, size]])) for m, size in sizes.items()}
        inputs = SimpleNamespace(tokenize=tokens, source=SimpleNamespace(sequences=sequences))
        with temporary_project() as out, ExitStack() as stack:
            for attr, value in {"require_device": torch.device("cpu"), "measure_reader": {},
                                "ExpertInput": inputs, "make_model": WorstBatch()}.items():
                stack.enter_context(patch.object(experts, attr, return_value=value))
            stack.enter_context(patch.dict(experts.AV_CAPACITY, {"mosei": (9, 7)}))
            for attr, value in {"reset_peak_memory_stats": None, "synchronize": None,
                                "max_memory_reserved": 1200, "max_memory_allocated": 900,
                                "get_device_name": "synthetic", "get_device_properties":
                                SimpleNamespace(total_memory=24 * 2**30)}.items():
                stack.enter_context(patch.object(torch.cuda, attr, return_value=value))
            experts.preflight_task(out, "mosei", out)
            report = json.loads((out / "preflight.json").read_text())
        self.assertEqual((report["optimizer_steps"], report["steady_state_accumulation"]), (2, 8))
        self.assertEqual(observed, [((4, 128), 9, 7, True)] * 9)
        self.assertEqual(report["peak_reserved_bytes"], 1200)
        self.assertTrue(report["pass"])

    def test_restores_earliest_best_and_forces_actions_only_during_g_training(self):
        model = Scalar("G")
        snapshots = []
        def validation(m, stream, device, ids):
            snapshots.append(float(m.weight.detach()))
            return np.array([1., 1., 1.], dtype=np.float32)
        with temporary_project() as out, patch.object(experts, "predict_stream", validation):
            run = experts.train(model, [batch(range(32))], profile="mosi", scale=3., seed=1111,
                                device=torch.device("cpu"), out=out, identity={},
                                selection=(None, ["a", "b", "c"], [0., 0., 0.]))
            self.assertEqual((run["best_epoch"], len(run["history"])), (1, 3))
            self.assertEqual(float(model.weight), snapshots[0])
            self.assertNotEqual(snapshots[0], snapshots[2])
            self.assertTrue(all(x.shape == (32, 2) for x in model.seen))
            self.assertTrue(any(x.isnan().any() and (~x.isnan()).any() for x in model.seen))

    def test_grouped_oof_files_and_role_median_full_train_deployment(self):
        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, **kwargs):
                return [1, 2]

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[int(t) + 3] for t in texts]}

        def build(ds, role, seed, device):
            torch.manual_seed(seed)
            return Stage15Model(tiny_decoder(), 5, 6, variant=role)

        with temporary_project() as temp, \
                patch.object(experts, "require_device", return_value=torch.device("cpu")), \
                patch.object(experts, "make_model", side_effect=build), \
                patch.object(experts.AutoTokenizer, "from_pretrained", return_value=Tokenizer()), \
                patch.object(experts.Qwen2Config, "from_pretrained", return_value=SimpleNamespace(bos_token_id=1)):
            root = Path(temp)
            prep = root / "mosei" / "prepare"
            for split, n in (("train", 18), ("test", 3)):
                part = prep / split
                part.mkdir(parents=True)
                ids = [f"{split}{i//2}$_${i}" for i in range(n)]
                (part / "ids.json").write_text(json.dumps(ids))
                (part / "transcripts.json").write_text(json.dumps(list(map(str, range(n)))))
                if split == "train":
                    np.save(part / "M.npy", np.linspace(-3, 3, n, dtype=np.float32))
            (prep / "manifest.json").write_text(json.dumps({"schema": CACHE_SCHEMA, "splits": {"train": {"rows": 18}, "test": {"rows": 3}}}))
            seen = []
            for k, best in enumerate((2, 4, 3)):
                out = root / "mosei" / "oof" / "T" / str(k)
                out.mkdir(parents=True)
                scores = ({"selection_mae": abs(epoch - best)} for epoch in range(1, 9))
                with patch.object(experts, "metrics", side_effect=scores):
                    experts.oof_task(root, "mosei", "T", k, out)
                run = json.loads((out / "run.json").read_text())
                self.assertEqual(run["best_epoch"], best)
                self.assertFalse((out / "statistics.pt").exists())
                groups = [{sid.split("$_$")[0] for sid in run["sample_roles"][role]}
                          for role in ("fit", "early_stop", "outer_held")]
                self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
                with np.load(out / "held.npz", allow_pickle=False) as held:
                    seen.extend(held["ids"])
                    self.assertTrue(np.isfinite(held["scores"]).all())
            self.assertEqual(len(set(seen)), 18)
            self.assertEqual(len(seen), 18)
            dest = root / "mosei" / "deploy" / "T" / "2222"
            dest.mkdir(parents=True)
            experts.deploy_task(root, "mosei", "T", 2222, dest)
            deploy = json.loads((dest / "run.json").read_text())
            self.assertEqual(deploy["best_epoch"], 3)
            self.assertEqual(deploy["identity"]["fold_best_epochs"], [2, 4, 3])
            predictor = experts.Predictor(root, "mosei", "T", 2222, "test")
            values = predictor.predict([2, 0])
            self.assertEqual(values.shape, (2,))
            self.assertTrue(np.isfinite(values).all())

    def test_joint_raw_donors_retain_text_and_recompute_variable_lengths(self):
        vectors = {m: [np.full((n, 2), i + 1, np.float32) for i, n in enumerate(ls)]
                   for m, ls in (("audio", [1, 4, 2]), ("vision", [5, 0, 3]))}
        src = SimpleNamespace(ids=["a", "b", "c"], view="G", raw_text=["alpha", "beta", "gamma"],
                              sequences=vectors, quality=np.array([[1., .9], [.4, 0], [.8, .7]], np.float32))
        stats = {m: dict(mean=np.ones(2, np.float32), std=np.full(2, 2., np.float32)) for m in vectors}
        swapped = experts.ExpertRows(src, stats, [0, 2], [1, 0], False)
        result = collate_batch([swapped[i] for i in range(2)])
        self.assertEqual(result["id"], ["a", "c"])
        self.assertEqual(result["raw_text"], ["alpha", "gamma"])
        self.assertEqual(result["audio_lengths"].tolist(), [4, 1])
        self.assertEqual(result["vision_lengths"].tolist(), [0, 5])
        self.assertEqual(result["presence"].tolist(), [[True, False], [True, True]])
        torch.testing.assert_close(result["audio"][0], torch.full((4, 2), .5))
        np.testing.assert_array_equal(result["quality"].numpy(), src.quality[[1, 0]])

    def test_live_required_heads_equal_all_probe_outputs(self):
        complete = CoalitionProbe(SimpleNamespace(audio_dim=3, vision_dim=4)).eval()
        raw = {"presence": torch.ones(2, 2, dtype=torch.bool), "audio": torch.randn(2, 5, 3),
               "vision": torch.randn(2, 3, 4), "text": torch.randn(2, 7, 768),
               "text_mask": torch.ones(2, 7, dtype=torch.bool), "audio_lengths": torch.tensor([5, 2]),
               "vision_lengths": torch.tensor([3, 0])}
        with torch.inference_mode():
            _, logits = complete(raw)
            all_prob = logits.softmax(-1).numpy()
            for family, name in (("dual_7b", "U_four"), ("dual_7b", "E_score"),
                                 ("single_7b", "E_score"), ("dual_7b", "C_pred")):
                mods = probe_modalities(family, name)
                measured = LiveProbe(complete, mods)(raw)
                for j, m in enumerate(("text", "audio", "vision")):
                    if m in mods:
                        np.testing.assert_allclose(measured[:, j], all_prob[:, j])
                    else:
                        self.assertTrue(np.isnan(measured[:, j]).all())
        self.assertEqual(probe_modalities("dual_7b", "U_four"), ("vision",))
        self.assertEqual(probe_modalities("dual_7b", "S_static"), ())


if __name__ == "__main__":
    unittest.main()
