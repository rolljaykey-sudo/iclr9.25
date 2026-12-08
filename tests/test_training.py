"""Integration tests for the selection boundary, real gradient updates and report exports."""
import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2ForCausalLM

from comor_v2.data import fit_statistics, load_splits, sha256_file
from comor_v2.oof_probe import CACHE_VERSION, SUBSETS, ProbeConfig, _code_identity, _digest
from comor_v2.pipeline import prepare, release_test_labels, run
from comor_v2.runtime import PROJECT, fingerprint
from comor_v2.trainer import (TrainConfig, build_loaders, denominators, parameter_groups,
                              restore_checkpoint, sample_presence, seed_all, task_loss)
from test_model import student, tiny_backbone
from test_probe import fixture


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [7, 8]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[9, 10 + len(t)] for t in texts]}


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_subset_frequencies_and_native_missingness(self):
        p = torch.ones(100000, 2, dtype=torch.bool)
        mask = sample_presence(p, torch.Generator().manual_seed(17))
        counts = torch.bincount(mask[:, 0].int() + 2 * mask[:, 1].int()) / len(mask)
        torch.testing.assert_close(counts, torch.tensor([.1, .1, .1, .7]), atol=.005, rtol=0)
        p[::2, 1] = False
        self.assertTrue(torch.equal(sample_presence(p, torch.Generator().manual_seed(17)), mask & p))

    def test_offline_production_loader_with_bfloat16_tiny_qwen(self):
        # Exercise the real HF base-model loader, tokenizer, hashes and data preparation.
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            root = Path(temp)
            base = root / "tiny-qwen"
            source = Qwen2ForCausalLM(tiny_backbone().config)
            source.save_pretrained(base, safe_serialization=True)
            tokenizer = Tokenizer(WordLevel({"[UNK]":0, "[BOS]":1, "[EOS]":2}, unk_token="[UNK]"))
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]",
                                    eos_token="[EOS]", pad_token="[EOS]").save_pretrained(base)
            path = root / "fixture.pkl"
            parts = {s: dict(fixture(s, n=4)) for s in ("train", "valid", "test")}
            with path.open("wb") as stream:
                pickle.dump(parts, stream)
            splits = load_splits("mosi", path, label_splits=("train","valid"))
            meta = {"probe":vars(ProbeConfig()), "dataset":"mosi", "version":CACHE_VERSION,
                    "source_sha256":_code_identity(), "subsets":list(SUBSETS)}
            cache = {"config":meta, "config_sha256":_digest(meta), "data_sha256":sha256_file(path),
                     "mask_audit":{s:x.audit for s,x in splits.items()},
                     "statistics":fit_statistics(splits["train"], range(4)), "splits":{}}
            for s, part in splits.items():
                rows = {"ids":part.ids, "probabilities":torch.rand(4,3,7).softmax(-1)}
                if s == "train":
                    rows.update(utility_target=torch.rand(4,2), utility_weight=torch.ones(4,2))
                cache["splits"][s] = rows
            cache["payload_sha256"] = _digest(cache)
            cached_path = root / "mock-probe.pt"
            torch.save(cache, cached_path)
            args = SimpleNamespace(dataset="mosi", data=path, cache=cached_path, backbone=base,
                                   output_dir=root, backbone_mode="lora", variant="C",
                                   seed=1111, lora_layers=None)
            with patch("comor_v2.pipeline.require_gpu", return_value=torch.device("cpu")):
                model, train, loaders, *_ = prepare(args, TrainConfig(microbatch=3))
            self.assertFalse(hasattr(model.backbone, "lm_head"))
            torch.testing.assert_close(model.backbone.layers[0].self_attn.o_proj.weight,
                                       source.model.layers[0].self_attn.o_proj.weight.bfloat16(),
                                       rtol=0, atol=0)
            self.assertNotIn("labels", next(iter(loaders["test"])))
            batch = next(iter(train))
            prediction = model(batch)["z_hat"]
            self.assertEqual(prediction.dtype, torch.float32)
            prediction.sum().backward()
            for name, p in model.named_parameters():
                if name.endswith(".lora_B") or name == "null_anchors" or name == "router.2.weight":
                    self.assertEqual(p.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, name)

    def test_accumulation_respects_zero_labels_and_missing_gates(self):
        batch = {"labels": torch.tensor([0., -.1, .75]),
                 "utility_target": torch.tensor([[.5,.5],[.2,.6],[.3,.9]]),
                 "utility_weight": torch.tensor([[1.,1.],[0.,0.],[.2,.8]])}
        mask = torch.tensor([[0,0],[1,0],[0,1]], dtype=torch.bool)
        out = {"z_hat": torch.tensor([0., .1, .3]), "polarity": torch.tensor([-.2,.3,.5]),
               "gate_logits": torch.tensor([[4.,5.],[6.,7.],[8.,9.]])}
        totals = denominators([batch], [mask], "mosi", "C")
        expected = task_loss(out, batch, mask, "mosi", 3., "C", totals)
        losses = []
        for sl in (slice(0,2),slice(2,3)):
            o = {k: v[sl] for k,v in out.items()}
            b = {k: v[sl] for k,v in batch.items()}
            losses.append(task_loss(o, b, mask[sl], "mosi", 3., "C", totals))
        torch.testing.assert_close(sum(losses), expected)
        zero = torch.zeros_like(mask)
        self.assertTrue(torch.isfinite(task_loss(out, batch, zero, "mosi", 3., "C",
                                               denominators([batch], [zero], "mosi", "C"))))

    def test_tiny_pipeline_selects_before_test_release_and_restores_all_updates(self):
        seed_all(1111)
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            tmp = Path(temp)
            path = tmp / "data.pkl"
            parts = {s: dict(fixture(s, n=4)) for s in ("train", "valid", "test")}
            with path.open("wb") as stream:
                pickle.dump(parts, stream)
            cfg = TrainConfig(epochs=4, patience=1, microbatch=2, accumulation=2)
            splits = load_splits("mosi", path, label_splits=("train","valid"))
            cache = {"statistics": fit_statistics(splits["train"], range(4)), "splits": {}}
            for s, part in splits.items():
                rows = {"ids": part.ids, "probabilities": torch.rand(4,3,7).softmax(-1)}
                if s == "train":
                    rows.update(utility_target=torch.rand(4,2), utility_weight=torch.ones(4,2))
                cache["splits"][s] = rows
            train, loaders = build_loaders(splits, cache, TinyTokenizer(), 1, "mosi", cfg,
                                           torch.device("cpu"), 1111)
            self.assertNotIn("labels", next(iter(loaders["test"])))
            self.assertEqual(next(iter(loaders["valid"]))["prompt_ids"][-1].item(), 2)
            model = student("C", fp32_qk=True)
            groups = parameter_groups(model, cfg)
            self.assertEqual([(g["name"],g["lr"],g["weight_decay"]) for g in groups],
                             [("lora",5e-5,.01),("main",3e-4,.01),("null",3e-5,0.)])
            params = [id(p) for g in groups for p in g["params"]]
            self.assertEqual(len(params), len(set(params)))
            self.assertEqual(set(params), {id(p) for p in model.parameters() if p.requires_grad})
            common = {"seed":1111, "protocol":"tiny-test"}
            identity = {"comparison_key":fingerprint(common),"variant":"C"}
            prepared = model, train, loaders, common, identity, {}, path
            args = SimpleNamespace(dataset="mosi", variant="C", backbone_mode="lora", seed=1111,
                                   output_dir=tmp, evaluate_only=False, epochs=cfg.epochs,
                                   patience=cfg.patience, microbatch=cfg.microbatch,
                                   accumulation=cfg.accumulation, max_text_tokens=cfg.max_text_tokens)
            directory = tmp / "mosi/lora/C/seed_1111"
            mae = iter([.61004, .61003, .61003])
            def validate_epoch(m, loader, dataset, scale):
                self.assertIsNone(splits["test"].labels)
                self.assertIs(loader, loaders["valid"])
                return {"selection_mae":next(mae)}

            def selected_release(loader, source, scale):
                self.assertTrue((directory / "training.json").is_file())
                return release_test_labels(loader, source, scale)

            with patch("comor_v2.pipeline.prepare", return_value=prepared), \
                 patch("comor_v2.evaluation.validate", side_effect=validate_epoch), \
                 patch("comor_v2.pipeline.release_test_labels", side_effect=selected_release):
                run(args)
            result = json.loads((directory / "training.json").read_text())
            self.assertEqual((result["best_epoch"], result["epochs_run"]), (2,3))
            artifact = directory / "best_valid_mae.pt"
            saved = torch.load(artifact, map_location="cpu", weights_only=True)
            self.assertEqual(saved["state"].keys(), {n for n,p in model.named_parameters() if p.requires_grad})
            self.assertTrue(all(v.norm() > 0 for n,v in saved["state"].items() if n.endswith(".lora_B")))
            twin = student("C", fp32_qk=True)
            self.assertEqual(restore_checkpoint(twin, artifact, identity), (2, .61003))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                restore_checkpoint(twin, artifact, {"variant":"P"})
            model.eval()
            twin.eval()
            with torch.inference_mode():
                b = next(iter(loaders["test"]))
                self.assertLess((model(b)["z_hat"]-twin(b)["z_hat"]).abs().max().item(), 1e-6)
            for s in ("valid", "test"):
                with (directory / s / "normal_predictions.csv").open() as stream:
                    self.assertEqual([r["id"] for r in csv.DictReader(stream)], splits[s].ids)
                self.assertEqual(len(list((directory / s).glob("shuffle_*.csv"))), 20)
            self.assertTrue((directory / "evaluation.json").is_file())
            with self.assertRaisesRegex(RuntimeError, "before validation selection"):
                release_test_labels(loaders["test"], path, 3.)
