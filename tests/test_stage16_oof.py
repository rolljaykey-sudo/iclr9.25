"""Synthetic CPU checks for nested teacher selection, refits and ID-aligned merge."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from comor_v2 import stage16_oof as oof
from comor_v2.data import SPECS
from comor_v2.oof_probe import grouped_folds
from comor_v2.runtime import PROJECT
from comor_v2.stage15_run import make_recipe


class TinyText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(.1))

    def forward(self, batch):
        z = self.bias.expand_as(batch["labels"])
        return {"z_hat": z, "polarity": z}


class NestedOOFTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT / "outputs_stage16"
        parent.mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.ids = [f"v{i}$_$c{j}" for i in range(10) for j in range(2)]
        self.folds = torch.from_numpy(grouped_folds(self.ids))

    def test_nested_role_rotation_source_isolation_and_different_seeds(self):
        for k in range(5):
            inner, _, vinner = oof._roles(self.ids, self.folds, "inner", k)
            refit, _, vrefit = oof._roles(self.ids, self.folds, "T2", k)
            self.assertEqual(set(self.folds[inner["early_stop"]].tolist()), {(k+1)%5})
            self.assertEqual(set(self.folds[inner["fit"]].tolist()), set(range(5)) - {k, (k+1)%5})
            self.assertEqual(set(refit["fit"]), set(inner["fit"]+inner["early_stop"]))
            self.assertFalse(set(vinner["fit"]) & set(vinner["early_stop"]))
            self.assertFalse(set(vrefit["fit"]) & set(vrefit["outer_held"]))
        corrupt = self.folds.clone()
        corrupt[0] = (int(corrupt[0]) + 1) % 5
        with self.assertRaisesRegex(ValueError, "video leakage"):
            oof._roles(self.ids, corrupt, "inner", int(self.folds[0]))

    def test_checkpoint_earliest_tie_and_refit_scheduler_horizon(self):
        model = TinyText()
        recipe = make_recipe("lora_full", "scalar", main_lr=0., accumulation=2)
        stream = [{"id": ["a$_$x"], "labels": torch.tensor([.2])}]
        select = stream, ["a$_$x"], np.array([.2], np.float32)
        ckpt = self.root/"inner.pt"
        epoch, mae, hist, horizon = oof._fit(model, stream, select, recipe=recipe, dataset="mosi",
                                             scale=3., fixed=None, checkpoint=ckpt, identity={"fit": "inner"})
        self.assertEqual((epoch, len(hist), horizon), (1, 6, 20))
        self.assertAlmostEqual(mae, .1)
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        self.assertEqual(saved["epoch"], 1)
        outer = TinyText()
        fixed_ckpt = self.root/"refit.pt"
        epoch, mae, hist, horizon = oof._fit(outer, stream, None, recipe=recipe, dataset="mosi", scale=3.,
                                             fixed=3, checkpoint=fixed_ckpt, identity={"fit": "outer"})
        self.assertEqual((epoch, mae, len(hist), horizon), (3, None, 3, 20))
        self.assertTrue(torch.equal(outer.bias, torch.load(fixed_ckpt, weights_only=True)["state"]["bias"]))

    def test_merge_requires_authentic_G_labels_and_distinct_reset_experts(self):
        ids, folds = self.ids, self.folds
        n = len(ids)
        labels = np.linspace(-3., 3., n, dtype=np.float32)
        raw = {m: [np.array([[i]], np.float32) for i in range(n)] for m in ("audio", "vision")}
        split = SimpleNamespace(ids=ids, labels=labels, sequences=raw, quality=np.ones((n,2), np.float32))
        mask = torch.ones(n, 2, dtype=torch.bool)
        cache = {"config": {"probe":{"seed":2026}}, "splits":{"train":{"ids":ids, "fold":folds,
                 "presence":mask, "probabilities":torch.full((n,3,7), 1/7)}}}
        recipe = make_recipe("lora_full", "scalar")
        sources = {"probe_sha256":"fixture", "input_sha256":"fixture"}
        ctx = SimpleNamespace(dataset="mosi", spec=SPECS["mosi"], splits={"train":split}, cache=cache)
        seeds = []
        def make_model(recipe, seed, variant):
            self.assertEqual(variant, "T")
            seeds.append(seed)
            return TinyText()
        ctx.make_model = make_model
        def loader(split, recipe, seed, *, indices, statistics, shuffle=False):
            self.assertEqual(split, "train")
            batch = {"id":[ids[i] for i in indices], "labels":torch.tensor(labels[indices])}
            return [batch]
        ctx.loader = loader
        G = {"teacher_variant":"G", "ids":ids, "scale":3., "dataset":"mosi", "fold":folds, "presence":mask,
             "labels":torch.from_numpy(labels.copy()), "natural":torch.from_numpy(labels.copy()), "payload_sha256":"fake"}
        def context(dataset, labels, device=None):
            self.assertEqual(tuple(labels), ("train",))
            return ctx
        def mock_fit(model, train, selection, *, recipe, dataset, scale, fixed, checkpoint, identity):
            if selection is None:
                self.assertEqual(fixed, 2)
                self.assertEqual(set(train[0]["id"]), set(identity["sample_roles"]["fit"]))
            else:
                self.assertIsNone(fixed)
                self.assertEqual(list(selection[1]), identity["sample_roles"]["early_stop"])
            checkpoint.write_bytes(str(identity["model_seed"]).encode())
            return 2, (None if selection is None else .5), [{}, {}], 20
        with patch.object(oof,"Context",side_effect=context), patch.object(oof,"_upstream",return_value=sources), \
             patch.object(oof,"locked_recipe",return_value={"recipe":recipe}), \
             patch.object(oof,"load_utility",return_value=G), patch.object(oof,"_fit",side_effect=mock_fit):
            for k in range(5):
                for role in ("inner", "T1", "T2"):
                    oof.oof_task(self.root, "mosi", role, k)
            self.assertEqual(seeds, [s for k in range(5) for s in (2026+k, 2026+k, 12026+k)])
            paths = oof.merge_task(self.root,"mosi")
            table = torch.load(paths[0], weights_only=True)
            self.assertTrue(torch.equal(table["z"], torch.tensor(labels, dtype=torch.float64)/3))
            self.assertTrue(torch.equal(table["z"], table["G"]))
            self.assertTrue(torch.equal(table["fold"], folds))
            self.assertEqual(table["ids"], ids)
            self.assertEqual(table["T1"].shape, (n,))
            self.assertTrue(torch.equal(table["T2"], table["T1"]))
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertEqual(json.loads(paths[2].read_text())["fold"], folds.tolist())
            G["labels"][0] += 1
            with self.assertRaisesRegex(ValueError, "G teacher"):
                oof.merge_task(self.root,"mosi")


if __name__ == "__main__":
    unittest.main()
