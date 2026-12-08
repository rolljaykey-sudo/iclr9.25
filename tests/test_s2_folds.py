"""Independent group-role and train-centred probe diagnostics with tiny fixtures."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from comor_v2.oof_probe import CoalitionProbe, grouped_folds
from comor_v2.stage2 import probe, protocol
from comor_v2.stage2.data import Prepared, PreparedDataset, collate_batch, fit_statistics, grouped_plan
from comor_v2.stage2.prepare import prepare_dataset
from test_s2_prepare import fixture


class FoldTests(unittest.TestCase):
    def test_group_disjoint_complete_roles(self):
        ids = [f"v{v:02d}$_${clip}" for v in range(28) for clip in range(v % 4 + 1)]
        groups = np.array([sid.split("$_$", 1)[0] for sid in ids])
        folds = grouped_folds(ids, 2026, 3)
        held = []
        for k, roles in enumerate(grouped_plan(ids)):
            train = groups[roles["refit"]]
            stop = groups[roles["early_stop"]]
            fit = groups[roles["fit"]]
            expected = np.random.default_rng(3026 + k).permutation(sorted(set(train)))
            self.assertEqual(set(stop), set(expected[:round(.1 * len(set(train)))]))
            self.assertFalse(set(fit) & set(stop))
            self.assertFalse(set(train) & set(groups[roles["outer_held"]]))
            np.testing.assert_array_equal(np.sort(np.r_[roles["fit"], roles["early_stop"]]), roles["refit"])
            np.testing.assert_array_equal(roles["outer_held"], np.flatnonzero(folds == k))
            held.extend(roles["outer_held"])
        np.testing.assert_array_equal(sorted(held), np.arange(len(ids)))

    def test_observed_training_center_and_missing_conventions(self):
        p = np.zeros((3, 3, 7))
        p[:, 0, 0] = 1
        p[2, 0] = [0.3, 0, 0, 0.3, 0, 0, 0.4]
        p[:, 1, 6] = 1
        p[0, 2, 6] = 1
        p[1, 2, 5] = 1
        p[2, 2] = np.nan
        rows = {"probabilities": p, "presence": np.array([[1, 1], [1, 1], [1, 0]], bool),
                "quality": np.array([[1, .8], [.7, .6], [.2, 0.]])}
        stats = probe.fit_feature_stats(rows)
        diag = probe.diagnostic_features(rows, stats)
        np.testing.assert_allclose(diag["r_V"], [1/6, -1/6, 0], atol=1e-10)
        np.testing.assert_allclose(diag["U_T"], [0, 0, .6])
        self.assertGreater(diag["C_AV"][0], diag["C_AV"][1])
        self.assertEqual(diag["C_AV"][2], 0)
        self.assertEqual(diag["mu"][2, 2], 0)
        np.testing.assert_array_equal(diag["Q_V"], rows["quality"][:, 1])

    def test_live_deploy_head_accepts_ragged_inference_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = fixture(root / "raw")
            prepare_dataset(root / "prepared", spec)
            part = Prepared(root / "prepared", "train", "probe")
            stats = fit_statistics(part, range(len(part.ids)))
            rows = PreparedDataset(part, stats, [0, 1], labels=False)
            model = CoalitionProbe(SimpleNamespace(**spec)).eval()
            feature_stats = {"scale": [.3, .2, .15], "mean": [0, 0, -.1], "d_scale": .1}
            torch.save(probe._checkpoint(model, stats, spec, 2026, feature_stats=feature_stats),
                       root / "deploy.pt")
            loaded, _, feature_stats = probe.load_deploy(root, spec, "cpu")
            batch = collate_batch([rows[0], rows[1]])
            values = probe.infer_batch(loaded, batch, feature_stats, "cpu")
            self.assertEqual(values["probabilities"].shape, (2, 3, 7))
            self.assertEqual(values["reference"].shape, (2, 4))
            self.assertTrue(all(np.isfinite(col).all() for col in values.values()))
            self.assertAlmostEqual(values["r_V"][0], 0.)
            self.assertAlmostEqual(values["r_V"][1], values["mu"][1, 2] + .1)
            self.assertEqual(values["C_AV"][0], 0.)

    def test_probe_fit_rejects_different_raw_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = fixture(root / "raw")
            folder = root / "fixture"
            prepare_dataset(folder / "prepare", spec)
            with patch.object(probe, "_fit", side_effect=AssertionError("fit before corpus check")):
                for field, change in [("sha256", "0" * 64), ("path", str(root / "another"))]:
                    with patch.dict(protocol.DATASETS, fixture={**spec, field: change}):
                        with self.assertRaisesRegex(ValueError, "locked corpus"):
                            probe.probe_task(root, "fixture", folder / "probe")

    def test_probe_task_role_alignment_without_training_or_eval_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "fixture"
            spec = fixture(root / "raw")
            prepare_dataset(folder / "prepare", spec)
            (folder / "prepare/valid/M.npy").unlink()
            calls = []

            def fake_fit(prepared, ix, spec, device, seed):
                self.assertEqual(prepared.split, "train")
                calls.append((list(ix), seed))
                stats = {m: {"mean": torch.zeros(d), "std": torch.ones(d), "count": len(ix)}
                         for m, d in (("audio", 2), ("vision", 3))}
                return torch.nn.Linear(1, 1), stats, .1

            def fake_forward(model, batch, device):
                self.assertNotIn("labels", batch)
                n = len(batch["id"])
                return {"reference": np.zeros((n, 4)), "probabilities": np.full((n, 3, 7), 1/7),
                        "presence": batch["presence"].numpy(), "quality": batch["quality"].numpy()}

            with patch.dict(protocol.DATASETS, fixture=spec), patch.object(probe, "_fit", fake_fit), \
                    patch.object(probe, "_forward", fake_forward), \
                    patch("torch.cuda.get_device_name", return_value="mock"):
                report = probe.probe_task(root, "fixture", folder / "probe")
            self.assertAlmostEqual(report["training_gpu_hours"], .6)
            self.assertEqual(report["deploy_seed"], 2026)
            self.assertEqual(report["epochs"], 15)
            self.assertEqual(report["batch"], 128)
            self.assertEqual(len(calls), 6)
            with np.load(folder / "probe/train.npz") as train:
                np.testing.assert_array_equal(train["fold"], grouped_folds(train["ids"].tolist()))
                for k in range(5):
                    self.assertEqual(calls[k][0], np.flatnonzero(train["fold"] != k).tolist())
            self.assertEqual(calls[-1][0], list(range(6)))
            for name in ("valid", "test"):
                with np.load(folder / f"probe/{name}.npz") as rows:
                    self.assertEqual(rows["ids"].tolist(), [f"{name}{i}$_$1" for i in range(6)])
                    np.testing.assert_array_equal(rows["C_AV"], np.zeros(6))
                    self.assertNotIn("fold", rows)
                    self.assertNotIn("labels", rows)


if __name__ == "__main__":
    unittest.main()
