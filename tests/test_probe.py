import pickle
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from comor_v2.data import (PROJECT, SPECS, FeatureDataset, bounded_windows,
                           clean_span, collate_batch, fit_statistics, load_splits,
                           make_dataset, read_total_labels, sha256_file)
from comor_v2.oof_probe import (CACHE_VERSION, SUBSETS, CoalitionProbe, ProbeConfig,
                                _code_identity, _digest, grouped_folds, load_cache, main,
                                ordinal_target, probe_loss, shapley_utilities,
                                utility_targets)


class LimitedFields(dict):
    """Reject accidental accesses to protected labels (including inference-time M)."""
    def __getitem__(self, key):
        if key in ("regression_labels_T", "regression_labels_A", "regression_labels_V"):
            raise AssertionError(key)
        if key == "regression_labels" and self.get("inference"):
            raise AssertionError("Inference consumed labels")
        return super().__getitem__(key)


def fixture(split, n=3):
    rng = np.random.default_rng(13)
    fields = LimitedFields()
    spec = SPECS["mosi"]
    fields["id"] = [f"{split}_video{i}$_$clip" for i in range(n)]
    fields["raw_text"] = [f"text {i}" for i in range(n)]
    fields["text"] = rng.normal(size=(n, 5, 768)).astype("float32")
    fields["text_bert"] = np.ones((n, 3, 5), dtype=int)
    fields["regression_labels"] = np.linspace(-2., 2., n)
    fields["inference"] = split != "train"
    for modality in ("audio", "vision"):
        fields[modality] = rng.normal(size=(n, 9, getattr(spec, modality+"_dim"))).astype("float32")
        fields[modality][-1] = 0.
        fields[modality+"_lengths"] = [7] * n
    return fields


class ProbeTests(unittest.TestCase):
    def test_group_isolation_balance_and_reproducibility(self):
        ids = [f"v{i}$_$c{j}" for i in range(16) for j in range(2 + i % 3)]
        folds = grouped_folds(ids)
        np.testing.assert_array_equal(folds, grouped_folds(ids))
        self.assertEqual(set(folds), set(range(5)))
        order = np.random.default_rng(21).permutation(len(ids))
        np.testing.assert_array_equal(folds[order], grouped_folds([ids[i] for i in order]))
        for fold in range(5):
            train = {sid.split("$_$")[0] for sid, f in zip(ids, folds) if f != fold}
            held = {sid.split("$_$")[0] for sid, f in zip(ids, folds) if f == fold}
            self.assertFalse(train & held)
        with self.assertRaises(ValueError):
            grouped_folds(["only$_$1", "only$_$2"])

    def test_recovered_frames_and_precleaning_quality(self):
        x = np.array([[1., 0.], [0., 0.], [np.nan, 3.], [20001., 2.], [0., 0.]])
        clean, quality, audit = clean_span(x, 1, clean_visual_outliers=True)
        np.testing.assert_array_equal(clean, [[1., 0.], [0., 0.], [0., 3.], [0., 2.]])
        self.assertAlmostEqual(quality, (2/4) * (6/8))
        self.assertEqual(audit["recovered_frames"], 2)
        self.assertEqual(audit["extended_samples"], 1)
        clean, quality, audit = clean_span(np.zeros((9, 3)), 6)
        self.assertEqual((len(clean), quality, audit["missing_samples"]), (0, 0., 1))
        self.assertEqual(len(clean_span(np.array([[1.], [0.], [0.]]), 3)[0]), 3)

    def test_windows_cover_entire_observation(self):
        x = np.arange(200, dtype=np.float32).reshape(-1, 1)
        windows = bounded_windows(x, 96)
        self.assertEqual(windows.shape, (96, 1))
        edges = np.arange(97)*200//96
        for i in range(96):
            self.assertAlmostEqual(float(windows[i, 0]), float(x[edges[i]:edges[i+1]].mean()))

    def test_shapley_missing_evidence_and_ordinal_expectation(self):
        z = torch.tensor([-1., -0.83, 0.06, 1.])
        q = ordinal_target(z)
        torch.testing.assert_close(q.sum(1), torch.ones(len(z)))
        torch.testing.assert_close(q @ torch.linspace(-1., 1., 7), z)
        losses = torch.tensor([[0.5, 0.3, 0.5, 0.3], [0.4, 0.7, 0.2, 0.3]])
        u = shapley_utilities(losses)
        torch.testing.assert_close(u.sum(1), losses[:, 0]-losses[:, -1])
        tau, target, weight = utility_targets(u, torch.tensor([[True, False], [True, True]]))
        self.assertGreaterEqual(tau, 0.02)
        self.assertEqual(weight[0, 1].item(), 0.)
        self.assertGreater(target[0, 0].item(), .5)
        self.assertLess(target[1, 0].item(), .5)

    def test_label_firewall_fold_statistics_and_probe_views(self):
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            path = Path(temp)/"data.pkl"
            with path.open("wb") as stream:
                pickle.dump({s: fixture(s) for s in ("train", "valid", "test")}, stream)
            splits = load_splits("mosi", path, label_splits=("train",))
            fit = splits["train"]
            stats = fit_statistics(fit, [0])
            np.testing.assert_allclose(stats["audio"]["mean"].numpy(),
                                       fit.sequences["audio"][0].mean(0), atol=1e-7)
            view = FeatureDataset(fit, stats, [0, 2], probe=True)
            batch = collate_batch([view[0], view[1]])
            model = CoalitionProbe(SPECS["mosi"])
            f, logits = model(batch)
            self.assertEqual(tuple(f.shape), (2, 4))
            self.assertEqual(tuple(logits.shape), (2, 3, 7))
            torch.testing.assert_close(f[1], f[1, 0].expand(4))
            loss = probe_loss(f, logits, batch, SPECS["mosi"].scale)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(model.fusion[0].weight.grad.norm().item(), 0.)
            rows = {"ids": splits["valid"].ids, "probabilities": torch.full((3, 3, 7), 1/7)}
            cache = {"statistics": stats, "splits": {"valid": rows}}
            valid = make_dataset(splits, cache, "valid")
            mini = collate_batch([valid[2]])
            self.assertNotIn("labels", mini)
            self.assertEqual(mini["audio"].shape[1], 1)
            self.assertEqual(mini["audio_lengths"].item(), 0)
            rows["ids"] = list(reversed(rows["ids"]))
            with self.assertRaisesRegex(ValueError, "IDs/order"):
                make_dataset(splits, cache, "valid")

    def test_cache_fingerprints_and_config_validation(self):
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            data, dest = Path(temp)/"src", Path(temp)/"cache.pt"
            data.write_bytes(b"tiny fixture")
            config = {"probe": vars(ProbeConfig()), "dataset": "mosi", "version": CACHE_VERSION,
                      "source_sha256": _code_identity(), "subsets": list(SUBSETS)}
            obj = {"config": config, "data_sha256": sha256_file(data), "config_sha256": _digest(config),
                   "weights": torch.zeros(2, 2)}
            obj["payload_sha256"] = _digest(obj)
            torch.save(obj, dest)
            load_cache("mosi", data, dest, ProbeConfig())
            with self.assertRaisesRegex(ValueError, "hyperparameters"):
                load_cache("mosi", data, dest, {"epochs": 11})
            obj["weights"][0, 1] = 5.
            torch.save(obj, dest)
            with self.assertRaisesRegex(ValueError, "payload hash"):
                load_cache("mosi", data, dest)
            data.write_bytes(b"other fixture")
            with self.assertRaisesRegex(ValueError, "Data file hash"):
                load_cache("mosi", data, dest)

    def test_read_total_labels_checks_id_order_before_access(self):
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            path = Path(temp)/"tiny.pkl"
            part = fixture("test")
            part["inference"] = False
            with path.open("wb") as stream:
                pickle.dump({"test": part}, stream)
            labels = read_total_labels(path, "test", part["id"], 3.)
            self.assertEqual(labels.dtype, np.float32)
            np.testing.assert_array_equal(labels, [-2., 0., 2.])
            with self.assertRaisesRegex(ValueError, "IDs/order"):
                read_total_labels(path, "test", list(reversed(part["id"])), 3.)

    def test_completed_cache_recovers_missing_report_without_training(self):
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            directory = Path(temp)
            path = directory/"tiny.pkl"
            raw = {name: fixture(name) for name in ("train", "valid", "test")}
            raw["valid"]["inference"] = False   # M is released only for the report.
            with path.open("wb") as stream:
                pickle.dump(raw, stream)
            metadata = {"probe": vars(ProbeConfig()), "dataset": "mosi", "version": CACHE_VERSION,
                        "source_sha256": _code_identity(), "subsets": list(SUBSETS)}
            cache = {"config": metadata, "config_sha256": _digest(metadata), "data_sha256": sha256_file(path),
                     "tau_u": .02, "deploy_epochs": 1, "splits": {}}
            for split in ("train", "valid"):
                cache["splits"][split] = {"ids": raw[split]["id"], "presence": torch.ones(3, 2, dtype=torch.bool),
                                           "probabilities": torch.full((3,3,7), 1/7)}
            cache["splits"]["train"]["utilities"] = torch.zeros(3, 2)
            cache["payload_sha256"] = _digest(cache)
            artifact = directory/"oof_cache_mosi.pt"
            torch.save(cache, artifact)
            identity = sha256_file(artifact)
            with patch("comor_v2.oof_probe.build_cache", side_effect=AssertionError("Unexpected refit")):
                main(["--dataset","mosi","--data",str(path),"--output-dir",str(directory)])
                with self.assertRaisesRegex(ValueError, "hyperparameters"):
                    main(["--dataset","mosi","--data",str(path),"--output-dir",str(directory),"--epochs","3"])
            report = json.loads((directory/"probe_report_mosi.json").read_text())
            self.assertIsNone(report["valid_corr"]["text"])
            self.assertEqual(report["payload_sha256"], cache["payload_sha256"])
            self.assertEqual(sha256_file(artifact), identity)


if __name__ == "__main__":
    unittest.main()
