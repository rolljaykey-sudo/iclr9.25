"""Synthetic train-only tests for video cross-fitting and cache publication."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from comor_v2 import stage15_teacher as teacher
from comor_v2.data import SPECS
from comor_v2.oof_probe import grouped_folds
from comor_v2.runtime import file_hash


class TeacherTests(unittest.TestCase):
    def setUp(self):
        teacher.ROOT.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=teacher.ROOT)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        change_root = patch.object(teacher, "ROOT", self.directory)
        change_root.start()
        self.addCleanup(change_root.stop)
        self.ids = [f"video{i}$_$clip{j}" for i in range(10) for j in range(2)]
        self.assignment = torch.from_numpy(grouped_folds(self.ids))
        self.mask = torch.ones(len(self.ids), 2, dtype=torch.bool)
        self.mask[0, 0] = False
        self.labels = np.zeros(len(self.ids), dtype=np.float32)
        sequences = {m: [np.asarray([[i]], dtype=np.float32) for i in range(len(self.ids))]
                     for m in ("audio", "vision")}
        self.ctx = SimpleNamespace(dataset="mosi", spec=SPECS["mosi"], sources={"data": "unittest"},
                                   splits={"train": SimpleNamespace(ids=self.ids, labels=self.labels,
                                                                    sequences=sequences)},
                                   cache={"config": {"probe": {"seed": 2026}},
                                          "splits": {"train": {"ids": self.ids, "fold": self.assignment,
                                                               "presence": self.mask}}})
        self.lock = {"recipe_key": "test", "recipe": {"epochs": 7}, "teacher_epochs": 3, "sources": self.ctx.sources}

    def fake_rows(self, indices):
        rows = []
        for i in indices:
            # Native-unit M=0; adding A (when present) lowers both losses by 0.9.
            a = float(self.mask[i, 0])
            rows.append(dict(id=self.ids[i], label=0., present_a=int(a), present_v=1,
                             gate_a=.5*a, gate_v=.5, natural=1.5,
                             **{"00": 2.7, "10": 2.7-.9*a, "01": 1.8, "11": 1.8-.9*a}))
        return rows

    def mock_fold(self, fold):
        identity = teacher._identity("mosi", self.lock, self.ids, self.assignment, 2026, fold)
        self.assertFalse(set(identity["fit_videos"]) & set(identity["held_videos"]))
        directory = teacher._directory("mosi", self.lock, fold)
        directory.mkdir(parents=True)
        path = directory / "held_predictions.pt"
        indices = (self.assignment == fold).nonzero().flatten().tolist()
        (directory / "best_valid_mae.pt").write_bytes(b"synthetic checkpoint")
        teacher._save(path, {"identity": identity, "rows": self.fake_rows(indices)[::-1],
                             "statistics_sha256": "sha", "checkpoint_sha256": file_hash(directory/"best_valid_mae.pt")})
        return path

    def test_exact_coverage_shapley_scale_checksum_and_resume(self):
        with self.assertRaises(FileNotFoundError):
            teacher.merge(self.ctx, self.lock)
        for fold in range(5):
            self.mock_fold(fold)
        self.assertEqual(teacher.merge(self.ctx, self.lock), "merged")
        self.assertEqual(teacher.merge(self.ctx, self.lock), "complete")
        out = teacher.load_utility("mosi", self.lock, self.ids)
        self.assertAlmostEqual(out["tau_u"], .02)
        self.assertTrue(torch.allclose(out["utilities"][1:], torch.full((19, 2), .3)))
        self.assertEqual(out["utility_weight"][0,0].item(), 0.)
        self.assertEqual(out["utility_target"][0,0].item(), .5)
        self.assertEqual(out["ids"], self.ids)
        self.assertEqual(out["teacher_epochs"], 3)
        with self.assertRaisesRegex(ValueError, "locked recipe"):
            teacher.load_utility("mosi", dict(self.lock, teacher_epochs=5), self.ids)
        self.assertTrue(torch.equal(out["fold"], self.assignment))
        with self.assertRaisesRegex(ValueError, "train IDs"):
            teacher.load_utility("mosi", self.lock, self.ids[::-1])
        with self.assertRaisesRegex(ValueError, "source hashes"):
            teacher.load_utility("mosi", dict(self.lock, sources={"data":"different"}), self.ids)
        path = teacher._directory("mosi", self.lock, 0) / "held_predictions.pt"
        modified = teacher._load(path)
        modified["rows"][0]["00"] = 42.
        teacher.atomic_save(path, modified)
        with self.assertRaisesRegex(ValueError, "checksum"):
            teacher.merge(self.ctx, self.lock)
        with self.assertRaisesRegex(ValueError, "fold files"):
            teacher.load_utility("mosi", self.lock, self.ids)

    def test_locked_teacher_epoch_must_fit_original_schedule(self):
        for wrong in (0, 8, True, 1.5, None):
            with self.subTest(value=wrong), self.assertRaisesRegex(ValueError, "teacher_epochs"):
                teacher._identity("mosi", dict(self.lock, teacher_epochs=wrong),
                                  self.ids, self.assignment, 2026, 0)

    def test_fold_seed_endpoint_labels_and_presence_verified(self):
        ids = self.ids[:2]
        rows = self.fake_rows([0,1])
        with self.assertRaisesRegex(ValueError, "missing sample"):
            teacher._check_held_rows([rows[0],rows[0]], ids, self.labels[:2], self.mask[:2])
        with self.assertRaisesRegex(ValueError, "presence"):
            teacher._check_held_rows(rows, ids, self.labels[:2], ~self.mask[:2])
        with self.assertRaisesRegex(ValueError, "label or endpoint"):
            teacher._check_held_rows(rows, ids, np.ones(2), self.mask[:2])
        self.ctx.cache["splits"]["train"]["fold"] = self.assignment.roll(1)
        with self.assertRaisesRegex(ValueError, "fold assignment"):
            teacher.fold_plan(self.ids, self.ctx.cache)

    def test_single_mock_fold_uses_fit_stats_and_fixed_epochs(self):
        self.ctx.make_model = Mock(return_value=object())
        self.ctx.loader = Mock(side_effect=lambda split, recipe, seed, **kw: kw)
        def fake_train(model, train, valid, **kwargs):
            self.assertIsNone(valid)
            self.assertEqual(kwargs["recipe"]["epochs"], 7)
            self.assertEqual(kwargs["fixed_epochs"], 3)
            (kwargs["directory"]/"best_valid_mae.pt").write_bytes(b"fake")
        def fake_corners(model, loader, dataset, scale):
            return self.fake_rows(loader["indices"]), {}
        with patch("comor_v2.stage15_run.train_base", side_effect=fake_train) as train_call, \
             patch("comor_v2.stage15_eval.corner_reference", side_effect=fake_corners):
            self.assertEqual(teacher.build_fold(self.ctx, self.lock, 2), "built")
            self.assertEqual(teacher.build_fold(self.ctx, self.lock, 2), "complete")
            self.assertEqual(train_call.call_count, 1)
        fit, held = self.ctx.loader.call_args_list
        self.assertEqual(fit.args[0], "train")
        self.assertEqual(held.args[0], "train")
        self.assertFalse(set(fit.kwargs["indices"]) & set(held.kwargs["indices"]))
        stats = fit.kwargs["statistics"]
        self.assertIs(stats, held.kwargs["statistics"])
        self.assertAlmostEqual(stats["audio"]["mean"].item(), np.mean(fit.kwargs["indices"]))
        self.assertEqual(stats["audio"]["count"], len(fit.kwargs["indices"]))
        self.assertEqual(teacher.merge(self.ctx, self.lock, require=False), "pending")

    def test_busy_fold_and_restart_after_completed_checkpoint(self):
        fold = 3
        path = teacher._directory("mosi", self.lock, fold)
        path.mkdir(parents=True)
        self.ctx.make_model = Mock()
        self.ctx.loader = Mock(side_effect=lambda split, recipe, seed, **kw: kw)
        with teacher.claim(path/"teacher.lock") as acquired:
            self.assertTrue(acquired)
            self.assertEqual(teacher.build_fold(self.ctx, self.lock, fold), "claimed")
        self.ctx.make_model.assert_not_called()
        (path/"best_valid_mae.pt").write_bytes(b"completed checkpoint before export")
        with patch("comor_v2.trainer.restore_checkpoint", return_value=(3, None)) as restore, \
             patch("comor_v2.stage15_run.train_base") as train, \
             patch("comor_v2.stage15_eval.corner_reference",
                   side_effect=lambda _, rows, *_args: (self.fake_rows(rows["indices"]), {})):
            self.assertEqual(teacher.build_fold(self.ctx, self.lock, fold), "built")
        restore.assert_called_once()
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
