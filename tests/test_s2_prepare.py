"""Pinned-file boundary, split isolation and lazy ragged collation on small synthetic data."""
import hashlib
import io
import pickle
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from comor_v2.stage2 import prepare, release
from comor_v2.stage2.data import Prepared, PreparedDataset, collate_batch, fit_statistics


class UnreadableLabel:
    def __array__(self, *args, **kwargs):
        raise AssertionError("Forbidden label accessed")


def fixture(path, n=6, *, protected=False):
    rng = np.random.default_rng(5)
    raw = {}
    for name in prepare.SPLITS:
        audio = rng.normal(size=(n, 102, 2)).astype(np.float32)
        audio[0] = 0
        audio[1, :6] = 0
        vision = np.ones((n, 6, 3), dtype=np.float64)
        vision[0, :, :] = np.inf
        vision[0, 2, 1] = -20_000
        vision[1, -1, 2] = 15_000
        text = rng.normal(size=(n, 4, 768))
        tokens = np.zeros((n, 3, 4))
        tokens[:, 1] = 1
        tokens[0, 1, 1:] = 0
        text[0, 1:] = np.nan
        labels = np.linspace(-1, 1, n, dtype=np.float32)[:, None]
        raw[name] = dict(id=[f"{name}{i}$_$1" for i in range(n)], raw_text=["测试"] * n,
                         audio=audio, audio_lengths=np.ones(n), vision=vision, vision_lengths=np.ones(n),
                         text=text, text_bert=tokens, regression_labels=labels,
                         regression_labels_T=UnreadableLabel(), classification_labels="NEVER_PERSIST",
                         annotations="NEVER_PERSIST")
    if protected:
        raw["test"]["regression_labels"] = UnreadableLabel()
    data = pickle.dumps(raw)
    path.write_bytes(data)
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), scale=1.,
                audio_dim=2, vision_dim=3, profile="sims")


class PrepareTests(unittest.TestCase):
    def test_digest_precedes_deserialization_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            spec = fixture(raw)
            spec["sha256"] = "0" * 64
            with patch.object(prepare.pickle, "load", side_effect=AssertionError("wrong order")):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    prepare.prepare_dataset(Path(tmp) / "out", spec)
                with self.assertRaises(PermissionError):
                    prepare.read_test_labels(raw, spec, [])
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    prepare.read_test_labels(raw, spec, [], unlock_test=True)

    def test_locked_release_performs_no_file_or_digest_io(self):
        with patch.object(prepare, "_verified_stream", side_effect=AssertionError("unexpected file access")):
            for flag in (False, 0, 1, "true"):
                with self.assertRaises(PermissionError):
                    prepare.read_test_labels("missing", {}, [], unlock_test=flag)

    def test_release_protocols_skip_large_buffers_and_unselected_fields(self):
        class CheckedStream(io.BytesIO):
            max_read = 0

            def read(self, size=-1):
                if size < 0 or size > 1024:
                    raise AssertionError(f"release decoded an unrelated payload ({size} bytes)")
                self.max_read = max(size, self.max_read)
                return super().read(size)

        ids = ["video$_$1", "video$_$2", "video$_$3"]
        values = np.array([-.5, 0., .25], dtype=">f8")
        for protocol in (3, 4, 5):
            for id_values in (ids, np.asarray(ids, dtype="U16"), np.asarray(ids, dtype="S16"),
                              np.asarray(ids, dtype=object)):
                for labels in (values[:, None], values.tolist(), np.asarray(values, dtype=object)):
                    with self.subTest(protocol=protocol, ids=type(id_values), m=type(labels)):
                        raw = {"train": {"regression_labels": np.ones(20000)},
                               "test": {"id": id_values, "regression_labels": labels,
                                        "regression_labels_T": np.ones(50000), "audio": np.ones((2000, 60))}}
                        stream = CheckedStream(pickle.dumps(raw, protocol=protocol))
                        with patch.object(pickle, "load", side_effect=AssertionError("full unpickle")):
                            result = release.selected_test_m(stream, ids, 1.)
                        np.testing.assert_array_equal(result, values)
                        self.assertLessEqual(stream.max_read, 1024)

    def test_release_missing_or_unrecognized_fields_fail_closed(self):
        ids = ["v$_$1", "v$_$2"]
        for labels in (None, UnreadableLabel(), "wrong", np.ones((2, 2)), np.asarray([1., np.nan])):
            stream = io.BytesIO(pickle.dumps({"test": {"id": ids, "regression_labels": labels}}))
            with self.assertRaises(ValueError):
                release.selected_test_m(stream, ids, 1.)
        stream = io.BytesIO(pickle.dumps({"test": {"id": ids, "regression_labels_T": [1., 0.]}}))
        with self.assertRaisesRegex(ValueError, "Missing"):
            release.selected_test_m(stream, ids, 1.)

    def test_prepare_private_views_masks_and_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "prepare"
            spec = fixture(root / "raw", protected=True)
            with patch.object(prepare, "SHARD_BYTES", 4 * 4 * 768):
                report = prepare.prepare_dataset(out, spec)
            self.assertEqual(report["raw_sha256"], spec["sha256"])
            self.assertEqual(report["schema"], prepare.CACHE_SCHEMA)
            self.assertEqual(report["layout"]["frame_dtype"], "<f4")
            self.assertGreater(len(list((out / "test/text").glob("*.f32"))), 1)
            self.assertFalse((out / "test/M.npy").exists())
            self.assertTrue((out / "train/M.npy").exists())
            self.assertTrue((out / "valid/M.npy").exists())
            for file in out.rglob("*"):
                if file.is_file():
                    self.assertNotIn(b"NEVER_PERSIST", file.read_bytes())

            # Transcript-only inference also works with every numeric file unavailable.
            with patch("comor_v2.stage2.data.np.load", side_effect=AssertionError("numeric access")):
                t = Prepared(out, "test", "T")
                row = PreparedDataset(t, labels=False)[0]
            self.assertEqual(row, {"id": "test0$_$1", "raw_text": "测试"})
            self.assertIsNone(t.labels)
            with self.assertRaises(ValueError):
                PreparedDataset(t, labels=True)

            # G never opens text768. Missing sequences retain length zero and a false presence bit.
            (out / "train/text").rename(out / "temporarily_hidden")
            g = Prepared(out, "train", "G")
            stats = fit_statistics(g, [0, 1])
            self.assertEqual(stats["audio"]["count"], 102)
            dataset = PreparedDataset(g, stats)
            absent = collate_batch([dataset[0]])
            self.assertEqual(absent["presence"].tolist(), [[False, False]])
            self.assertEqual(absent["vision"].shape, (1, 1, 3))
            self.assertEqual(absent["vision_lengths"].item(), 0)
            self.assertEqual(dataset[1]["audio_lengths"].item(), 102)
            self.assertEqual(g.sequences["vision"][1][-1, -1], 0)
            self.assertEqual(g.sequences["vision"][1].dtype, np.float32)
            self.assertLess(g.quality[1, 1], 1)

            (out / "temporarily_hidden").rename(out / "train/text")
            (out / "train/transcripts.json").unlink()
            p = Prepared(out, "train", "probe")
            prows = PreparedDataset(p, stats, labels=False)
            batch = collate_batch([prows[0], prows[1]])
            self.assertEqual(batch["text"].shape, (2, 4, 768))
            self.assertEqual(batch["text_mask"].tolist(), [[1, 0, 0, 0], [1, 1, 1, 1]])
            self.assertEqual(batch["audio_lengths"].tolist(), [0, 96])
            self.assertTrue(batch["text"].isfinite().all())
            self.assertNotIn("labels", batch)
            self.assertNotIn("raw_text", batch)

    def test_missing_simsv2_train_m_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw"
            spec = fixture(path)
            raw = pickle.loads(path.read_bytes())
            del raw["train"]["regression_labels"]
            data = pickle.dumps(raw)
            path.write_bytes(data)
            spec["sha256"] = hashlib.sha256(data).hexdigest()
            out = path.parent / "prepared"
            with self.assertRaisesRegex(ValueError, "Missing official train M"):
                prepare.prepare_dataset(out, spec)
            self.assertFalse((out / "manifest.json").exists())

    def test_repeated_row_reads_hold_bounded_handles_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw"
            spec = fixture(path)
            out = path.parent / "prepared"
            with patch.object(prepare, "SHARD_BYTES", 4 * 4 * 768):
                prepare.prepare_dataset(out, spec)
            text = Prepared(out, "test", "probe").text
            with patch("comor_v2.stage2.data.OPEN_SHARDS", 2), \
                    patch("comor_v2.stage2.data.os.pread", wraps=os.pread) as read_frame:
                for i in [1, 2, 1, 3, 4, 0] * 3:
                    row = text[i]
                    self.assertEqual(read_frame.call_args.args[1], row.nbytes)
                    self.assertLessEqual(len(text.handles), 2)
                    self.assertTrue(all(not f.closed for f in text.handles.values()))
                    self.assertFalse(row.flags.writeable)
            self.assertEqual(read_frame.call_count, 18)

    def test_release_exact_ids_and_native_m(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw"
            spec = fixture(path)
            expected = [f"test{i}$_$1" for i in range(6)]
            alternate = path.with_suffix(".copy")
            alternate.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "path"):
                prepare.read_test_labels(alternate, spec, expected, unlock_test=True)
            with self.assertRaisesRegex(ValueError, "IDs"):
                prepare.read_test_labels(path, spec, expected[::-1], unlock_test=True)
            np.testing.assert_allclose(prepare.read_test_labels(path, spec, expected, unlock_test=True),
                                       np.linspace(-1, 1, 6), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
