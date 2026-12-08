"""Assert the two live fingerprints without opening a new corpus or creating artifacts."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comor_v2.runtime import fingerprint
from comor_v2.stage16_io import source_protocol as stage_a
from comor_v2.stage16b.io import source_protocol as stage_b
from comor_v2.stage2 import pipeline, protocol


class BoundaryTests(unittest.TestCase):
    def test_backbone_content_is_portable_and_changes_invalidate_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = tmp / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "merges.txt").write_text("tiny tokenizer")
            weights = model / "tiny.safetensors"
            weights.write_bytes(b"original weights")
            with (patch.object(protocol, "BACKBONE", model), patch.object(protocol, "ROOT", tmp / "outputs_stage2"),
                  patch.object(protocol, "V1_METADATA", model / "merges.txt"),
                  patch.object(protocol, "archive_identity", return_value={}),
                  patch.object(protocol, "archived_receipts", return_value={})):
                root = protocol.open_protocol()
                hints = root / "backbone_stat_cache.json"
                protocol.write_json(hints, {})
                self.assertEqual(protocol.open_protocol(root.name), root)
                weights.write_bytes(b"modified weights")
                with self.assertRaisesRegex(ValueError, "changed since lock"):
                    protocol.open_protocol(root.name)

    def test_exact_stage16_fingerprints(self):
        self.assertEqual(fingerprint(stage_a()), "1665aab924ec484d3c3d518e317f44ca0226b70713b4bd362ca9da25c633d0a5")
        self.assertEqual(fingerprint(stage_b()), "9481f00a89def6948f6fcdceb92e2f067d9fd9cc26dc731207da2b89a561836a")

    def test_foreign_root_and_unsafe_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                pipeline.run_task(root, "mosei/prepare")
            with self.assertRaises(ValueError):
                pipeline.task_dir(root, "../outputs_stage16")
            with self.assertRaises(ValueError):
                protocol.open_protocol("../outputs_stage16")

    def test_20g_workers_cannot_deserialize_production_archives(self):
        with patch.dict("os.environ", SLURM_MEM_PER_NODE="20000", SLURM_MEM_PER_CPU="0"):
            with self.assertRaisesRegex(RuntimeError, "64G"):
                pipeline._high_memory_worker()
        self.assertFalse(any(k.endswith(("/prepare", "/release_labels")) for k in pipeline.phase_keys("valid")))
