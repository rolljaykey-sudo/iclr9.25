"""Transactional DAG, two-corpus release, and signal handling on small synthetic tasks."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from comor_v2.runtime import PROJECT, file_hash, fingerprint
from comor_v2.stage2 import analysis, pipeline, protocol
from comor_v2.stage2.data import Prepared
from comor_v2.stage2.evaluation import KINDS
from comor_v2.stage2.novelty import crosswalk
from comor_v2.stage2.readout import method_keys
from test_s2_prepare import fixture


def synthetic_evaluation(ds, split, seed, root, out):
    part = Prepared(root / ds / "prepare", split, "T")
    ids = np.asarray(part.ids)
    if split == "test":
        with np.load(root / ds / "release_labels" / "labels.npz") as data:
            y = data["labels"]
    else:
        y = part.labels
    n = len(ids)
    quality = np.ones((n, 2))
    quality[0] = 0.2
    records = dict(ids=ids, labels=y, probabilities=np.full((n, 3, 7), 1/7),
                   presence=np.ones((n, 2), dtype=bool), quality=quality, T=y, G=y / 2.)
    rows = {}
    for key in method_keys(ds):
        prediction = y.copy()
        if key != analysis.PRIMARY:
            prediction *= 0.6
        records[key + "/prediction"] = prediction
        for intervention in KINDS:
            records[key + "/" + intervention] = np.zeros(n)
        rows[key] = {"normal": {"MAE": float(np.abs(prediction - y).mean())}}
    np.savez(out / "predictions.npz", **records)
    protocol.write_json(out / "results.json", dict(dataset=ds, seed=seed, split=split, rows=rows))


class FlowTests(unittest.TestCase):
    def test_priorities_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            stores = temp / "outputs_stage2"
            metadata = temp / "metadata.csv"
            metadata.write_text("sample,0001,测试\n")
            manifest = {"novelty_evidence": {}, "v1_metadata_sha256": file_hash(metadata),
                        "sources": protocol.source_hashes()}
            root = stores / fingerprint(manifest)
            protocol.write_json(root / "protocol.json", manifest)
            specs = {ds: fixture(temp / (ds + ".pkl")) for ds in protocol.DATASETS}
            original = pipeline._execute
            def execute(root, key, out, unlock):
                if "/evaluation/" in key:
                    ds, _, split, seed = key.split("/")
                    if split == "test":
                        pipeline.require_release(root, ds, unlock)
                    return synthetic_evaluation(ds, split, int(seed), root, out)
                if key.startswith("summary") or key.endswith(("/prepare", "/release_labels", "/novelty")):
                    return original(root, key, out, unlock)
                protocol.write_json(out / "model.json", {"task": key})
            with (patch.object(protocol, "ROOT", stores), patch.object(protocol, "V1_METADATA", metadata),
                  patch.dict(protocol.DATASETS, specs), patch.dict(os.environ, SLURM_MEM_PER_NODE="65536"),
                  patch.object(pipeline, "_execute", execute)):
                pipeline.drain(root, pipeline.phase_keys("prepare"))
                pipeline.drain(root, pipeline.phase_keys("valid", "mosei"))
                with self.assertRaises(FileNotFoundError):
                    pipeline.run_task(root, "mosei/release_labels", unlock_test=True)
                self.assertFalse((root / "mosei/release_labels").exists())
                pipeline.drain(root, pipeline.phase_keys("valid", "simsv2"))
                pipeline.run_task(root, "summary")
                with self.assertRaises(PermissionError):
                    pipeline.run_task(root, "mosei/release_labels")
                pipeline.drain(root, pipeline.phase_keys("release-labels"), unlock_test=True)
                pipeline.drain(root, pipeline.phase_keys("test"), unlock_test=True)
                pipeline.run_task(root, "summary_test", unlock_test=True)
                summary = protocol.read(root / "summary_test.json")
                self.assertTrue(summary["both_corpora_pass"])
                comparison = analysis._cross_corpus(summary["datasets"])
                self.assertEqual(set(comparison["headroom"]), set(protocol.DATASETS))
                gain = comparison["modules"][f"{analysis.PRIMARY} vs {analysis.CONTROLS[0]}"]
                self.assertEqual(set(gain["positive_ci_datasets"]), set(protocol.DATASETS))
                self.assertEqual(summary["datasets"]["simsv2"]["slices"]["v1_unknown"]["n"], 6)
                self.assertTrue((root / "summary_test.md").is_file())
                with patch.object(pipeline, "_execute", side_effect=AssertionError("repeat execution")):
                    self.assertTrue(pipeline.run_task(root, "summary_test", unlock_test=True))
                # A changed ancestor invalidates the publication, even with the verification cache warm.
                (root / "simsv2/deploy/G/3333/model.json").write_text("damaged")
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    pipeline.verify(root, "summary_test")

    def test_failed_partial_outputs_can_be_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            stores = Path(tmp)
            manifest = {"sources": protocol.source_hashes()}
            root = stores / fingerprint(manifest)
            protocol.write_json(root / "protocol.json", manifest)
            def fail(root, key, stage, unlock):
                (stage / "partial").write_text("incomplete")
                raise RuntimeError("interrupted")
            with patch.object(protocol, "ROOT", stores):
                with patch.object(pipeline, "_execute", fail), self.assertRaises(RuntimeError):
                    pipeline.run_task(root, "mosei/prepare")
                self.assertFalse((root / "mosei/prepare").exists())
                self.assertFalse(list((root / "claims").glob("*.json")))
                with patch.object(pipeline, "_execute", lambda r, k, s, u: (s / "complete").touch()):
                    pipeline.run_task(root, "mosei/prepare")
                self.assertTrue(pipeline.receipt(root, "mosei/prepare").is_file())

    def test_sigterm_releases_owned_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = """
from pathlib import Path
import signal, sys, time
from worker_s2 import terminate
from comor_v2.stage2.pipeline import claim
signal.signal(signal.SIGTERM, terminate)
with claim(Path(sys.argv[1]), 'mosei/probe') as owned:
    assert owned
    print('acquired', flush=True)
    time.sleep(120)
"""
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (PROJECT, PROJECT / "scripts"))))
            proc = subprocess.Popen([sys.executable, "-B", "-c", script, tmp], env=env,
                                    stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(), "acquired")
                proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(timeout=8), 128 + signal.SIGTERM)
                self.assertFalse(list((Path(tmp) / "claims").glob("*.json")))
                with pipeline.claim(Path(tmp), "mosei/probe") as acquired:
                    self.assertTrue(acquired)
            finally:
                proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_label_blind_crosswalk_requires_evidence_for_novelty(self):
        old = {"a$_$1": " 他说 ", "a$_$2": "好", "b$_$2": "好"}
        ids = ["a$_$1", "a$_$2", "c$_$1", "d$_$1", "a$_$9", "a$_$8"]
        proof = {"citation": "fixture media index", "new_sources": ["c"],
                 "segments": {"a$_$9": ["a", 1., 3.], "a$_$8": ["a", 10., 12.]},
                 "v1_segments": {"a$_$1": ["a", 0., 2.]}, "complete_sources": ["a"]}
        rows = crosswalk(ids, ["他说", "好", "x", "x", "x", "x"], old, proof)
        self.assertEqual([r["status"] for r in rows], ["overlap", "unknown", "novel", "unknown", "overlap", "novel"])
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            crosswalk(["a$_$1"], ["他说"], old, {"citation": "test", "new_sources": ["a"]})
