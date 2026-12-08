"""Round-trip the Stage 1.6 archive formats using only tiny synthetic files."""
import csv
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from comor_v2 import data
from comor_v2.runtime import file_hash, fingerprint
from comor_v2.stage2 import analysis, evaluation, protocol
from test_s2_readout import table


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_fixture(root):
    t = table(18)
    ids = t["ids"].tolist()
    n = len(ids)
    labels = (3.*np.clip(t["z"], -1., 1.)).astype(np.float32)
    native = root/"simulated_mosi.pkl"
    raw = dict(id=ids, raw_text=ids, text=np.zeros((n, 2, 768), np.float32),
               text_bert=np.ones((n, 3, 2)), regression_labels=labels)
    for j, (m, d) in enumerate((("audio", 5), ("vision", 20))):
        raw[m] = np.ones((n, 2, d), np.float32) * t["presence"][:,j,None,None]
        raw[m + "_lengths"] = np.full(n, 2)
    with native.open("wb") as stream:
        pickle.dump(dict(valid=raw, test=raw), stream)
    rows = dict(ids=ids, probabilities=torch.tensor(t["probabilities"]), presence=torch.tensor(t["presence"]))
    cache_path = root/"outputs/cache/oof_cache_mosi.pt"
    cache_path.parent.mkdir(parents=True)
    cache = dict(data_sha256=file_hash(native), payload_sha256="synthetic", config={"dataset":"mosi"},
                 splits=dict(valid=rows, test=rows))
    torch.save(cache, cache_path)
    manifest = {"files": {str(cache_path.relative_to(root)): file_hash(cache_path)}}
    archive = root/fingerprint(manifest)
    archive.mkdir()
    protocol.write_json(archive/"protocol.json", manifest)
    train_dir = archive/"oof/mosi"
    train_dir.mkdir(parents=True)
    torch.save(dict(ids=ids, **{k:torch.tensor(t[k]) for k in
                    ("T1", "G", "z", "probabilities", "presence", "quality")},
                    scale=3., dataset="mosi", protocol=archive.name,
                    upstream=dict(input_sha256=file_hash(native), probe_sha256="synthetic")),
               train_dir/"experts_train.pt")
    protocol.write_json(train_dir/"merge.json", dict(dataset="mosi", n=n, scale=3.,
                        table_sha256=file_hash(train_dir/"experts_train.pt")))
    for split in ("valid", "test"):
        d, _ = evaluation.donor_plans(t, "mosi", split)
        for step, seed in enumerate(protocol.SEEDS):
            g, text = t["G"] + .01*step, t["T1"] - .02*step
            out = archive/"evaluation/mosi"/f"seed_{seed}"/split
            out.mkdir(parents=True)
            write_csv(out/"base_predictions.csv", [
                dict(id=sid, label=float(labels[i])/3.*3., T1=text[i], T2=-text[i], G=g[i],
                     present_a=int(t["presence"][i, 0]), present_v=int(t["presence"][i, 1]))
                for i, sid in enumerate(ids)])
            write_csv(out/"donor_g.csv", [
                dict(id=sid, donor_id=ids[idx[i]], replicate=k, swapped_G_normalized=g[idx[i]]+.3*text[i])
                for k, idx in enumerate(d) for i, sid in enumerate(ids)])
            protocol.write_json(out/"deployment.json", dict(dataset="mosi", seed=seed, split=split,
                                av_replicates=5, gate_replicates=20, scale=3.))
    return t, archive, data.DatasetSpec(native, 3., 5, 20)


class RetrospectiveTests(unittest.TestCase):
    def test_join_and_score_real_layout_across_seeds_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t, archive, spec = save_fixture(root)
            out = root/"result"
            with (patch.object(analysis, "PROJECT", root),
                  patch.dict(data.SPECS, {"mosi": spec}),
                  patch.object(protocol, "ARCHIVE_A", archive.name)):
                result = analysis._retrospective("mosi", archive, out)
            self.assertEqual(set(result), {"valid", "test"})
            self.assertEqual(set(result["test"]["metrics_by_seed"]), set(map(str, protocol.SEEDS)))
            saved = json.loads((out/"fits.json").read_text())
            self.assertEqual(saved["archive"], archive.name)
            self.assertEqual(saved["dataset"], "mosi")
            self.assertIn(analysis.PRIMARY, saved["fits"])
            # T1, G and displaced G remain normalized. Metrics use native scale.
            with np.load(out/"test/2222/predictions.npz") as r:
                np.testing.assert_array_equal(r["T"], t["T1"]-.02)
                np.testing.assert_allclose(r["base/plain/G/prediction"], 3.*(t["G"]+.01))
                np.testing.assert_array_equal(r["labels"], (3.*np.clip(t["z"], -1., 1.)).astype(np.float32))
            with np.load(out/"test/2222/interventions.npz") as d:
                expected = (t["G"]+.01)[d["av_donors"]] + .3*(t["T1"]-.02)
                np.testing.assert_array_equal(d["swapped_G"], expected)
                np.testing.assert_allclose(d["base/plain/G/av_recomputed_gate"], 3.*expected)

    def test_changed_merge_is_rejected_before_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, archive, spec = save_fixture(root)
            meta = archive/"oof/mosi/merge.json"
            bad = protocol.read(meta)
            bad["table_sha256"] = "changed"
            protocol.write_json(meta, bad)
            with patch.dict(data.SPECS, {"mosi": spec}), self.assertRaisesRegex(ValueError, "merge"):
                analysis._retrospective("mosi", archive, root/"bad")


if __name__ == "__main__":
    unittest.main()
