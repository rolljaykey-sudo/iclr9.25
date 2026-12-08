import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from comor_v2 import stage16_summary as summary
from comor_v2.evaluation import paired_video_interval


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"v{i}$_$c{j}" for i in range(4) for j in range(i+1)]
        self.n = len(self.ids)

    def records(self, constant):
        return {seed:{"ids":self.ids, "labels":np.zeros(self.n), "errors":np.full(self.n, constant),
                      **{name:np.full(self.n,.1) for name in summary.DELTA}} for seed in summary.io.SEEDS}

    def test_seed_mean_precedes_bootstrap_and_pairs_by_id(self):
        candidate, reference = self.records(.2), self.records(.3)
        for i,seed in enumerate(summary.io.SEEDS):
            reference[seed]["errors"] += (i-1)*.15 + np.arange(self.n)/20
        result = summary.paired(candidate, control=reference)
        expected = paired_video_interval(self.ids, .1+np.arange(self.n)/20, 2026)
        np.testing.assert_allclose(result["ci95"], expected["ci95"])
        self.assertAlmostEqual(result["mean"], expected["mean"])
        self.assertEqual(result["positive_seeds"], 3)
        reference[1111]["ids"] = self.ids[::-1]
        with self.assertRaisesRegex(ValueError, "identical IDs"):
            summary.paired(candidate,control=reference)

    def test_gate_cannot_pass_noise_thresholds_or_missing_seeds(self):
        variants = ("C_pred","E_score","P_cap","P_pred","S_static","G","G_affine","G_plus_V_round6","G_plus_AV")
        data = {"single_7b/plain/"+k:self.records(.1 if k=="C_pred" else .2) for k in variants}
        data["single_7b/plain/G_affine"] = self.records(.11)
        good = summary._group("sims","single_7b","plain",data)
        self.assertEqual(good["static"], "G_affine")
        self.assertTrue(good["go"])
        data["single_7b/plain/P_cap"] = self.records(.095)
        self.assertFalse(summary._group("sims","single_7b","plain",data)["go"])
        data["single_7b/plain/G_affine"] = self.records(.25)
        self.assertEqual(summary._group("sims","single_7b","plain",data,"G_affine")["static"],"G_affine")
        uncertain = {"mean":.05, "positive_seeds":3, "ci95":[-.01, .1]}
        self.assertFalse(summary._pass(uncertain,.01))
        missing = self.records(.1)
        missing.pop(3333)
        with self.assertRaisesRegex(ValueError, "Three complete"):
            summary.paired(missing, intervention="shuffle")

    def test_complete_matrix_tracks_and_costs(self):
        from comor_v2.stage16_pipeline import cells
        def base(root, dataset, directory, assets):
            record = self.records(.25)[1111]
            record["normal"] = {"selection_mae": .25, "Corr": .75}
            return {"T1":record, "T2":record}
        def cell(root, dataset, split, seed, key, directory, assets, reference):
            mae = .1 if key[2]=="C_pred" else .25
            row = self.records(mae)[seed]
            row["normal"] = {"selection_mae":mae,"Corr": .8}
            return row
        costs = {"device":"Fake accelerator", "scope":"test", "methods":{"G/G":{"1":{
            "tokens_per_stream":[{"padded":10,"attended":9}], "standalone_probe":None,
            "peak_allocated_bytes":2**30,"forwards_per_batch":1,"lora_sets":1,"median_ms":2.0,
            "p95_ms":2.5,"examples_per_second":500.}}}, "online_text_features":{"measured":False,"reason":"fixture"}}
        summary.io.ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=summary.io.ROOT) as temp, \
             patch.object(summary, "_base_controls", side_effect=base), patch.object(summary,"_cell",side_effect=cell), \
             patch.object(summary,"_sealed",return_value={}), patch.object(summary,"_member",return_value="fixture"), \
             patch.object(summary.io,"read",return_value=costs):
            json_path, md_path = summary.summarize(Path(temp))
            report = json.loads(json_path.read_text())
            self.assertTrue(report["complete"])
            for dataset, entry in report["datasets"].items():
                self.assertEqual(set(entry["runs"]), {"base/T1","base/T2", *("/".join(k) for k in cells(dataset))})
                self.assertTrue(entry["groups"]["dual_7b/plain"]["go"])
                self.assertEqual("dual_7b/safe" in entry["groups"], dataset=="mosi")
                self.assertTrue(any("text_pair" in key for key in entry["cross_budget"]))
            self.assertIn("500.00", md_path.read_text())

    def test_partial_summary_does_not_consume_unsealed_runs_or_real_test(self):
        summary.io.ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=summary.io.ROOT) as temp:
            root = Path(temp)
            stray = root/"evaluation"/"mosi"/"seed_1111"/"valid"/"dual_7b"/"plain"/"C_pred"
            stray.mkdir(parents=True)
            (stray/"interventions.json").write_text("truncated")
            with patch.dict(sys.modules, {"comor_v2.stage16_pipeline":SimpleNamespace(cells=lambda dataset:[])}):
                files = summary.summarize(root, "valid")
            obj = json.loads(files[0].read_text())
            self.assertFalse(obj["complete"])
            self.assertIn("mosi/valid/1111", obj["datasets"]["mosi"]["missing_tasks"])
            self.assertEqual(obj["datasets"]["mosi"]["groups"],{})
            self.assertFalse((root/"summary_test.json").exists())
            self.assertTrue(files[1].is_file())

if __name__ == "__main__":
    unittest.main()
