"""CPU-only metric, intervention, post-hoc and go/no-go regression checks."""
import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from comor_v2.evaluation import (attach_reference, compare_reference, gate_permutation, metrics,
                                 paired_video_interval, post_evaluate)
from comor_v2.posthoc import report_sims
from scripts.aggregate_stage1 import _thresholds, summarize


class FixtureModel(torch.nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant

    def compute_gates(self, batch, presence):
        g = batch["signal"] if self.variant != "G" else torch.full_like(batch["signal"], 0.5)
        return g * presence

    def forward(self, batch, presence=None, gate_override=None):
        g = self.compute_gates(batch, presence) if gate_override is None else gate_override * presence
        z = batch["text"] + (g * batch["signal"]).sum(1)
        return {"z_hat": z, "gates": g, "polarity": z}


def loaders():
    def make(start):
        batches = []
        for i in range(0, 6, 2):
            signal = torch.tensor([[.1+i*.09,.8-i*.08],[.25+i*.1,.2+i*.1]])
            j = torch.arange(i, i+2)
            batches.append({"id": [f"v{x}" + "$_$" + str(y) for x, y in zip([0,1], j.tolist())],
                            "labels": torch.tensor([-.5,.5]), "text": torch.tensor([-.6,.1]),
                            "signal": signal+start, "presence": torch.stack([j != 3, j % 2 == 0], 1)})
        return batches
    return {"train": make(.1), "valid": make(0), "test": make(.03)}


class EvaluationTest(unittest.TestCase):
    def test_metrics_conventions(self):
        m = metrics("mosi", [-1,0,1,1], [0,0,0,3])
        self.assertEqual(m["Has0_acc_2"], .75)
        self.assertAlmostEqual(m["Non0_acc_2"], .6667, places=4)
        self.assertAlmostEqual(m["Non0_F1_score"], .6667, places=4)
        self.assertIsNone(metrics("mosi", [1,1], [0,0])["Corr"])
        sims = metrics("sims", [-1,0,0.1,.7,1], [-9,0,.1,.7,9])
        for k in ("Mult_acc_2","Mult_acc_3","Mult_acc_5","F1_score"):
            self.assertEqual(sims[k], 1)
        self.assertEqual(sims["MAE"], 0.)
        m = metrics("mosi", [1.], [1.00004])
        self.assertEqual(m["MAE"], 0)
        self.assertGreater(m["selection_mae"], 0)

    def test_all_scores_against_upstream_fixture(self):
        # Snapshot from Qwen's utils/metricsTop.py in the local experiment.
        y = [-1.,-.7,-.4,-.1,-.0001,0,.0001,.1,.4,.7,1.,3.,-3.]
        p = [-2.,-.699,.401,0,.1,-.03,0,.101,.4,.69,5.,-.7,-3.]
        expected = {
            "mosi": dict(Has0_acc_2=.6154, Has0_F1_score=.6107, Non0_acc_2=.6667, Non0_F1_score=.6667,
                         Mult_acc_5=.7692, Mult_acc_7=.7692, MAE=.7494999766349792, Corr=.5109),
            "sims": dict(Mult_acc_2=9/13, F1_score=9/13, Mult_acc_2_weak=4/7, MAE=.21101538836956024,
                         Corr=.6525508544734285, Mult_acc_3=9/13, Mult_acc_5=8/13, R_squre=.3322136917617774),
        }
        for dataset, reference in expected.items():
            actual = metrics(dataset, y, p)
            self.assertEqual(set(reference), set(actual) - {"selection_mae"})
            for key, value in reference.items():
                self.assertAlmostEqual(actual[key], value, places=8, msg=f"{dataset}/{key}")

    def test_stratified_joint_shuffle_and_gate_join(self):
        rows = [dict(id=str(i),present_a=1,present_v=i%2) for i in range(25)]
        donors = gate_permutation(rows, np.random.default_rng(1111))
        self.assertEqual(set(donors), set(donors.values()))
        self.assertTrue(all(int(i)%2 == int(d)%2 for i,d in donors.items()))
        self.assertTrue(any(abs(int(i)-int(d))>4 for i,d in donors.items()))
        self.assertEqual(donors, gate_permutation(list(reversed(rows)), np.random.default_rng(1111)))
        rows = [dict(id=str(i),label=.5,present_a=1,present_v=i%2,gate_a=1-i/10,gate_v=.5)
                for i in range(5)]
        ref = [dict(id=str(i),label=.5,present_a=1,present_v=i%2,u_a=i,u_v=i,
                    u_a_official=-i,u_v_official=i) for i in reversed(range(5))]
        c = compare_reference(rows, ref)
        self.assertAlmostEqual(c["a"]["spearman"], -1)
        self.assertAlmostEqual(c["a"]["official_spearman"], 1)
        self.assertIsNone(c["v"]["spearman"])
        self.assertIsNone(c["mean_spearman"])
        self.assertEqual(c["v"]["n"], 2)
        with self.assertRaises(ValueError):
            compare_reference(rows, ref[:-1])
        ci = paired_video_interval(["a$_$1","a$_$2","b$_$3"], [1.,1.,-1.])
        self.assertEqual(ci["videos"], 2)
        self.assertEqual(ci["ci95"], [-1., 1.])
        self.assertAlmostEqual(ci["mean"], 1/3)

    def test_end_to_end_and_deferred_reference(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            root = Path(d)
            cr = root/"mosi/lora/C/seed_1111"
            gr = root/"mosi/lora/G/seed_1111"
            data = loaders()
            post_evaluate(FixtureModel("C"), data, "mosi","C",3.,cr,1111,shuffles=20,comparison_key="fixture")
            self.assertFalse((cr/"valid/utility_correlation.json").exists())
            g = post_evaluate(FixtureModel("G"), data, "mosi","G",3.,gr,1111,shuffles=20,comparison_key="fixture")
            self.assertAlmostEqual(g["valid"]["shuffle_delta_mae"], 0)
            self.assertEqual(g["train_gate_means"], [.5,.5])
            with (gr/"valid/g_reference.csv").open() as f:
                refs = list(csv.DictReader(f))
            for r in refs:
                self.assertAlmostEqual(float(r["u_a"])+float(r["u_v"]),
                                       (abs(float(r["label"])-float(r["T"]))-abs(float(r["label"])-float(r["TAV"])))/3)
                if int(r["present_v"]) == 0:
                    self.assertAlmostEqual(float(r["u_v"]), 0)
            self.assertTrue((cr/"test/utility_correlation.json").is_file())
            self.assertEqual(len(list((cr/"test").glob("shuffle_*.csv"))),20)
            agg = summarize(root)
            self.assertEqual(agg["completed_runs"], 2)
            self.assertEqual(agg["status"], "pending")
            self.assertTrue((root/"stage1_summary.md").is_file())
            m = json.loads((gr/"evaluation.json").read_text())
            m["comparison_key"]="incompatible"
            (gr/"evaluation.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"comparison_key"):
                attach_reference(cr)

    def test_posthoc_strata(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            root = Path(d)
            data = loaders()
            ids = sum((b["id"] for b in data["test"]), [])
            for batch in data["test"]:
                batch["text"] += 2.
            split = {"id":ids, "regression_labels":[-.5,.5]*3, "regression_labels_T":[-1,1,1,1,0,1],
                     "regression_labels_A":[1,-1,1,1,1,1],"regression_labels_V":[1,1,-1,1,-1,1]}
            raw = root/"data.pkl"
            with raw.open("wb") as f:
                pickle.dump({"test":split},f)
            run = root/"sims/lora/G/seed_1111"
            post_evaluate(FixtureModel("G"),data,"sims","G",1,run,1111,data_path=raw,shuffles=2)
            with (run/"test/g_reference.csv").open() as f:
                refs = list(csv.DictReader(f))
            self.assertTrue(any(abs(float(r["u_a"])-float(r["u_a_official"])) > 1e-5 for r in refs))
            for r in refs:
                e_t = abs(float(r["label"])-np.clip(float(r["T"]), -1, 1))
                e_tav = abs(float(r["label"])-np.clip(float(r["TAV"]), -1, 1))
                self.assertAlmostEqual(float(r["u_a_official"])+float(r["u_v_official"]), e_t-e_tav)
            groups = json.loads((run/"test/posthoc_sims.json").read_text())["groups"]
            self.assertEqual([groups[k]["n"] for k in ("av_against_text","single_source_deviation","unanimous","neutral_present")],[1,2,2,1])
            cr = root/"sims/lora/C/seed_1111"
            post_evaluate(FixtureModel("C"),data,"sims","C",1,cr,1111,data_path=raw,shuffles=2)
            paired = json.loads((cr/"test/posthoc_sims_paired.json").read_text())
            self.assertEqual(paired["groups"]["single_source_deviation"]["n"], 2)
            with self.assertRaises(ValueError):
                report_sims(raw,run/"valid",2)

    def test_go_uses_valid_only_and_no_constant_gate_credit(self):
        records = {}
        for s in (1111,2222,3333):
            for v,mae in [("T",.55),("G",.54),("P",.53),("C",.50)]:
                records["mosi","lora",v,s] = {
                    "comparison_key":str(s),"protocol_key":"same","shuffles":20,"valid":{"normal":{"selection_mae":mae,"Non0_F1_score":.92},
                                                             "shuffle_delta_mae":.01},
                    "test":{"selection_mae":100}, "correlation":{"valid":{"mean_spearman":.12}}}
        self.assertEqual(_thresholds(records,"mosi",(1111,2222,3333),"lora")["status"], "go")
        records["mosi","lora","C",3333]["correlation"]["valid"]["mean_spearman"] = None
        self.assertEqual(_thresholds(records,"mosi",(1111,2222,3333),"lora")["status"], "no-go")
        for v in ("T","G","P","C"):
            records["mosi","lora",v,3333]["protocol_key"] = "different"
        with self.assertRaisesRegex(ValueError, "Across-seed"):
            _thresholds(records,"mosi",(1111,2222,3333),"lora")
