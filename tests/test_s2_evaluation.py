"""CPU synthetic paired interventions, native metrics, and release boundary checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from comor_v2.evaluation import paired_video_interval
from comor_v2.stage2 import evaluation as ev
from comor_v2.stage2 import readout
from test_s2_readout import table


class EvaluationTests(unittest.TestCase):
    def test_paired_outputs_and_safe_swapped_anchor(self):
        t = table(22)
        fits = readout.fit_all(t, "mosei")
        donors, perms = ev.donor_plans(t, "mosei", "valid")
        rev = {k:v[::-1] for k,v in t.items()}
        rdonors, rperms = ev.donor_plans(rev, "mosei", "valid")
        for a, b in ((donors, rdonors), (perms, rperms)):
            np.testing.assert_array_equal(t["ids"][a], rev["ids"][b][:, ::-1])
        # A synthetic multimodal forward combines recipient text and donor A/V.
        scores = .13*t["T1"] + .88*t["G"][donors]
        scores[:, 0] = 0.
        with tempfile.TemporaryDirectory() as tmp:
            paths = ev.evaluate_tables(t, fits, "mosei", 1111, "valid", tmp, donors=donors,
                                       donor_scores=scores, permutations=perms)
            report = json.loads(paths[0].read_text())
            with np.load(paths[1]) as clips, np.load(paths[2]) as swapped:
                np.testing.assert_array_equal(clips["labels"], 3.*t["z"])
                np.testing.assert_array_equal(swapped["swapped_G"], scores)
                for key, row in report["rows"].items():
                    normal = clips[key+"/prediction"]
                    for kind in ev.KINDS:
                        delta = clips[key+"/"+kind]
                        if kind != "mean_gate":
                            rep = swapped[key+"/"+kind]
                            expected = (abs(rep-clips["labels"]) - abs(normal-clips["labels"])).mean(axis=0)
                            np.testing.assert_allclose(delta, expected, atol=1e-12)
                        ci = paired_video_interval(clips["ids"], delta, 2026)
                        found = row["paired_control_minus_normal"][kind]
                        np.testing.assert_allclose(found["ci95"], ci["ci95"], atol=1e-12)
                        self.assertAlmostEqual(found["mean"], ci["mean"])
                        if key == "base/plain/T" or (kind in ("mean_gate", "gate_shuffle")
                                                     and "archived_variant" not in fits[key]):
                            np.testing.assert_array_equal(delta, 0.)
                    if "/safe/" in key:
                        s = swapped[key+"/av_frozen_gate"]
                        np.testing.assert_array_equal(s[:, 0], 0.)
                        self.assertTrue(np.all(np.sign(scores)*s >= .3*np.abs(scores)-1e-12))
            self.assertEqual(set(report["rows"]), set(fits))

    def test_invalid_plans_missing_forwards_and_release_guard(self):
        t = table()
        fits = readout.fit_all(t, "simsv2")
        donors, perms = ev.donor_plans(t, "simsv2", "valid")
        with self.assertRaisesRegex(ValueError, "forwards"):
            ev.evaluate_tables(t, fits, "simsv2", 1111, "valid", "/unused", donor_scores=None)
        donors[0] = np.arange(len(t["ids"]))
        with self.assertRaisesRegex(ValueError, "self-donors"):
            ev.evaluate_tables(t, fits, "simsv2", 1111, "valid", "/unused", donors=donors,
                               donor_scores=t["G"][donors], permutations=perms)
        # Denied test access must precede loading prepared inputs, labels, probes or experts.
        with patch("comor_v2.stage2.pipeline.require_release", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                ev.eval_task("/unused", "mosei", 1111, "test", "/unused")

    def test_disk_oof_roles_and_exact_forward_count(self):
        from comor_v2.stage2.data import grouped_plan
        from comor_v2.stage2.prepare import CACHE_SCHEMA
        from comor_v2.stage2 import experts

        t = table(26)
        with tempfile.TemporaryDirectory() as tmp:
            root, ds = Path(tmp), "simsv2"
            cohort = root / ds
            (cohort / "probe").mkdir(parents=True)
            (cohort / "prepare").mkdir()
            n = len(t["ids"])
            (cohort/"prepare/manifest.json").write_text(json.dumps(
                {"schema": CACHE_SCHEMA, "splits": {k: {"rows": n} for k in ("train", "valid")}}))
            for split in ("train", "valid"):
                part = cohort / "prepare" / split
                part.mkdir()
                (part/"ids.json").write_text(json.dumps(t["ids"].tolist()))
                (part/"transcripts.json").write_text(json.dumps(["x"]*n))
                np.save(part/"M.npy", t["z"])
                np.savez(cohort / "probe" / (split+".npz"),
                         **{k:t[k] for k in ("ids","probabilities","quality","presence")})
            for role, key in (("T","T1"), ("G","G")):
                for k, item in enumerate(grouped_plan(t["ids"])):
                    idx = item["outer_held"][::-1]
                    dst = cohort / "oof" / role / str(k)
                    dst.mkdir(parents=True)
                    np.savez(dst/"held.npz", ids=t["ids"][idx], scores=t[key][idx])
            fits_path, = readout.fit_task(root, ds, cohort/"fits")
            actual = json.loads(fits_path.read_text())["fits"]
            self.assertEqual(set(actual), set(readout.method_keys(ds)))
            forwards = []
            class Toy:
                def __init__(self, root, ds, role, seed, split):
                    self.ids = t["ids"]
                    self.role = role

                def predict(self, indices=None, *, donors=None):
                    forwards.append((self.role, donors is not None))
                    if donors is not None:
                        return .1*t["T1"] + .8*t["G"][donors]
                    return t["G" if self.role=="G" else "T1"]
            with patch.object(experts, "Predictor", Toy):
                paths = ev.eval_task(root, ds, 1111, "valid", cohort/"results")
            self.assertTrue(all(p.exists() for p in paths))
            self.assertEqual(forwards, [("T",False),("G",False)] + [("G",True)]*5)
            np.savez(cohort/"oof/G/2/held.npz", ids=t["ids"][:1], scores=t["G"][:1])
            with self.assertRaisesRegex(ValueError, "grouped held"):
                readout.fit_task(root, ds, cohort/"badfit")


if __name__ == "__main__":
    unittest.main()
