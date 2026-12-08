"""CPU-only tests for the preregistered nested readouts and frozen safety projection."""
import json
import unittest

import numpy as np

from comor_v2 import stage16_routing
from comor_v2.stage2 import readout


def table(n=32):
    rng = np.random.default_rng(149)
    t, g = rng.uniform(-.8, .8, size=(2, n))
    p = rng.dirichlet(np.ones(7), size=(n, 3))
    present = rng.random((n, 2)) > .2
    present[-1] = False
    mu = p[:, 2] @ np.linspace(-1., 1., 7)
    r = np.where(present[:, 1], mu - mu[present[:, 1]].mean(), 0.)
    return dict(ids=np.array([f"v{i//2}$_${i}" for i in range(n)]), T1=t, G=g,
                z=.27 + .57 * t + .7 * g + .4 * r, probabilities=p, presence=present,
                quality=rng.uniform(0, 1, (n, 2)))


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = table()
        cls.fits = json.loads(json.dumps(readout.fit_all(cls.t, "mosei"), allow_nan=False))

    def test_complete_matrices_and_archived_solvers(self):
        self.assertEqual(len(readout.method_keys("simsv2")), 16)
        self.assertEqual(len(self.fits), 24)
        self.assertEqual(set(readout.method_keys("mosi")), set(self.fits))
        for key, fit in self.fits.items():
            values, gate = readout.predict(fit, self.t)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.all((gate >= 0) & (gate <= 1)))
            if fit["track"] == "safe":
                raw, expected_gate = readout.predict(self.fits[key.replace("/safe/", "/plain/")], self.t)
                g = self.t["G"]
                expected = np.sign(g)*np.maximum(np.sign(g)*raw, .1*np.abs(g))
                np.testing.assert_array_equal(values, expected)
                np.testing.assert_array_equal(gate, expected_gate)
            if fit["track"] == "plain" and "archived_variant" in fit:
                old = stage16_routing.fit_family(self.t, fit["family"], fit["archived_variant"])
                s, h = stage16_routing.predict(old, self.t)
                np.testing.assert_allclose(values, s)
                np.testing.assert_allclose(gate, h)

    def test_objective_nested_restrictions_and_absent_visual(self):
        losses = {}
        for row, free in (("single_7b/G_affine", "ba"), ("single_7b/G_cal", "bac"),
                          ("dual_7b/S_static", "w"), ("dual_7b/U_noV", "bwa"),
                          ("dual_7b/U_four", "bwac")):
            family, name = row.split("/")
            fit = self.fits[f"{family}/plain/{name}"]
            score, h = readout.predict(fit, self.t)
            np.testing.assert_array_equal(h, fit["w"])
            np.testing.assert_array_equal(readout.predict(fit, self.t, .99)[0], score)
            self.assertEqual(set(fit["trainable"]), set(free))
            for p in set("bwac") - set(free):
                self.assertEqual(fit[p], 0.)
            residual = score - self.t["z"]
            value = np.mean(np.where(abs(residual)<.1, 5*residual**2, abs(residual)-.05))
            value += .005*(fit["a"]**2 + fit["c"]**2)
            self.assertAlmostEqual(value, fit["certificate"]["objective"], places=12)
            losses[name] = value
        self.assertLessEqual(losses["U_four"], min(losses["G_cal"], losses["U_noV"])+1e-9)
        self.assertLessEqual(losses["U_noV"], losses["S_static"]+1e-9)
        fit = self.fits["single_7b/plain/G_cal"]
        changed = self.t["probabilities"].copy()
        changed[-1, 2] = np.nan
        partial = dict(G=self.t["G"], probabilities=changed, presence=self.t["presence"])
        s, _ = readout.predict(fit, partial)
        self.assertAlmostEqual(s[-1], fit["b"] + (1+fit["a"])*self.t["G"][-1])
        self.assertAlmostEqual(fit["visual_center"], (self.t["probabilities"][self.t["presence"][:,1],2]
                                                    @ np.linspace(-1., 1., 7)).mean())

    def test_static_bounds_zero_anchor_and_input_dependencies(self):
        for w, ratio in [(0, -1.), (1, 2.)]:
            t = dict(self.t, z=self.t["G"] + ratio*(self.t["T1"] - self.t["G"]))
            self.assertAlmostEqual(readout._fit_nested(t, "S_static")["w"], w)
        changed = dict(self.t, G=np.zeros(len(self.t["G"])))
        for key, f in self.fits.items():
            if f["track"] == "safe":
                self.assertTrue(np.all(readout.predict(f, changed, .01)[0] == 0.))
        np.testing.assert_array_equal(readout.predict(self.fits["base/plain/T"], {"T1":self.t["T1"]})[0],
                                      self.t["T1"])
        readout.predict(self.fits["single_7b/plain/G_affine"], {"G": self.t["G"]})


if __name__ == "__main__":
    unittest.main()
