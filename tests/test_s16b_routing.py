"""Stage 1.6B synthetic source-video folds; no GPU or model weights."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from comor_v2.stage16b import routing as router


def sample():
    rng = np.random.default_rng(606)
    n = 25
    t = rng.uniform(-.8, .8, n)
    m = np.clip(t+rng.normal(0., .5, n), -1., 1.)
    return {"ids": [f"v{i//5}$_${i}" for i in range(n)], "fold": np.arange(n)//5,
            "t": t, "m": m, "z": np.clip(.3*t+.7*m+rng.normal(0., .1,n),-1.,1.),
            "probabilities": rng.dirichlet(np.ones(7), size=(n,3)),
            "presence": rng.random((n,2))>.2, "quality":rng.uniform(size=(n,2))}


class RoutingBTests(unittest.TestCase):
    def test_protection_under_forced_actions_and_same_side_endpoints(self):
        t = np.array([-1.,1.,-1.,.1,0.,.5])
        m = np.array([.4,-.7,.5,.9,.1,0.])
        mt = np.array([-.9,.2,.4,.05,.1,.3])
        lo, hi = router.endpoints("safe_m", t, m, mt)
        np.testing.assert_allclose(lo[:2], [.04,-.07])
        np.testing.assert_allclose(hi[:2], [.04,-.07])
        for g in (0.,.3,1.):
            out = (1.-g)*lo+g*hi
            self.assertTrue(np.all(out*np.sign(m) >= .1*np.abs(m) - 1e-14))
            self.assertEqual(out[-1],0.)
        slo,shi = router.endpoints("safe_tilde",t,m,mt)
        for g in (0.,.3,1.):
            np.testing.assert_array_equal(np.sign((1.-g)*slo+g*shi),np.sign(mt))

    def test_group_partition_and_held_label_isolation(self):
        data = sample()
        group = router._validate_train(data)
        train = router._subset(data,group!=3)
        held = router._subset(data,group==3)
        first = router._fold_parts(train,held)
        second = router._fold_parts(train,dict(held,z=held["z"]+88.,m=held["m"]+2.))
        self.assertEqual(first["calibration"],second["calibration"])
        self.assertEqual(first["stats"],second["stats"])
        for k in router.ROUTES:
            self.assertEqual(first["x"][k][2],second["x"][k][2])
            np.testing.assert_array_equal(first["x"][k][0],second["x"][k][0])
        invalid = dict(data,fold=data["fold"].copy())
        invalid["fold"][0] = 3
        with self.assertRaisesRegex(ValueError,"multiple folds"):
            router._validate_train(invalid)

    def test_feature_width_constant_columns_and_unclipped_values(self):
        tr = np.array([[1.,2.],[1.,4.]])
        standard = router._standard(tr)
        projected = router._transform(np.array([[99.,99.]]),standard)
        np.testing.assert_allclose(projected,[[0.,96.]])
        data = sample()
        coords = router._coords(data,router._calibrate(data))
        for variant,dim in zip(router.ROUTES,(0,6,12,18,20,20)):
            self.assertEqual(router._x(*coords[:3],coords[3],variant).shape,(len(tr)*0+25,dim))
        p = router._x(*coords[:3],coords[3],"P_pred")
        v = router._x(*coords[:3],coords[3],"V_corrob")
        np.testing.assert_allclose(v,np.column_stack([p[:,:6],p[:,12:]]))

    def test_full_refit_and_label_free_roundtrip(self):
        d = sample()
        # Equal expert scores make every lambda tie; select the simpler, infinite penalty.
        d["t"] = d["m"].copy()
        d["z"] = d["m"].copy()
        with patch.object(router, "LAMBDAS",(.01,np.inf)):
            fits = router.fit_routes(d,"mosi")
        unlabeled = {k:v for k,v in d.items() if k not in ("fold","ids","z")}
        self.assertEqual(len(fits),21)
        for key,fit in fits.items():
            reloaded = json.loads(json.dumps(fit,allow_nan=False))
            score,g = router.predict(reloaded,unlabeled)
            np.testing.assert_allclose(router.predict(reloaded,unlabeled,g)[0],score)
            self.assertAlmostEqual(g.mean(),fit["train_mean_gate"])
            if fit["variant"] in router.ROUTES:
                self.assertEqual(fit["lambda_selected"],"inf")
                self.assertEqual(fit["fold_sizes"],[5]*5)
                self.assertEqual(len(fit["fold_preprocessing"]),5)
            else:
                np.testing.assert_array_equal(router.predict(fit,unlabeled,.25)[0],score)

    def test_native_mae_convention(self):
        scores, labels = np.array([2.,-.5]), np.array([1.,0.])
        np.testing.assert_allclose(router._native_errors("sims",scores,labels),[0.,.5])
        np.testing.assert_allclose(router._native_errors("mosi",scores,labels),[3.,1.5])


if __name__ == "__main__":
    unittest.main()
