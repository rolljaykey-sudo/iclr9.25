"""Synthetic CPU checks for fold-local features, safety, convex fits and their certificates."""
import json
import unittest

import numpy as np

from comor_v2.stage16_features import features, fit_stats, safety_floor, segment
from comor_v2.stage16_routing import fit_family, predict, variants


def table(n=49):
    rng=np.random.default_rng(875)
    low,err=rng.normal(0,.48,(2,n))
    p = rng.dirichlet(np.ones(7),size=(n,3))
    t={"ids":np.array([f"x{i}" for i in range(n)]), "T1":low, "T2":low+err,
       "G":low+.7*err, "quality":rng.random((n,2)),"presence":rng.random((n,2))>.18,
       "probabilities":p}
    t["z"]=low + .7*err*(.15+.67*(p[:,0,1]>.1))+.03*rng.normal(size=n)
    return t


class Routing16Tests(unittest.TestCase):
    def test_bounded_features_mask_and_fold_moments(self):
        row=table()
        row["presence"][0]=[True,True]
        p=row["probabilities"]
        p[0]=0.
        p[0,0,-1]=1.
        p[0,1:,0]=1.
        train=fit_stats(row,"dual_7b","C_pred")
        for var,k in (("E_score",6),("P_pred",18),("P_cap",20),("C_pred",20)):
            x=features(row,var,train,row["T1"],row["G"])
            self.assertEqual(x.shape,(len(p),k))
            self.assertLessEqual(np.max(np.abs(x)),1.)
            self.assertTrue(np.all(x[~row["presence"][:,0],6:12]==0))
            if var=="P_cap":
                np.testing.assert_allclose(x[:,-2],x[:,7]**2)
                np.testing.assert_allclose(x[:,-1],x[:,13]**2)
            if var=="C_pred":
                self.assertGreater(x[0,-2],.99)
                self.assertTrue(np.all(x[~row["presence"].all(1),-2:]==0))
        row["probabilities"][~row["presence"][:,0],1,:]=np.nan
        self.assertEqual(fit_stats(row,"dual_7b","C_pred"), train)

    def test_all_families_finite_json_and_no_inference_labels(self):
        row=table()
        unlabeled={k:v for k,v in row.items() if k!="z"}
        for fam in ("dual_7b","text_pair","single_7b"):
            for var in variants(fam):
                with self.subTest(family=fam,variant=var):
                    fit=fit_family(row,fam,var)
                    scores,gate=predict(json.loads(json.dumps(fit,allow_nan=False)),unlabeled)
                    self.assertTrue(np.isfinite(scores).all())
                    self.assertTrue(np.all((gate>=0)&(gate<=1)))
                    self.assertAlmostEqual(np.mean(gate),fit["train_mean_gate"],places=10)
                    self.assertLessEqual(np.sum(np.abs(fit["theta"])),min(fit["b"],1-fit["b"])+1e-8)
                    if fit["certificate"]["solver"]=="highs_two_stage":
                        self.assertLessEqual(fit["certificate"]["gap"],2e-8)
                    if fit["certificate"]["solver"]=="slsqp_huber_dual":
                        self.assertLessEqual(fit["certificate"]["gap"],2e-6)
                        self.assertLessEqual(fit["certificate"]["dual_bound"],fit["certificate"]["objective"]+1e-8)

    def test_raw_and_protected_segments_retain_recipient_safety(self):
        t=table(8)
        t["T1"]=np.array([-1.,.8,-.1,0.,0.,-2.,.1,.6])
        t["G"]=np.array([.2,-.8,-.3,-.1,0.,0.,.1,-1.])
        expected=np.array([1.02/1.2,.55,0.,.1,1.,1.,0.,.7/1.6])
        np.testing.assert_allclose(safety_floor(t["T1"],t["G"]),expected)
        fit=fit_family(t,"dual_7b","C_pred",protected=True)
        gate=np.linspace(0.,1.,8)[::-1]
        score,returned=predict(fit,t,gate)
        np.testing.assert_array_equal(gate,returned)
        np.testing.assert_allclose(score,t["T1"]+(expected+(1-expected)*gate)*(t["G"]-t["T1"]))
        for forced in (0.,.5,1.):
            scores,_=predict(fit,t,forced)
            np.testing.assert_array_equal(scores[t["G"]==0.], 0.)

    def test_weighted_median_ties_and_degenerate_lp(self):
        t=table(4)
        t.update(T1=np.zeros(4),G=np.ones(4),z=np.array([0.,.25,.75,1.]))
        self.assertEqual(fit_family(t,"dual_7b","S_static")["b"],.5)
        t["z"]=np.full(4,2.)
        self.assertEqual(fit_family(t,"dual_7b","S_static")["b"],1.)
        t["T1"]=t["G"].copy()
        fit=fit_family(t,"dual_7b","P_pred")
        self.assertEqual(fit["b"],.5)
        self.assertEqual(sum(abs(v) for v in fit["theta"]),0.)

    def test_text_controls_require_only_text_and_no_av(self):
        t=table()
        only={k:t[k] for k in ("ids","z","T1","T2")}
        only["probabilities"]=t["probabilities"][:,:1]
        for var in ("Text_only","E_score"):
            baseline=fit_family(only,"text_pair",var)
            np.testing.assert_allclose(predict(baseline,only)[0],predict(baseline,t)[0])

    def test_single_centering_uncentered_round6_and_absence(self):
        t=table()
        means=fit_stats(t,"single_7b","S_static")
        lo,hi=segment(t,"single_7b",means)
        self.assertAlmostEqual(float((hi-lo).mean()),0.)
        fit=fit_family(t,"single_7b","C_pred")
        off,_=predict(fit,t,0)
        on,_=predict(fit,t,1)
        np.testing.assert_allclose(on-off,hi-lo,atol=1e-12)
        idx=~t["presence"][:,1]
        np.testing.assert_array_equal(on[idx],off[idx])
        legacy=fit_family(t,"single_7b","G_plus_V_round6")
        a,c=legacy["coefs"]
        mu=t["probabilities"][:,2]@np.linspace(-1,1,7)
        expected=legacy["intercept"]+(1+a)*t["G"]+c*t["presence"][:,1]*mu
        np.testing.assert_allclose(predict(legacy,t)[0],expected)
        np.testing.assert_allclose(predict(legacy,t,0)[0],predict(legacy,t,1)[0])


if __name__=="__main__":
    unittest.main()
