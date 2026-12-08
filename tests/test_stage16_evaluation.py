"""Small, real sequence interventions and stage-boundary tests on CPU."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from comor_v2 import stage16_evaluation as ev
from comor_v2.evaluation import _read_csv, metrics


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.pairs = []

    def forward(self,batch):
        self.calls += 1
        v = torch.arange(len(batch["id"]))
        al,vl = batch["audio_lengths"],batch["vision_lengths"]
        self.pairs.extend(zip(batch["text"].tolist(), al.tolist(), vl.tolist()))
        a = batch["audio"][v, (al-1).clamp_min(0), 0] * (al>0)
        b = batch["vision"][v, (vl-1).clamp_min(0), 0] * (vl>0)
        score = batch["text"] / 100 + a*.03 - b*.02
        return {"z_hat":score,"gates":batch["presence"].float()}


def fixture():
    ids = [f"source{i//2}$_${i}" for i in range(8)]
    presence = np.ones((8,2),bool)
    presence[-2:,1] = False
    scale = 3.
    labels = np.asarray([-1.,.2,1.,.3,-.1,1.,0.,1.],dtype=np.float32)
    prob = torch.zeros(8,3,7)
    for i in range(8):
        prob[i,0,i%7] = 1
        prob[i,1,(i+3)%7] = 1
        prob[i,2,(i+6)%7] = 1
    quality = torch.arange(16).reshape(8,2)/16
    al = np.arange(1,9)
    vl = np.arange(9,1,-1)*presence[:,1]
    def loader(split,recipe,seed,indices=None):
        selection = list(range(8)) if indices is None else list(indices)
        result = []
        for j in range(0,len(selection),2):
            ix = selection[j:j+2]
            x = lambda i,n,sign: torch.full((max(1,int(n)),1),float(sign*i+int(n)))
            result.append(dict(id=[ids[i] for i in ix], text=torch.tensor([10+i for i in ix]),
                labels=torch.tensor(labels[ix]),presence=torch.tensor(presence[ix]),
                audio=pad_sequence([x(i,al[i],1) for i in ix],batch_first=True,padding_value=900.),
                vision=pad_sequence([x(i,vl[i],-1) for i in ix],batch_first=True,padding_value=-900.),
                audio_lengths=torch.from_numpy(al[ix]),vision_lengths=torch.from_numpy(vl[ix]),
                probabilities=prob[ix],quality=quality[ix]))
        return result
    ctx = SimpleNamespace(loader=loader,spec=SimpleNamespace(scale=scale))
    model = Toy()
    g = torch.cat([model(b)["z_hat"] for b in loader("valid",{},1111)]).numpy().astype(np.float64)
    table = dict(ids=ids,z=labels.astype(np.float64)/scale,presence=presence,probabilities=prob.numpy(),
                 quality=quality.numpy(),T1=np.linspace(-.5,.5,8),T2=np.linspace(.4,-.3,8),G=g)
    return table,ctx


class Evaluation16Tests(unittest.TestCase):
    def setUp(self):
        temp = ev.io.checked(ev.io.ROOT/".runtime"/"tmp")
        temp.mkdir(parents=True,exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_derangements_by_id_and_presence(self):
        ids = ["a","i","t","g","x","y","p"]
        p = np.asarray([[1,1]]*4+[[1,0]]*2+[[0,0]])
        plans = ev.paired_permutations(ids,p,"sims","valid","av",5)
        reverse = ev.paired_permutations(ids[::-1],p[::-1],"sims","valid","av",5)
        for d,reversed_d in zip(plans,reverse):
            np.testing.assert_array_equal(p[d],p)
            self.assertEqual(set(range(len(ids))),set(d))
            self.assertEqual((d==np.arange(len(ids))).tolist(),[False]*6+[True])
            self.assertEqual([ids[i] for i in d], [ids[::-1][i] for i in reversed_d][::-1])
        self.assertTrue(any(abs(d[0])>=2 for d in plans))

    def test_actual_donor_forward_preserves_text_label_and_padding_lengths(self):
        t,ctx = fixture()
        loader = ctx.loader
        index = np.array([5,4,3,2,1,0,7,6])
        model = Toy()
        displaced = ev.swapped_g_scores(model,loader("valid",{},1),loader("valid",{},1,index),t["ids"],index)
        vals = [(.01*(10+i)+.03*(2*d+1)-.02*((9-2*d) if d<6 else 0)) for i,d in enumerate(index)]
        np.testing.assert_allclose(displaced,vals,atol=1e-7)
        self.assertEqual(model.pairs,[(10+i,1+d,(9-d) if d<6 else 0) for i,d in enumerate(index)])
        fresh = ev.donor_table(t,index,displaced)
        np.testing.assert_array_equal(fresh["probabilities"][:,0],t["probabilities"][:,0])
        np.testing.assert_array_equal(fresh["probabilities"][:,1:],t["probabilities"][index,1:])
        np.testing.assert_array_equal(fresh["quality"],t["quality"][index])
        for key in ("z","T1","T2"):
            np.testing.assert_array_equal(fresh[key],t[key])
        with self.assertRaisesRegex(ValueError,"Misaligned"):
            ev.swapped_g_scores(model,loader("valid",{},1),loader("valid",{},1),t["ids"],index)

    def test_export_caches_g_across_variants_and_exports_replicate_deltas(self):
        table,ctx = fixture()
        model = Toy()
        rec = {"G":{"checkpoint_sha256":"same"},"T1":{"seed":1111},"T2":{"seed":2222}}
        parameters = dict(b=.5,train_mean_gate=.46,stats={"mean":[0.]*3,"scale":[.3]*3,"d_scale":.2},
                          protected=False)
        dynamic = dict(parameters, family="dual_7b",variant="P_pred",theta=[0.]*18)
        dynamic["theta"][10] = .48  # quality of donor audio in the pair features
        text = dict(parameters, family="dual_7b",variant="T",b=0.,train_mean_gate=0.)
        kwargs = {(f["family"],"plain",f["variant"]):f for f in (dynamic,text)}
        with patch.object(ev,"_deployment_table",return_value=(table,rec)), \
             patch.object(ev,"restore_base",return_value=(model,"same")):
            outputs = ev.evaluate_task(self.root,"mosi",1111,"valid",ctx,{"recipe":{}},kwargs)
        self.assertEqual(model.calls,5*4)
        self.assertTrue(all(p.is_file() for p in outputs))
        out = self.root/"evaluation"/"mosi"/"seed_1111"/"valid"
        self.assertEqual(len(_read_csv(out/"donor_g.csv")),5*8)
        dyn = out/"dual_7b"/"plain"/"P_pred"
        rows = _read_csv(dyn/"predictions.csv")
        s = json.loads((dyn/"interventions.json").read_text())
        self.assertAlmostEqual(np.mean([float(r["shuffle_error_delta"]) for r in rows]),s["gate_shuffle_delta_mae"])
        self.assertEqual(s["paired_control_minus_normal"]["av_recomputed_gate"]["videos"],4)
        self.assertEqual(len(_read_csv(dyn/"gate_shuffle.csv")),20*8)
        swap = _read_csv(dyn/"av_swap.csv")
        by_id = {r["id"]:r for r in rows}
        self.assertTrue(any(r["recomputed_gate"]!=r["frozen_gate"] for r in swap))
        self.assertTrue(all(r["frozen_gate"]==by_id[r["id"]]["gate"] for r in swap))
        control = json.loads((out/"dual_7b"/"plain"/"T"/"interventions.json").read_text())
        self.assertEqual(control["av_recomputed_gate_delta_mae"],0.)

    def test_release_required_before_any_expert_or_context_access(self):
        with patch.object(ev.io,"require_release",side_effect=PermissionError("test locked")) as guard, \
             patch.object(ev,"_deployment_table",side_effect=AssertionError("premature label or export access")):
            with self.assertRaisesRegex(PermissionError,"locked"):
                ev.evaluate_task(self.root,"mosi",1111,"test",None,{}, {},unlock_test=False)
        guard.assert_called_once_with(self.root,"mosi",False)

    def test_uncommitted_test_uses_read_only_checkpoint_and_valid_is_id_bound(self):
        t,ctx = fixture()
        labels=t["z"]*ctx.spec.scale
        lock={"sources":{"source":"fixed"},"recipe_key":"key","recipe":{}}
        record = dict(lock,checkpoint_sha256="sha",
                      best_valid_mae=metrics("mosi",labels,t["G"]*ctx.spec.scale)["selection_mae"])
        test = self.root/"legacy"/"test"
        test.mkdir(parents=True)
        orphan = test/"normal_predictions.csv"
        orphan.write_text("orphan")
        with patch.object(ev.archive,"base_dir",return_value=test.parent), \
             patch.object(ev.archive,"check_base",return_value=record), \
             patch.object(ev,"restore_base",return_value=(Toy(),"sha")):
            got,metadata = ev._expert(ctx,lock,"mosi",1111,"test","T",t["ids"],labels,t["presence"])
            np.testing.assert_allclose(got,t["G"],atol=1e-6)
            self.assertEqual(list(test.iterdir()),[orphan])
            self.assertEqual(orphan.read_text(),"orphan")
            self.assertIn("read-only",metadata["source"])
            rows=[dict(id=i,label=labels[k],prediction=t["G"][k]*3,
                    present_a=int(t["presence"][k,0]),present_v=int(t["presence"][k,1])) for k,i in enumerate(t["ids"])]
            dest=test.parent/"valid"/"normal_predictions.csv"
            ev._write_csv(dest,rows[::-1])
            got,_=ev._expert(ctx,lock,"mosi",1111,"valid","T",t["ids"],labels,t["presence"])
            np.testing.assert_allclose(got,t["G"])
            rows[1]["label"]+=1
            ev._write_csv(dest,rows)
            with self.assertRaisesRegex(ValueError,"labels"):
                ev._expert(ctx,lock,"mosi",1111,"valid","T",t["ids"],labels,t["presence"])
