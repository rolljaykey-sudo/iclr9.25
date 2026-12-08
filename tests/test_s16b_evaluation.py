"""CPU-only invariance, real donor tensors, paired reports and backbone call instrumentation."""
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

from comor_v2.evaluation import _read_csv
from comor_v2.stage16b import evaluation as ev
from comor_v2.stage16b import profile


class Trunk(nn.Module):
    def forward(self,inputs_embeds,attention_mask):
        return inputs_embeds


class Small(nn.Module):
    def __init__(self,leak=False):
        super().__init__()
        self.backbone=Trunk()
        self.leak=leak
        self.calls=0

    def forward(self,b,gate_override=None):
        self.calls+=1
        x=self.backbone(inputs_embeds=b["text"][:,None,None],attention_mask=torch.ones(len(b["id"]),1))
        t=x[:,0,0]
        gates=(torch.full_like(b["presence"],.45,dtype=torch.float32) if gate_override is None
               else torch.as_tensor(gate_override,dtype=torch.float32))*b["presence"]
        row=torch.arange(len(t))
        a=b["audio"][row,(b["audio_lengths"]-1).clamp_min(0),0]*gates[:,0]
        v=b["vision"][row,(b["vision_lengths"]-1).clamp_min(0),0]*gates[:,1]
        signal=.02*a+.04*v
        return {"t":{"z_hat":t+(signal if self.leak else 0)},"m":{"z_hat":t+signal},"gates":gates}


def fixture():
    n=8
    ids=[f"v{i//2}$_$"+str(i) for i in range(n)]
    al=torch.arange(1,n+1)
    vl=torch.tensor([5,4,3,2,1,3,0,0])
    present=torch.stack((al>0,vl>0),dim=1)
    y=torch.tensor([1.,-1.,2.,0.,-.1,1.,1.,0.])
    t=torch.linspace(-.6,.5,n)
    p=torch.nn.functional.one_hot(torch.arange(n*3).reshape(n,3)%7,7).float()
    q=torch.arange(n*2).reshape(n,2)/16
    def loader(split,recipe,seed,indices=None):
        order=list(range(n)) if indices is None else list(indices)
        size=recipe.get("microbatch",2)
        result=[]
        for k in range(0,len(order),size):
            ix=order[k:k+size]
            def stream(lengths,sign):
                return pad_sequence([torch.full((max(int(lengths[i]),1),1),float(sign*i+int(lengths[i])))
                                 for i in ix],batch_first=True,padding_value=900.)
            result.append(dict(id=[ids[i] for i in ix],text=t[ix],labels=y[ix],probabilities=p[ix],quality=q[ix],
                             audio=stream(al,1),audio_lengths=al[ix],vision=stream(vl,-1),vision_lengths=vl[ix],
                             presence=present[ix]))
        return result
    split=SimpleNamespace(ids=ids,labels=y.numpy())
    probe={"ids":ids,"presence":present}
    return SimpleNamespace(splits={"valid":split,"test":split},cache={"splits":{"valid":probe,"test":probe}},
                           spec=SimpleNamespace(scale=3.),device=torch.device("cpu"),dataset="mosi",loader=loader)


def predict(fit,x,gate_override=None):
    g=.2+.6*x["quality"][:,0]
    if gate_override is not None:
        g=np.broadcast_to(gate_override,g.shape)
    return x["t"]+g*(x["m"]-x["t"]),g


class BRegression(unittest.TestCase):
    def setUp(self):
        p=ev.io.checked(ev.io.ROOT/".runtime"/"tmp")
        p.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=p)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_corners_reuse_paired_readouts_and_reject_text_leak(self):
        ctx=fixture()
        m=Small()
        table,corners,audit=ev.collect(ctx,{},m,1111,"valid")
        self.assertEqual(m.calls,6*4)
        self.assertEqual(audit["corner_t_max_abs"],0.)
        np.testing.assert_allclose(corners["00"],table["t"])
        self.assertTrue(np.any(corners["11"]!=corners["00"]))
        report=ev.endpoint_report("mosi",table,corners,3.,audit)
        self.assertLessEqual(report["oracle_mae"],min(report[k]["selection_mae"] for k in ("t","m"))+1e-6)
        with self.assertRaisesRegex(ValueError,"T during corner"):
            ev.collect(ctx,{},Small(leak=True),1111,"valid")

    def test_true_swaps_and_gate_replicate_payloads(self):
        ctx=fixture()
        model=Small()
        fits={"plain/C_pred":{"train_mean_gate":.4},"safe/C_pred":{"train_mean_gate":.4}}
        with patch.object(ev,"predict",side_effect=predict):
            paths=ev.evaluate(self.root,"mosi",1111,"valid",ctx,{},model,fits)
        self.assertTrue(all(p.is_file() for p in paths))
        # Six natural/corner/identity conditions + five distinct donor passes, independent of fit count.
        self.assertEqual(model.calls,11*4)
        base=self.root/"evaluation"/"mosi"/"seed_1111"/"valid"
        raw=_read_csv(base/"donor_predictions.csv")
        self.assertEqual(len(raw),40)
        first=raw[:8]
        for i,item in enumerate(first):
            donor=int(item["donor_id"].split("$_$")[1])
            self.assertNotEqual(i,donor)
            self.assertEqual((i<6),(donor<6))
            a=2*donor+1
            vl=[5,4,3,2,1,3,0,0][donor]
            v=-donor+vl if vl else 0
            self.assertAlmostEqual(float(item["m"])-float(item["t"]),3.*.45*(.02*a+.04*v),places=6)
        dyn=base/"plain"/"C_pred"
        p=_read_csv(dyn/"predictions.csv")
        r=json.loads((dyn/"interventions.json").read_text())
        self.assertEqual(len(_read_csv(dyn/"gate_shuffle.csv")),20*8)
        self.assertEqual(r["paired_control_minus_normal"]["av_recomputed_gate"]["videos"],4)
        self.assertAlmostEqual(np.mean([float(x["shuffle_error_delta"]) for x in p]),r["gate_shuffle_delta_mae"])
        swaps=_read_csv(dyn/"av_swap.csv")
        self.assertTrue(any(x["frozen_gate"]!=x["recomputed_gate"] for x in swaps))
        gs={x["id"]:x["gate"] for x in p}
        self.assertTrue(all(x["frozen_gate"]==gs[x["id"]] for x in swaps))
        # With an introduced leak only during a donor pass, reject the apparent performance.
        table,_,_=ev.collect(ctx,{},Small(),1111,"valid")
        with self.assertRaisesRegex(ValueError,"under A/V"):
            ev.swap(ctx,{},Small(leak=True),1111,"valid",table,np.array([5,4,3,2,1,0,7,6]))

    def test_release_before_data_and_pilot_cost(self):
        with patch.object(ev.io,"require_release",side_effect=PermissionError("locked")), \
             patch.object(ev,"collect",side_effect=AssertionError("premature label access")):
            with self.assertRaisesRegex(PermissionError,"locked"):
                ev.evaluate(self.root,"mosi",1111,"test",None,{},None,{})
        ctx=fixture()
        paths=ev.pilot_export(self.root,ctx,{},Small(),1111)
        self.assertTrue(all(p.is_file() for p in paths))
        report=json.loads((self.root/"pilot.json").read_text())
        self.assertIn("selection_mae",report["m"])
        self.assertEqual(report["latency"]["backbone_forwards_per_batch"],1)
        self.assertIsNone(report["latency"]["peak_allocated_bytes"])
        self.assertEqual(report["latency"]["lora_sets"],0)

    def test_real_call_counter_rejects_duplicate_backbone_evaluation(self):
        ctx=fixture()
        b=ctx.loader("valid",{},1111)[0]
        m=Small()
        result=profile.measure(lambda:profile._raw(m,b),m.backbone,ctx.device,0,1)
        self.assertEqual(result["tokens_per_stream"],[{"batch":2,"padded":2,"attended":2}])
        with self.assertRaisesRegex(ValueError,"observed 2"):
            profile.measure(lambda:(m(b),m(b)),m.backbone,ctx.device,0,1)
        self.assertFalse(m.backbone._forward_pre_hooks)
