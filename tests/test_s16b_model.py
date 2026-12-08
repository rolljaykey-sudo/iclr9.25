"""Synthetic CPU tests for single-forward causal readouts, auxiliary gradients and fit/reload."""
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen2Config,Qwen2Model

from comor_v2.runtime import PROJECT
from comor_v2.stage15_run import make_recipe
from comor_v2.stage16b.model import DualReadoutModel
from comor_v2.stage16b.training import actions,denominators,loss_terms,preflight,train


def tiny(aux=.2, head="scalar"):
    torch.manual_seed(27)
    config = Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,
                         num_key_value_heads=2,vocab_size=256,max_position_embeddings=128)
    config._attn_implementation = "eager"
    return DualReadoutModel(Qwen2Model(config),5,7,text_prompt_ids=[31,32,33],backbone_mode="lora_full",
                            head=head,aux=aux,checkpointing=False,fp32_qk=False)


def example():
    torch.manual_seed(37)
    return {"id":["v0$_$0","v1$_$1"],"token_ids":torch.tensor([[8,9,10],[4,5,0]]),
            "token_mask":torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool),
            "audio":torch.randn(2,7,5),"audio_lengths":torch.tensor([4,7]),
            "vision":torch.randn(2,9,7),"vision_lengths":torch.tensor([9,5]),
            "presence":torch.ones(2,2,dtype=torch.bool),"quality":torch.ones(2,2),
            "probabilities":torch.full((2,3,7),1/7),"bos_id":1,
            "wrapper_before_ids":torch.tensor([12,14]),"wrapper_after_ids":torch.tensor([15,16]),
            "prompt_ids":torch.tensor([23,24,25]),"labels":torch.tensor([-.8,.5])}


class DualReadoutTests(unittest.TestCase):
    def setUp(self):
        base = PROJECT/"outputs_stage16b"
        base.mkdir(parents=True,exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)/"cpu.pt"
        self.recipe = make_recipe("lora_full","scalar",epochs=2,patience=1,accumulation=2)

    def test_causal_single_forward_gradients_checkpoints(self):
        for aux in (0.,.2):
            model = tiny(aux)
            report = preflight(model,example(),"mosi",3.,self.recipe,self.path,{"cpu":aux})
            self.assertLess(report["causal_t_max_abs"],1e-6)
            self.assertGreater(report["changed_m_max_abs"],0.)
            self.assertEqual(report["backbone_calls"],5)
            self.assertTrue(all(v>0 for v in report["gradient_norms"].values()))
            saved = torch.load(self.path,weights_only=True)
            self.assertEqual(set(saved["state"]),{n for n,p in model.named_parameters() if p.requires_grad})

    def test_t_does_not_change_under_gate_or_hidden_length_interventions(self):
        model = tiny(head="hl_gauss").eval()
        batch = example()
        with torch.inference_mode():
            a = model(batch, gate_override=torch.zeros(2))
            b = model(batch, gate_override=torch.ones(2))
            self.assertTrue(torch.equal(a["t"]["z_hat"],b["t"]["z_hat"]))
            self.assertTrue(torch.equal(a["t"]["hl_logits"],b["t"]["hl_logits"]))
            self.assertGreater((a["m"]["z_hat"]-b["m"]["z_hat"]).abs().max().item(),0.)
            mixed = dict(batch,presence=torch.tensor([[False,True],[True,False]]))
            c = model(mixed)
            self.assertTrue(torch.allclose(c["t"]["z_hat"],b["t"]["z_hat"],atol=1e-6,rtol=0))
            self.assertEqual(tuple(c["gates"].shape),(2,2))
            self.assertTrue(torch.all(c["gates"][~mixed["presence"]]==0))

    def test_aux_counts_and_action_stream(self):
        batch = example()
        batch["labels"][0] = 0
        batch["presence"][1,1] = False
        empty = dict(batch,presence=torch.zeros_like(batch["presence"]))
        self.assertEqual(denominators([batch,empty],"mosi"),(4,2,1))
        z = torch.tensor([.1,.2],requires_grad=True)
        out = dict(t={"z_hat":z,"polarity":z},m={"z_hat":z,"polarity":z},vision_z=z)
        baseline = loss_terms(out,batch,"mosi",3.,(4,2,1),0)
        extra = loss_terms(out,batch,"mosi",3.,(4,2,1),.2) - baseline
        self.assertAlmostEqual(float(extra),.01,places=6)
        actions_ = actions(20000,torch.Generator().manual_seed(101))
        self.assertLess(abs(actions_.isnan().all(1).float().mean().item()-.6),.015)
        for a in (0,1):
            for v in (0,1):
                freq = (actions_==torch.tensor([a,v])).all(1).float().mean().item()
                self.assertLess(abs(freq-.1),.015)

    def test_selected_and_fixed_training_restore(self):
        b = example()
        model = tiny(0.)
        selected = train(model,[b],[b],dataset="mosi",scale=3.,recipe=self.recipe,
                         checkpoint=self.path,identity={"fold":0},seed=45)
        self.assertEqual(selected["selection_mae"],min(row["validation"]["selection_mae"] for row in selected["history"]))
        self.assertFalse(model.training)
        fixed = train(tiny(.2),[b],None,dataset="mosi",scale=3.,recipe=self.recipe,
                      checkpoint=self.path,identity={"refit":0},epochs=1,seed=46)
        self.assertIsNone(fixed["selection_mae"])
        self.assertEqual((fixed["best_epoch"],fixed["scheduler_horizon_steps"]),(1,2))
