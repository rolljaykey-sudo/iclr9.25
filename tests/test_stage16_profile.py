"""CPU-only cost-accounting and checkpoint-sharing tests with random tiny Qwen."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2Model

from comor_v2 import stage16_profile as profile
from comor_v2.oof_probe import CoalitionProbe
from comor_v2.stage15_model import Stage15Model
from comor_v2.trainer import save_checkpoint


def student(variant, head="scalar", mode="lora_full"):
    torch.manual_seed(111)
    config = Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,vocab_size=128,
                         bos_token_id=1,eos_token_id=2,max_position_embeddings=128)
    config._attn_implementation = "eager"
    return Stage15Model(Qwen2Model(config),5,8,variant=variant,backbone_mode=mode,head=head).eval()


def batches(n):
    rng = torch.Generator().manual_seed(890)
    lengths = torch.tensor([[3,4], [0,1], [1,0], [2,3]])[:n]
    token_length = torch.tensor([2,1,0,1])[:n]
    return {"audio":torch.randn(n,3,5,generator=rng),"vision":torch.randn(n,4,8,generator=rng),
            "audio_lengths":lengths[:,0],"vision_lengths":lengths[:,1],"presence":lengths>0,
            "quality":torch.rand(n,2,generator=rng),"id":[str(i) for i in range(n)],
            "text":torch.randn(n,3,768,generator=rng),"text_mask":torch.arange(3)<token_length[:,None],
            "token_mask":torch.arange(2)<token_length[:,None],"token_ids":torch.ones(n,2,dtype=torch.long),
            "bos_id":1, "wrapper_before_ids":torch.tensor([5,6]),"wrapper_after_ids":torch.tensor([7]),
            "prompt_ids":torch.tensor([8,9,10])}


class Profile16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        profile.io.checked(profile.io.ROOT/".runtime"/"tmp").mkdir(parents=True,exist_ok=True)

    def test_peer_aliases_only_pretrained_state_and_matches_independent_reload(self):
        with tempfile.TemporaryDirectory(dir=profile.io.ROOT/".runtime"/"tmp") as temp:
            for source_variant, mode, head, freeze in [("G","lora_full","scalar",True),
                    ("T","lora_full","hl_gauss",False),("G","frozen","hl_gauss",False)]:
                with self.subTest(source=source_variant,mode=mode,head=head,freeze=freeze):
                    source = student(source_variant,head,mode)
                    target = student("T",head,mode)
                    torch.manual_seed(2222)
                    with torch.no_grad():
                        for p in target.parameters():
                            if p.requires_grad:
                                p.normal_(0,.12)
                    identity = {"recipe_key":"r","seed":2222,"variant":"T"}
                    target_path = Path(temp)/"best_valid_mae.pt"
                    save_checkpoint(target,target_path,identity=identity,epoch=1,valid_mae=.6)
                    sources = {"test":"tiny"}
                    lock = {"sources":sources,"recipe_key":"r","recipe":{"mode":mode,"head":head}}
                    rec = {"sources":sources,"identity":identity,"recipe_key":"r"}
                    ctx = SimpleNamespace(dataset="mosi",sources=sources)
                    batch = batches(4)
                    if freeze:
                        source.requires_grad_(False)
                    with torch.inference_mode():
                        original = source(batch)["z_hat"].clone()
                        expected = target(batch)["z_hat"].clone()
                    with patch.object(profile.old,"check_base",return_value=rec), \
                         patch.object(profile.old,"base_dir",return_value=Path(temp)):
                        clone = profile.peer(source,ctx,lock,2222)
                        with self.assertRaisesRegex(ValueError,"context"):
                            profile.peer(source,ctx,dict(lock,sources={"test":"wrong"}),2222)
                    self.assertEqual(clone.variant,"T")
                    self.assertFalse(hasattr(clone,"audio_encoder"))
                    frozen = dict(source.backbone.named_parameters())
                    for name,param in clone.backbone.named_parameters():
                        if name.endswith((".lora_A",".lora_B")):
                            self.assertNotEqual(param.data_ptr(),frozen[name].data_ptr())
                        else:
                            self.assertEqual(param.data_ptr(),frozen[name].data_ptr())
                    for own,other in zip(source.readout.parameters(),clone.readout.parameters(),strict=True):
                        self.assertNotEqual(own.data_ptr(),other.data_ptr())
                    self.assertIs(clone.backbone.layers[0].self_attn.forward.__self__,
                                  clone.backbone.layers[0].self_attn)
                    with torch.inference_mode():
                        torch.testing.assert_close(clone(batch)["z_hat"],expected,atol=0,rtol=0)
                        torch.testing.assert_close(source(batch)["z_hat"],original,atol=0,rtol=0)

    def test_probe_skips_training_only_subsets_and_text_only_never_reads_av(self):
        p = CoalitionProbe(SimpleNamespace(audio_dim=5,vision_dim=8)).eval()
        b = batches(4)
        with torch.inference_mode():
            wanted = p(b)[1].softmax(-1)
            with patch.object(p.fusion,"forward",side_effect=AssertionError("training loss head")):
                torch.testing.assert_close(profile._diagnostics(p,b),wanted)
            with patch.object(p.audio,"forward",side_effect=AssertionError("audio")):
                emitted = profile._diagnostics(p,{"text":b["text"],"text_mask":b["text_mask"]},text_only=True)
                torch.testing.assert_close(emitted[:,0],wanted[:,0])

    def test_token_accounting_latency_boundaries_and_no_gpu_claims_on_cpu(self):
        b = batches(4)
        for kind in ("T","G"):
            m = student(kind)
            with torch.inference_mode():
                _,mask,_ = m._sequence(b,m._presence(b,None),m.compute_gates(b))
            self.assertEqual(profile._token_counts(b,kind),
                             {"attended":int(mask.sum()),"padded":mask.numel()})
        flag = []
        timed = profile.timed(lambda:flag.append(torch.is_inference_mode_enabled()),torch.device("cpu"),2,3)
        self.assertEqual(flag,[True]*5)
        self.assertIsNone(timed["peak_allocated_bytes"])
        self.assertIsNone(timed["peak_incremental_bytes"])
        self.assertGreater(timed["median_ms"],0.)
        with self.assertRaises(ValueError):
            profile.timed(lambda:None,torch.device("cpu"),0,0)
        with self.assertRaisesRegex(ValueError,"CUDA allocation"):
            profile.profile_task(None,"mosi",SimpleNamespace(device=torch.device("cpu")),{},{})

    def test_two_text_streams_run_independently_with_live_text_probe(self):
        spec = SimpleNamespace(audio_dim=5,vision_dim=8)
        ctx = SimpleNamespace(device=torch.device("cpu"),spec=spec,
            cache={"deploy_state":CoalitionProbe(spec).state_dict()},
            loader=lambda split,recipe,seed,indices: [batches(len(indices))])
        first, second = student("T"), student("T")
        seen = []
        def count(model,b,o):
            seen.append(id(model))
        first.register_forward_hook(count)
        second.register_forward_hook(count)
        fit = {"family":"text_pair","variant":"Text_only","protected":False,"stats":{"mean":[0.]*3,
               "scale":[.15]*3,"d_scale":.1},"b":.5,"theta":[0.]*6}
        with patch.object(profile,"restore_base",return_value=(first,"hash")), \
             patch.object(profile,"peer",return_value=second) as peer, \
             patch.object(profile,"_probe_batch",side_effect=lambda ctx,n:batches(n)):
            result = profile._profile_method(ctx,{"recipe":{}},{("text_pair","plain","Text_only"):fit},
                                             "text_pair","Text_only",(1,4),1,2)
        self.assertEqual(peer.call_args.args[-1],2222)
        self.assertEqual(seen,[id(first),id(second)]*6)
        for n in (1,4):
            x=result[str(n)]
            self.assertEqual((x["forwards_per_batch"],x["base_copies"],x["lora_sets"]),(2,1,2))
            self.assertEqual(x["expert_streams"],["T","T"])
            self.assertEqual(x["standalone_probe"]["repeats"],2)
            self.assertGreater(x["examples_per_second"],0.)
