"""Run the same one-step preflight logic on random tiny CPU Qwen weights."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2Model

from comor_v2.stage15_io import ROOT
from comor_v2.stage15_model import Stage15Model
from comor_v2.stage15_run import make_recipe
from scripts.preflight_stage15_gpu import verify_step


def inputs(head, mode):
    torch.manual_seed(939)
    config = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    config._attn_implementation = "eager"
    model = Stage15Model(Qwen2Model(config), 5, 7, variant="G", backbone_mode=mode, head=head)
    batch = {"token_ids":torch.tensor([[10,11], [23,0], [0,0]]),
             "token_mask":torch.tensor([[1,1],[1,0],[0,0]],dtype=torch.bool),
             "prompt_ids":torch.tensor([50,51]), "bos_id":1, "wrapper_before_ids":torch.tensor([40,41]),
             "wrapper_after_ids":torch.tensor([42]), "audio":torch.randn(3,8,5), "vision":torch.randn(3,8,7),
             "audio_lengths":torch.tensor([8,2,0]), "vision_lengths":torch.tensor([3,0,0]),
             "presence":torch.tensor([[1,1],[1,0],[0,0]],dtype=torch.bool),
             "labels":torch.tensor([-2.,.1,1.]),"id":["a","b","c"]}
    return model,batch


class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_preflight_round_trip_and_reference_units(self):
        for head, mode in (("hl_gauss","lora_full"), ("scalar","frozen")):
            with self.subTest(head=head), tempfile.TemporaryDirectory(dir=ROOT/".runtime"/"tmp") as temp:
                m,b = inputs(head,mode)
                r = verify_step(m,b,"mosi",3.,make_recipe(mode,head),Path(temp),{"tiny":True})
                self.assertEqual(r["five_conditions"],["natural","00","10","01","11"])
                self.assertEqual(r["layout"]["observed_tokens"],[16,11,6])
                self.assertEqual(r["batch_ids"],b["id"])
                self.assertLess(r["max_reload_error"],1.e-6)
                self.assertGreater(r["max_perturbation"],1.e-6)
                self.assertTrue(all(v>0 for v in r["gradient_norms"].values()))
                self.assertEqual("hl_logits" in r["reload_errors"],head=="hl_gauss")
                self.assertEqual(len(r["lora_B_norms_after_step"]), 4 if mode=="lora_full" else 0)
                self.assertGreaterEqual(r["first_rmsnorm"]["direction_fraction_above_1e-3"],.9)
                self.assertTrue(Path(temp,"best_valid_mae.pt").is_file())
                with torch.no_grad():
                    natural = (m(b)["z_hat"]*3.).tolist()
                for pred,row in zip(natural,r["reference_rows"]):
                    self.assertEqual(pred,row["natural"])
                    loss = {c:abs(row[c]-row["label"])/3. for c in ("00","10","01","11")}
                    expected = (loss["00"]-loss["10"]+loss["01"]-loss["11"])*.5
                    self.assertAlmostEqual(expected,row["u_a"],places=6)
                    if not row["present_v"]:
                        self.assertEqual(row["01"],row["00"])
                        self.assertEqual(row["11"],row["10"])

    def test_missing_all_vision_rejected(self):
        m,b = inputs("scalar","lora_top8")
        b["presence"][:,1] = False
        with self.assertRaisesRegex(ValueError,"observed"):
            verify_step(m,b,"mosi",3.,make_recipe("lora_top8","scalar"),ROOT/"preflight",{})


if __name__ == "__main__":
    unittest.main()
