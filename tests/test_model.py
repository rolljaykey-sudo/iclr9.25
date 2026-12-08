"""CPU regression checks for native PEFT, directional injection, masking and ablations."""

import io
import unittest

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model

from comor_v2.model import (
    CoMoRModel,
    LoRALinear,
    compact_left_padding,
    inject_qv_lora,
    routing_features,
)


def tiny_backbone():
    config = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                         max_position_embeddings=64, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = "eager"
    return Qwen2Model(config)


def student(variant="C", **kwargs):
    torch.manual_seed(719)
    return CoMoRModel(tiny_backbone(), 5, 20, variant=variant, **kwargs)


def batch():
    rng = torch.Generator().manual_seed(91)
    p = torch.rand(3, 3, 7, generator=rng)
    return {
        "token_ids": torch.tensor([[0, 4, 5], [6, 7, 8], [0, 0, 9]]),
        "token_mask": torch.tensor([[0, 1, 1], [1, 1, 1], [0, 0, 1]]),
        "bos_id": 1, "prompt_ids": torch.tensor([11, 12]),
        "audio": torch.randn(3, 8, 5, generator=rng),
        "vision": torch.randn(3, 6, 20, generator=rng),
        "audio_lengths": torch.tensor([8, 3, 0]), "vision_lengths": torch.tensor([3, 6, 0]),
        "presence": torch.tensor([[1, 1], [1, 1], [0, 0]]).bool(),
        "quality": torch.tensor([[0.9, 0.8], [0.7, 0.3], [0., 0.]]),
        "probabilities": p / p.sum(-1, keepdim=True),
    }


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_lora_dtype_forward_and_selected_qv(self):
        linear = nn.Linear(64, 32).to(torch.bfloat16)
        layer = LoRALinear(linear, dropout=0)
        x = torch.randn(2, 64).to(torch.bfloat16)
        self.assertEqual(layer.lora_A.dtype, torch.float32)
        self.assertEqual(layer.lora_B.dtype, torch.float32)
        self.assertTrue(torch.equal(layer(x), linear(x)))
        layer(x).float().square().sum().backward()
        self.assertIsNone(linear.weight.grad)
        self.assertGreater(layer.lora_B.grad.norm().item(), 0)
        self.assertEqual(layer.lora_B.grad.dtype, torch.float32)

        backbone = tiny_backbone()
        inject_qv_lora(backbone, [1])
        self.assertIsInstance(backbone.layers[0].self_attn.q_proj, nn.Linear)
        self.assertIsInstance(backbone.layers[1].self_attn.v_proj, LoRALinear)
        self.assertIsInstance(backbone.layers[1].self_attn.k_proj, nn.Linear)
        self.assertIsInstance(backbone.layers[1].self_attn.o_proj, nn.Linear)
        with self.assertRaises(ValueError):
            inject_qv_lora(backbone, [0, 5])

    def test_paired_initialization_and_global_gates(self):
        data = batch()
        target = student("T")
        for v in ("G", "P", "C", "C_post"):
            model = student(v)
            self.assertTrue(torch.equal(target.readout[1].weight, model.readout[1].weight))
            self.assertTrue(torch.equal(target.backbone.layers[0].self_attn.q_proj.lora_A,
                                        model.backbone.layers[0].self_attn.q_proj.lora_A))
            active = data["presence"]
            gates = model.compute_gates(data)
            self.assertTrue((gates[~active] == 0).all())
            if v == "G":
                self.assertTrue(torch.equal(gates[0], gates[1]))
                self.assertTrue((gates[active] == .5).all())
            else:
                self.assertTrue(((gates[active]-.5).abs() < .1).all())
        frozen = student(backbone_mode="frozen")
        self.assertFalse(any(p.requires_grad for p in frozen.backbone.parameters()))
        self.assertTrue(torch.equal(frozen.readout[1].weight, target.readout[1].weight))

    def test_conflict_features_and_missing_modality(self):
        # Neutral text, A and V entirely positive. W1(A,V)=0.
        p = torch.zeros(1, 3, 7)
        p[0, 0, 3] = 1
        p[0, 1:, 6] = 1
        mask = torch.ones(1, 2, dtype=torch.bool)
        quality = torch.tensor([[.9, .4]])
        full = routing_features(p, quality, mask)
        torch.testing.assert_close(full[0, 0], torch.tensor([0,.5,.5,.25,0,0,0,.9,.4,1]))
        pair = routing_features(p, quality, mask, pairwise=True)
        torch.testing.assert_close(pair[0, 0], torch.tensor([0,.5,0,0,0,0,0,.9,0,0]))
        p[0, 2] = 0
        p[0, 2, 0] = 1
        contradictory = routing_features(p, quality, mask)
        self.assertEqual(contradictory[0, 0, 3].item(), 0.)
        # Negative V at -2/3 differs from the audio endpoint by five bins.
        p[0, 2] = 0
        p[0, 2, 1] = 1
        self.assertAlmostEqual(routing_features(p, quality, mask)[0, 0, 3].item(),
                               -.5/3 * (1/6), places=6)
        p[0, 0] = 0
        p[0, 0, 0], p[0, 0, 6] = .4, .6
        self.assertAlmostEqual(routing_features(p, quality, mask)[0, 0, 4].item(), .8)
        mask[:, 1] = False
        missing = routing_features(p, quality, mask)
        torch.testing.assert_close(missing[0, 0, [2,3,6,8,9]], torch.zeros(5))

    def test_masks_layout_and_inactive_inputs(self):
        data = batch()
        x = torch.arange(6).view(2, 3, 1)
        compressed, masks, positions = compact_left_padding(x, torch.tensor([[1,0,1],[0,0,1]]))
        self.assertEqual(compressed[...,0].tolist(), [[1,0,2],[3,4,5]])
        self.assertEqual(positions.tolist(), [[0,0,1],[0,0,0]])
        self.assertEqual(masks.tolist(), [[0,1,1],[0,0,1]])
        for name in ("T", "G", "C", "C_post"):
            model = student(name).eval()
            with torch.no_grad():
                effective = model._presence(data, None)
                inputs, mask, pos = model._sequence(data, effective, model.compute_gates(data))
                expected = data["token_mask"].sum(1) + 3 + effective.sum(1) * 4
                torch.testing.assert_close(mask.sum(1), expected)
                torch.testing.assert_close(pos[:, -1], expected-1)
                emb = model.backbone.get_input_embeddings()
                torch.testing.assert_close(inputs[:, -1], emb(torch.tensor([12,12,12])))
                # After BOS, the full AV-first model starts with an AV slot;
                # the text-only and AV-last models see the first raw word.
                first = inputs[0,mask[0].bool()][1]
                self.assertEqual(torch.equal(first, emb(torch.tensor(4))), name in ("T","C_post"))
                presence = torch.tensor([[1,0],[0,0],[0,0]], dtype=torch.bool)
                before = model(data, presence=presence)["z_hat"]
                replaced = dict(data, vision=data["vision"]+99,
                                probabilities=data["probabilities"].clone(),
                                quality=data["quality"].clone())
                replaced["probabilities"][:,2] = data["probabilities"][:,2].flip([-1])
                replaced["quality"][:,1] = .01
                torch.testing.assert_close(before, model(replaced, presence=presence)["z_hat"],
                                           rtol=0, atol=0)

    def test_empty_raw_text_preserves_bos_and_read(self):
        data = batch()
        data["token_ids"] = torch.empty(3, 0, dtype=torch.long)
        data["token_mask"] = torch.empty(3, 0, dtype=torch.bool)
        model = student("T").eval()
        mask = model._presence(data, None)
        inputs, active, positions = model._sequence(data, mask, model.compute_gates(data))
        self.assertEqual(inputs.shape, (3, 3, 64))
        self.assertTrue(active.bool().all())
        self.assertEqual(positions[0].tolist(), [0, 1, 2])

    def test_frozen_backbone_preserves_input_gradients(self):
        model = student(backbone_mode="frozen").train()
        result = model(batch())
        result["z_hat"].sum().backward()
        self.assertGreater(model.audio_encoder.projection.weight.grad.norm().item(), 0)
        self.assertGreater(model.vision_encoder.projection.weight.grad.norm().item(), 0)
        self.assertGreater(model.router[-1].weight.grad.norm().item(), 0)
        self.assertGreater(model.null_anchors.grad.norm().item(), 0)
        self.assertFalse(any(p.grad is not None for p in model.backbone.parameters()))

    def test_null_endpoints_and_first_rmsnorm(self):
        data = batch()
        model = student().eval()
        expected_rms = model.backbone.get_input_embeddings().weight.square().mean(-1).sqrt().mean()
        torch.testing.assert_close(model.embedding_rms, expected_rms)
        rms = model.null_anchors.square().mean(-1).sqrt()
        torch.testing.assert_close(rms, expected_rms.expand_as(rms), rtol=1e-4, atol=1e-7)
        self.assertFalse(torch.equal(model.null_anchors[0,0], model.null_anchors[0,1]))
        evidence = model._evidence(data)
        zero, one = torch.zeros(3,2), torch.ones(3,2)
        torch.testing.assert_close(model._interpolate(evidence, zero),
                                   model.null_anchors[None].expand_as(evidence))
        torch.testing.assert_close(model._interpolate(evidence, one), evidence)
        stats = model.tangent_audit(data)
        self.assertEqual(stats["slots"], 16)
        self.assertGreater(stats["min_relative_change"], .001)
        self.assertEqual(stats["fraction_above_1e-3"], 1)
        self.assertEqual(stats["direction_fraction_above_1e-3"], 1)

    def test_trainable_state_roundtrip_on_tiny_qwen(self):
        model = student(fp32_qk=True)
        data = batch()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.002)
        loss = model(data)["z_hat"].square().mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(data)["z_hat"]
        lightweight = {k:p.detach() for k,p in model.named_parameters() if p.requires_grad}
        self.assertEqual(sum(k.endswith(".lora_B") for k in lightweight), 4)
        self.assertTrue(all(v.norm().item() > 0 for k,v in lightweight.items() if k.endswith(".lora_B")))
        self.assertFalse(any(".base." in k for k in lightweight))
        buff = io.BytesIO()
        torch.save(lightweight, buff)
        buff.seek(0)
        restored = student(fp32_qk=True).eval()
        restored.load_state_dict(torch.load(buff, map_location="cpu", weights_only=True), strict=False)
        with torch.no_grad():
            torch.testing.assert_close(pred, restored(data)["z_hat"], rtol=0, atol=0)

    def test_guarded_attention_matches_native_on_masked_batch(self):
        data = batch()
        native, guarded = student().eval(), student(fp32_qk=True).eval()
        with torch.no_grad():
            torch.testing.assert_close(native(data)["z_hat"],guarded(data)["z_hat"],rtol=1e-5,atol=1e-6)
