"""Stage 1.5 CPU checks on synthetic features and randomly initialized tiny Qwen."""

import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2Model

from comor_v2.model import LoRALinear
from comor_v2.stage15_model import (
    PROMPTS, Stage15Model, TokenBatch15, fit_feature_stats, histogram_targets,
    routing_features15, sample_actions, task_loss15,
)


def model(variant="G", head="scalar", backbone_mode="lora_full", layers=2):
    torch.manual_seed(42)
    config = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                         max_position_embeddings=64, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = "eager"
    return Stage15Model(Qwen2Model(config), 5, 8, variant, backbone_mode, head=head)


def make_batch():
    rng = torch.Generator().manual_seed(345)
    return {"bos_id": 1, "wrapper_before_ids": [11, 12], "wrapper_after_ids": [13],
            "token_ids": torch.tensor([[17, 0], [18,19], [0, 0]]),
            "token_mask": torch.tensor([[1, 0], [1,1], [0, 0]], dtype=torch.bool),
            "prompt_ids": [30, 31], "audio": torch.randn(3, 7, 5, generator=rng),
            "vision": torch.randn(3, 6, 8, generator=rng),
            "audio_lengths": torch.tensor([7, 4, 0]), "vision_lengths": torch.tensor([4, 0, 0]),
            "presence": torch.tensor([[1,1], [1,0], [0,0]], dtype=torch.bool),
            "labels": torch.tensor([-2., 0., 2.])}


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self):
        self.seen = []

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        self.seen.append(text)
        return [20, 24] if text in PROMPTS.values() else [10]

    def __call__(self, texts, *, add_special_tokens, truncation, max_length):
        assert not add_special_tokens and truncation
        return {"input_ids": [[40+i for i, _ in enumerate(t[:max_length])] for t in texts]}


class Stage15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_prompts_as_terminal_read_without_eos(self):
        strings = {"mosi": "Please predict the sentiment intensity of the above multimodal content in the range [-3.0, +3.0]. Assistant: The sentiment is",
                   "sims": "请对上述多模态内容的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为"}
        for ds, expected in strings.items():
            tok = FakeTokenizer()
            col = TokenBatch15(tok, 1, {"train": SimpleNamespace(raw_text=["abc", ""])}, ds, 2)
            batch = col([{"raw_text": "abc"}, {"raw_text": ""}])
            self.assertEqual(tok.seen, [expected, "<Multimodal>", "</Multimodal>"])
            self.assertEqual(batch["prompt_ids"].tolist(), [20, 24])
            self.assertEqual(batch["token_ids"].tolist(), [[40,41], [0,0]])
            self.assertEqual(batch["token_mask"].sum(1).tolist(), [2,0])

    def test_action_mixture_and_determinism(self):
        draw = sample_actions(12000, torch.Generator().manual_seed(10))
        repeated = sample_actions(12000, torch.Generator().manual_seed(10))
        torch.testing.assert_close(draw, repeated, equal_nan=True)
        self.assertTrue((draw.isnan().all(-1) == draw.isnan().any(-1)).all())
        natural = draw.isnan().all(-1).float().mean().item()
        self.assertLess(abs(natural-.60), .02)
        for action in [[1,1],[1,0],[0,1],[0,0]]:
            fraction = (draw == torch.tensor(action)).all(1).float().mean().item()
            self.assertLess(abs(fraction-.10), .015)

    def test_natural_and_in_place_forced_actions_and_token_positions(self):
        m, b = model().eval(), make_batch()
        active = b["presence"]
        on = m._sequence(b, active, torch.ones(3,2))
        off = m._sequence(b, active, torch.zeros(3,2))
        for a, c in zip(on[1:], off[1:]):
            torch.testing.assert_close(a,c)
        self.assertEqual(off[1].sum(-1).tolist(), [15,12,6])
        emb = m.backbone.get_input_embeddings()
        front = off[0][0, off[1][0].bool()]
        torch.testing.assert_close(front[:3], emb(torch.tensor([1,11,12])))
        torch.testing.assert_close(front[3:11], m.null_anchors.flatten(0,1))
        evidence = m._evidence(b)
        self.assertTrue(torch.equal(m._interpolate(evidence, torch.ones(3,2)), evidence))
        torch.testing.assert_close(front[11:], emb(torch.tensor([13,17,30,31])))
        self.assertEqual(off[2][:,-1].tolist(), [14,11,5])
        b2 = dict(b, vision=b["vision"] + 100, audio=b["audio"] + 80)
        with torch.no_grad():
            pr = m(b, gate_override=torch.zeros(3,2))
            torch.testing.assert_close(pr["z_hat"], m(b2,gate_override=torch.zeros(3,2))["z_hat"])
            self.assertGreater(float((pr["z_hat"]-m(b,gate_override=torch.ones(3,2))["z_hat"]).abs().max()), 0.)
        text = model("T").eval()
        text_seq = text._sequence(b, torch.zeros_like(active), torch.zeros(3,2))
        self.assertEqual(text_seq[1].sum(-1).tolist(), [4,5,3])
        torch.testing.assert_close(text_seq[0][0,text_seq[1][0].bool()], emb(torch.tensor([1,17,30,31])))

    def test_natural_override_and_router_gradient_support(self):
        m, b = model().train(), make_batch()
        override = torch.tensor([[float("nan"), .8], [1., float("nan")], [.6,.1]], requires_grad=True)
        out = m(b, gate_override=override)
        torch.testing.assert_close(out["gates"], torch.tensor([[.5,.8],[1.,0.],[0.,0.]]))
        out["gates"].sum().backward()
        torch.testing.assert_close(m.global_logits.grad, torch.tensor([.25,0.]))
        torch.testing.assert_close(override.grad, torch.tensor([[0.,1.],[1.,0.],[0.,0.]]))
        m.zero_grad()
        task_loss15(m(b), b, "mosi", 3.).backward()
        self.assertGreater(m.backbone.layers[0].self_attn.q_proj.lora_B.grad.norm(), 0.)

    def test_top8_and_frozen_modes(self):
        m = model(backbone_mode="lora_top8", layers=10)
        self.assertEqual([i for i, layer in enumerate(m.backbone.layers)
                          if isinstance(layer.self_attn.q_proj, LoRALinear)], list(range(2,10)))
        tiny = model(backbone_mode="lora_top8")
        self.assertTrue(all(isinstance(l.self_attn.v_proj, LoRALinear) for l in tiny.backbone.layers))
        self.assertFalse(any(p.requires_grad for p in model(backbone_mode="frozen").backbone.parameters()))

    def test_oof_moments_and_conflict_features(self):
        # Two identical rows with negative audio and vision opposing positive text.
        p = torch.zeros(2,3,7)
        p[:,0,6] = 1
        p[:,1:,0] = 1
        presence = torch.tensor([[1,1],[0,1]], dtype=torch.bool)
        q = torch.tensor([[.5,.8],[.1,.9]])
        # An absent positive audio prediction must have zero influence on fitted stats.
        p[1,1] = p[1,0].clone()
        mean, scale = fit_feature_stats(p, presence)
        torch.testing.assert_close(mean, torch.tensor([1.,-1.,-1.]))
        torch.testing.assert_close(scale, torch.full((3,), .15))
        features = routing_features15(p,q,presence,mean,scale)
        # All z-centered deviations are zero, but the raw signs still oppose.
        self.assertGreater(features[0,0,3], .999)
        self.assertEqual(features[0,0,1].item(), 0.)
        self.assertEqual(features[1,1,3].item(), 0.)
        self.assertEqual(features[1,1,[2,6,8,9]].tolist(), [0.,0.,0.,0.])
        paired = routing_features15(p,q,presence,mean,scale,pairwise=True)
        self.assertEqual(paired[..., [2,3,6,8,9]].abs().sum().item(), 0.)
        # Opposite A/V distributions have maximal W1 and zero coalition.
        p[0,2] = p[0,0].clone()
        self.assertEqual(routing_features15(p,q,presence,mean,scale)[0,0,3].item(), 0.)
        p[0,2] = p[0,1].clone()
        p[0,0] = 0
        p[0,0,3] = 1
        neutral = routing_features15(p,q,presence,mean,scale)
        self.assertEqual(neutral[0,0,0].item(), 0.)
        self.assertEqual(neutral[0,0,3].item(), 0.)

    def test_smooth_l1_linear_gradient_is_one_per_example(self):
        # A neutral MOSI clip excludes both polarity terms, isolating the deployed task derivative.
        for prediction, derivative in ((.7, 1.), (-.2, -1.), (.05, .5)):
            z = torch.tensor([prediction], requires_grad=True)
            task_loss15({"z_hat": z, "polarity": torch.zeros(1)}, {"labels": torch.zeros(1)},
                        "mosi", 3.).backward()
            self.assertAlmostEqual(z.grad.item(), derivative, places=6)

    def test_gaussian_targets_expectation_and_task_normalization(self):
        target = histogram_targets(torch.tensor([-1., 0., 1.]))
        torch.testing.assert_close(target.sum(-1), torch.ones(3))
        torch.testing.assert_close(target[0].flip([0]), target[2], atol=2e-6, rtol=1e-5)
        self.assertEqual(target.argmax(-1).tolist(), [0,15,30])
        centers = torch.tensor([-.61, -.28, 0., .21, .57])
        expectation = histogram_targets(centers) @ (torch.arange(-15,16).float()/15)
        torch.testing.assert_close(expectation, centers, atol=2e-5, rtol=0.)
        m, b = model(head="hl_gauss"), make_batch()
        out = m(b)
        p = out["hl_logits"].softmax(-1)
        torch.testing.assert_close(out["z_hat"], p @ torch.linspace(-1.,1.,31))
        loss = task_loss15(out,b,"mosi",3)
        gold = b["labels"]/3.
        keep = b["labels"] != 0
        expected = torch.nn.functional.smooth_l1_loss(out["z_hat"], gold, beta=.1)
        target_sign = (gold[keep] > 0).float()
        expected += .05 * torch.nn.functional.binary_cross_entropy_with_logits(out["polarity"][keep],target_sign)
        expected += .02 * torch.nn.functional.binary_cross_entropy_with_logits(out["z_hat"][keep]/.1,target_sign)
        expected += .20 * -(histogram_targets(gold) * out["hl_logits"].log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(loss,expected)
        summed = 0.
        for sl in (slice(0,1),slice(1,3)):
            part = {k:v[sl] for k,v in out.items()}
            summed += task_loss15(part,{"labels":b["labels"][sl]},"mosi",3,(3,2))
        torch.testing.assert_close(summed, loss)
        zero = {"z_hat": torch.tensor([0.]), "polarity": torch.tensor([0.])}
        self.assertEqual(task_loss15(zero,{"labels":torch.zeros(1)},"mosi",3.).item(), 0.)
        self.assertGreater(task_loss15(zero,{"labels":torch.zeros(1)},"sims",1.).item(), .04)
        loss.backward()
        self.assertGreater(m.readout.histogram.weight.grad.norm(), 0.)


if __name__ == "__main__":
    unittest.main()
