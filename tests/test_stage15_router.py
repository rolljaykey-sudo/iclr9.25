"""Synthetic train utility, frozen-gradient, fixed-gate and guarded test-release checks."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from comor_v2 import stage15_io as io
from comor_v2 import stage15_teacher as teacher
from comor_v2 import stage15_router as routing
from comor_v2.evaluation import _read_csv, _write_csv
from comor_v2.runtime import file_hash
from comor_v2.stage15_eval import corner_reference


class ToyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = nn.Parameter(torch.tensor(.6))
        self.calls = 0
        self.gate_gradient_norms = []

    def forward(self, batch, gate_override=None):
        self.calls += 1
        present = batch["presence"]
        gates = (torch.full_like(present, .5, dtype=torch.float32)
                 if gate_override is None else gate_override) * present
        if gates.requires_grad:
            gates.register_hook(lambda g: self.gate_gradient_norms.append(g.norm().item()))
        z = (gates * batch["quality"]).sum(-1) * self.parameter
        return {"z_hat": z, "gates": gates, "polarity": z}


def fixture(n=16):
    generator = torch.Generator().manual_seed(73)
    probs = torch.rand(n,3,7,generator=generator).softmax(-1)
    quality = torch.rand(n,2,generator=generator)
    present = torch.ones(n,2,dtype=torch.bool)
    present[1::5,1] = False
    return dict(probabilities=probs, quality=quality, presence=present,
                target=torch.sigmoid(8*(quality-.5)), weight=torch.ones(n,2))


def batches(table):
    return [{**{k:v[i:i+4] for k,v in table.items()},
             "labels":torch.tensor([-1.,.1,1.,0.]), "id":[f"v{j % 3}$_${j}" for j in range(i,i+4)]}
            for i in range(0,len(table["presence"]),4)]


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        io.checked(io.ROOT/".runtime"/"tmp").mkdir(parents=True, exist_ok=True)

    def test_closed_form_masks_and_oof_bindings(self):
        p = torch.tensor([[.2, .7], [.6, .3], [.8, .1]])
        w = torch.tensor([[1., 1.], [2., 0.], [1., 0.]])
        mask = torch.tensor([[True, False], [True, True], [True, False]])
        g, weights = routing.calibration(p, w, mask)
        torch.testing.assert_close(g, torch.tensor([.55,.5]))
        grad_at_optimum = (weights * (g-p)).sum(0)
        torch.testing.assert_close(grad_at_optimum, torch.zeros(2), atol=1e-6, rtol=0)
        self.assertEqual(weights[:,1].sum(),0)
        table = fixture()
        ids = [str(i) for i in range(16)]
        ctx = SimpleNamespace(device="cpu", cache={"splits":{"train":{"ids":ids, **table}}},
                              splits={"train":SimpleNamespace(ids=ids, quality=table["quality"].numpy())})
        teacher = dict(ids=ids, utility_target=table["target"], utility_weight=table["weight"],
                       presence=table["presence"])
        torch.testing.assert_close(routing.training_table(ctx, teacher)["quality"], table["quality"])
        with self.assertRaisesRegex(ValueError, "IDs/order"):
            routing.training_table(ctx, dict(teacher,ids=ids[::-1]))
        with self.assertRaisesRegex(ValueError, "presence"):
            routing.training_table(ctx, dict(teacher,presence=~table["presence"]))

    def test_pure_and_joint_fit_share_init_freeze_base_and_keep_gates_differentiable(self):
        table = fixture()
        base = ToyBase()
        first, pure = routing.fit_router("C",1111,table,base=base,steps=5)
        self.assertEqual(base.calls,0)
        second,_ = routing.fit_router("C",1111,table,steps=5)
        torch.testing.assert_close(first(table), second(table), atol=0, rtol=0)
        ps,_ = routing.fit_router("P",1111,table,steps=1)
        X = ps.features(table["probabilities"], table["quality"], table["presence"])
        self.assertFalse(X[..., [2,3,6,8,9]].any())
        self.assertFalse(first(table)[~table["presence"]].any())
        self.assertEqual(pure["updates"],5)
        before = base.parameter.detach().clone()
        joint,j = routing.fit_router("C",1111,table,base=base,steps=5,joint_loss_weight=1.,
                                      train_loader=batches(table),dataset="mosi",scale=3.)
        self.assertEqual((base.calls,j["joint_backbone_forwards"]),(5,5))
        self.assertFalse(base.training)
        self.assertIsNone(base.parameter.grad)
        torch.testing.assert_close(before,base.parameter,atol=0,rtol=0)
        self.assertTrue(all(v>0 for v in base.gate_gradient_norms))
        self.assertEqual(len(base.gate_gradient_norms),5)
        self.assertFalse(torch.equal(first(table),joint(table)))
        with self.assertRaisesRegex(ValueError, "budget"):
            routing.fit_router("C",1111,table,joint_loss_weight=-.1)

    def test_paired_interventions_and_constant_control(self):
        table = fixture()
        loader = batches(table)
        base = ToyBase()
        refs,_ = corner_reference(base,loader,"mosi",3.)
        with tempfile.TemporaryDirectory(dir=io.ROOT/".runtime"/"tmp") as tmp:
            gc,gs = routing.fit_router("G_cal",1111,table)
            run = Path(tmp)/"G_cal"/"valid"
            scores = routing.evaluate_router(base,gc,loader,refs[::-1],3.,"mosi","valid",1111,run,
                                             gs["train_gate_means"])
            self.assertEqual(scores["shuffle_delta_mae"],0)
            self.assertIsNone(scores["utility_correlation"]["mean_spearman"])
            rows = _read_csv(run/"normal_predictions.csv")
            c,cs = routing.fit_router("C",1111,table,steps=12)
            second = Path(tmp)/"C"/"valid"
            dynamic = routing.evaluate_router(base,c,loader,refs[::-1],3.,"mosi","valid",1111,
                                              second,cs["train_gate_means"],gcal_rows=rows[::-1])
            self.assertEqual(dynamic["g_cal"], scores["normal"])
            self.assertEqual(len(list(second.glob("shuffle_*.csv"))),20)
            self.assertEqual(dynamic["paired_control_minus_normal"]["g_cal"]["n"],16)
            self.assertAlmostEqual(dynamic["shuffle_delta_mae"],
                sum(s["selection_mae"]-dynamic["normal"]["selection_mae"] for s in dynamic["shuffle"])/20)
            assignments = _read_csv(second/"shuffle_00.csv")
            indexed = {r["id"]:r for r in _read_csv(second/"normal_predictions.csv")}
            self.assertEqual(set(indexed),{r["donor_id"] for r in assignments})
            for r in assignments:
                self.assertEqual(r["gate_a"],indexed[r["donor_id"]]["gate_a"])
                self.assertEqual(r["present_v"],indexed[r["donor_id"]]["present_v"])

    def test_all_nine_validation_reports_required_before_test_label_context(self):
        lock = {"recipe_key":"abc","sources":{"probe":"hash"},"recipe":{"mode":"frozen","head":"scalar"}}
        with tempfile.TemporaryDirectory(dir=io.ROOT/".runtime"/"tmp") as tmp, \
             patch.object(io, "ROOT", Path(tmp)), patch.object(teacher, "ROOT",Path(tmp)), \
             patch.object(io, "require_confirmed",return_value=lock), \
             patch.object(io,"check_base",return_value={"checkpoint_sha256":"base"}):
            path = teacher.cache_path("mosi")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic")
            for seed in io.SEEDS:
                for variant in routing.VARIANTS:
                    if (seed,variant) == (3333,"C"):
                        with patch("comor_v2.stage15_run.Context",side_effect=AssertionError("test labels opened")):
                            with self.assertRaisesRegex(RuntimeError, "missing"):
                                routing.unlock_test("mosi",1111,device="cpu")
                    identity = routing._fit_identity("mosi",variant,seed,lock,"base","payload",file_hash(path),0.)
                    run = routing.run_dir("mosi",variant,seed)
                    save = run/"router.pt"
                    io.atomic_save(save, {"fixture":1})
                    io.write_json(run/"valid"/"report.json", {"identity":identity,"split":"valid",
                                  "router_sha256":file_hash(save),"shuffles":20})
            self.assertEqual(len(routing.require_router_grid("mosi",lock)),9)
            self.assertNotEqual(routing.run_dir("mosi","C",1111), routing.run_dir("mosi","C",1111,.1))
            (routing.run_dir("mosi","P",2222)/"router.pt").write_bytes(b"mismatched")
            with self.assertRaisesRegex(ValueError,"mismatched"):
                routing.require_router_grid("mosi",lock)

    def test_train_save_restore_and_validation_only_orchestration(self):
        table = fixture()
        loader = batches(table)
        ids = [sid for batch in loader for sid in batch["id"]]
        lock = {"recipe_key":"xyz", "sources":{"tiny":1}, "recipe":{"mode":"frozen","head":"scalar"}}
        ctx = SimpleNamespace(device="cpu", spec=SimpleNamespace(scale=3.),
                              cache={"splits":{"train":{"ids":ids, **table}}},
                              splits={"train":SimpleNamespace(ids=ids, quality=table["quality"].numpy())},
                              sources=lock["sources"], loader=lambda *args,**kwargs: loader)
        utility = dict(ids=ids, presence=table["presence"], utility_target=table["target"],
                       utility_weight=table["weight"], payload_sha256="utility")
        with tempfile.TemporaryDirectory(dir=io.ROOT/".runtime"/"tmp") as tmp, \
             patch.object(io,"ROOT",Path(tmp)), patch.object(teacher,"ROOT",Path(tmp)), \
             patch.object(io,"require_confirmed",return_value=lock), \
             patch.object(teacher,"load_utility",return_value=utility), \
             patch("comor_v2.stage15_run.Context",return_value=ctx) as context, \
             patch("comor_v2.stage15_run.restore_base",return_value=(ToyBase(),"tinysha")):
            path = teacher.cache_path("mosi")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"tiny")
            base = io.base_dir("mosi",lock["recipe"],1111)
            ref = base/"valid"/"g_reference.csv"
            rows,_ = corner_reference(ToyBase(),loader,"mosi",3.)
            _write_csv(ref,rows)
            io.write_json(base/"complete.json", {"reference_sha256":file_hash(ref)})
            scores = routing.fit_and_validate("mosi",1111,device="cpu")
            self.assertEqual(context.call_args.kwargs["labels"], ("train","valid"))
            for variant in routing.VARIANTS:
                run = routing.run_dir("mosi",variant,1111)
                s = scores[variant]
                self.assertEqual(s["router_sha256"],file_hash(run/"router.pt"))
                self.assertEqual(s["fit"]["joint_backbone_forwards"],0)
                self.assertEqual(s["identity"]["base_sha256"],"tinysha")
                self.assertFalse((run/"test").exists())
            with patch.object(routing, "fit_router",side_effect=AssertionError("unexpected re-fit")):
                self.assertEqual(scores, routing.fit_and_validate("mosi",1111,device="cpu"))
            ref.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                routing._base_reference(ctx,ToyBase(),"mosi","valid",1111,lock,loader)
            orphan = base/"test"/"g_reference.csv"
            orphan.parent.mkdir(parents=True)
            orphan.write_text("partial")
            regenerated = routing._base_reference(ctx,ToyBase(),"mosi","test",1111,lock,loader)
            self.assertEqual(rows,regenerated)
