"""Fit a small utility router on train OOF rows; evaluate fixed gates on a locked G*."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import stage15_io as io
from .evaluation import (_index, _read_csv, _score_rows, _write_csv, compare_reference,
                         gate_permutation, native_errors, paired_video_interval)
from .runtime import DEFAULT_BACKBONE, file_hash, fingerprint, write_json
from .stage15_model import fit_feature_stats, routing_features15, task_loss15


VARIANTS = ("G_cal", "P", "C")
FIT_STEPS = 100
LR = 1e-3


def run_dir(dataset, variant, seed, joint_loss_weight=0.):
    if dataset not in io.DATASETS or variant not in VARIANTS or seed not in io.SEEDS:
        raise ValueError("Unknown router run")
    weight = float(joint_loss_weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Joint loss weight must be finite and nonnegative")
    root = io.ROOT / "step_b" / dataset
    if weight > 0:
        root = root / ("joint_" + repr(weight))
    return io.checked(root / variant / f"seed_{seed}")


class UtilityRouter(nn.Module):
    def __init__(self, variant, mean, scale, constant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown router variant {variant}")
        self.variant = variant
        self.register_buffer("mean", mean.detach().float().clone())
        self.register_buffer("scale", scale.detach().float().clone())
        self.register_buffer("constant", constant.detach().float().clone())
        if variant != "G_cal":
            self.net = nn.Sequential(nn.Linear(10, 16), nn.GELU(), nn.Linear(16, 1)).float()
            nn.init.normal_(self.net[-1].weight, std=.01)
            nn.init.zeros_(self.net[-1].bias)
            self.bias = nn.Parameter(torch.zeros(2))

    def features(self, probabilities, quality, presence):
        return routing_features15(probabilities, quality, presence, self.mean, self.scale,
                                  pairwise=self.variant == "P")

    def logits(self, features):
        return self.net(features.float()).squeeze(-1) + self.bias

    def forward(self, batch):
        presence = batch["presence"].bool()
        if self.variant == "G_cal":
            gates = self.constant.expand_as(presence)
        else:
            features = self.features(batch["probabilities"], batch["quality"], presence)
            gates = self.logits(features).sigmoid()
        return gates * presence


def calibration(target, weight, presence):
    """Analytic minimizer of the per-modality utility-weighted soft-label BCE."""
    if target.ndim != 2 or target.shape[1] != 2 or target.shape != weight.shape or target.shape != presence.shape:
        raise ValueError("Expected matching [clips, A/V] target, weight, and presence")
    if (not torch.isfinite(target).all() or not torch.isfinite(weight).all()
            or (target < 0).any() or (target > 1).any() or (weight < 0).any()):
        raise ValueError("Invalid utility targets or weights")
    target, weight = target.float(), weight.float() * presence.bool()
    support = weight.sum(0)
    constant = torch.where(support > 0, (target * weight).sum(0) / support.clamp_min(1e-30), .5)
    return constant, weight


def training_table(ctx, utility):
    split = ctx.splits["train"]
    ids = list(split.ids)
    probe = ctx.cache["splits"]["train"]
    if probe["ids"] != ids or list(utility["ids"]) != ids or len(set(ids)) != len(ids):
        raise ValueError("Train OOF feature and utility IDs/order differ")
    presence = torch.as_tensor(probe["presence"]).bool()
    if not torch.equal(presence.cpu(), torch.as_tensor(utility["presence"]).bool().cpu()):
        raise ValueError("Train OOF feature and utility presence differ")
    table = {"probabilities": probe["probabilities"], "quality": split.quality, "presence": presence,
             "target": utility["utility_target"], "weight": utility["utility_weight"]}
    return {key: torch.as_tensor(value, device=ctx.device) for key, value in table.items()}


def fit_router(variant, seed, table, *, base=None, train_loader=None, dataset=None, scale=None,
               joint_loss_weight=0., steps=FIT_STEPS):
    if not math.isfinite(joint_loss_weight) or joint_loss_weight < 0 or steps < 1:
        raise ValueError("Invalid router fit budget")
    present = table["presence"].bool()
    target = table["target"].float()
    mean, scale_mu = fit_feature_stats(table["probabilities"], present)
    constant, weight = calibration(target, table["weight"], present)
    # Seed CPU initialization identically for P/C without resetting CUDA or the data stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        router = UtilityRouter(variant, mean.cpu(), scale_mu.cpu(), constant.cpu()).to(target.device)
    report = {"method": "analytic weighted BCE" if variant == "G_cal" else "AdamW full-batch weighted BCE",
              "train_clips": len(target), "weight_mass": weight.sum(0).tolist(), "constant": constant.tolist(),
              "lr": None if variant == "G_cal" else LR, "weight_decay": 0., "updates": 0,
              "effective_joint_loss_weight": 0. if variant == "G_cal" else joint_loss_weight,
              "joint_backbone_forwards": 0}
    if variant != "G_cal":
        denom = weight.sum()
        if denom.item() <= 0:
            raise ValueError("No train OOF utility weight")
        features = router.features(table["probabilities"], table["quality"], present).detach()
        optimizer = torch.optim.AdamW(router.parameters(), lr=LR, weight_decay=0.)
        if joint_loss_weight:
            if base is None or train_loader is None or dataset is None or scale is None:
                raise ValueError("Joint task gradients require the frozen base and labeled train loader")
            base.requires_grad_(False).eval()
            stream = iter(train_loader)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            values = F.binary_cross_entropy_with_logits(router.logits(features), target, reduction="none")
            loss = (weight * values).sum() / denom
            if joint_loss_weight:
                batch = next(stream, None)
                if batch is None:
                    stream = iter(train_loader)
                    batch = next(stream)
                out = base(batch, gate_override=router(batch))
                loss = loss + joint_loss_weight * task_loss15(out, batch, dataset, scale)
                report["joint_backbone_forwards"] += 1
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite router training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        report["updates"] = steps
    router.eval()
    with torch.no_grad():
        gates = router(table)
        means = gates.double().sum(0) / present.sum(0).clamp_min(1)
        report["train_gate_means"] = means.tolist()
        # Endpoints from the closed-form solution are legitimate Bernoulli predictions.
        report["train_bce"] = float((F.binary_cross_entropy(gates, target, reduction="none") * weight).sum()
                                    / weight.sum().clamp_min(1e-30))
    return router, report


@torch.inference_mode()
def infer(base, router, loader, scale, overrides=None):
    base.eval()
    router.eval()
    rows = []
    for batch in loader:
        present = batch["presence"].bool()
        ids = batch["id"]
        if overrides is None:
            gates = router(batch)
        else:
            gates = torch.as_tensor([overrides[i] for i in ids], dtype=torch.float32, device=present.device) * present
        out = base(batch, gate_override=gates)
        yhat = out["z_hat"].float().reshape(-1).mul(scale).tolist()
        for i, y, p, (a, v), (ga, gv) in zip(ids, batch["labels"].reshape(-1).tolist(), yhat,
                                              present.tolist(), gates.tolist(), strict=True):
            rows.append(dict(id=i, label=y, prediction=p, present_a=int(a), present_v=int(v),
                             gate_a=ga, gate_v=gv))
    _index(rows)
    return rows


def _aligned(ids, rows):
    indexed = _index(rows)
    if set(ids) != indexed.keys():
        raise ValueError("Controlled inference returned a different set of sample IDs")
    return [indexed[i] for i in ids]


def evaluate_router(base, router, loader, reference, scale, dataset, split, seed, directory,
                    train_means, *, gcal_rows=None, shuffles=20):
    """Same immutable neural weights in every intervention; overrides alter attended Null interpolation."""
    directory = io.checked(directory)
    normal = infer(base, router, loader, scale)
    _write_csv(io.checked(directory / "normal_predictions.csv"), normal)
    ids = [r["id"] for r in normal]
    original = {r["id"]: (r["gate_a"], r["gate_v"]) for r in normal}

    def controlled(controls):
        if all(original[i] == tuple(gates) for i, gates in controls.items()):
            return normal
        return _aligned(ids, infer(base, router, loader, scale, controls))

    def fixed(gates):
        return {r["id"]: (float(gates[0]) * r["present_a"], float(gates[1]) * r["present_v"]) for r in normal}

    mean_rows = controlled(fixed(train_means))
    _write_csv(io.checked(directory / "mean_gate_predictions.csv"), mean_rows)
    gcal = _aligned(ids, gcal_rows) if gcal_rows is not None else controlled(fixed(router.constant.tolist()))
    calibration_gates = fixed(router.constant.tolist())
    for reference_row, row in zip(gcal, normal):
        if (tuple(float(reference_row[k]) for k in ("gate_a", "gate_v")) != calibration_gates[row["id"]]
                or any(float(reference_row[k]) != float(row[k]) for k in ("label","present_a","present_v"))):
            raise ValueError("G_cal control differs in calibration, labels, or availability")
    _write_csv(io.checked(directory / "gcal_predictions.csv"), gcal)
    matched = _aligned(ids, reference)
    errors = native_errors(normal, dataset)
    paired = {}
    natural = [dict(r, prediction=float(r["natural"])) for r in matched]
    for name, rows in (("mean_gate", mean_rows), ("g_cal", gcal), ("g_star", natural)):
        paired[name] = paired_video_interval(ids, native_errors(rows, dataset) - errors, seed)
    shuffled_scores = []
    changes = np.zeros(len(ids), dtype=np.float64)
    for n in range(shuffles):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(split == "test"), n]))
        donors = gate_permutation(normal, rng)
        shuffled = controlled({i: original[donor] for i, donor in donors.items()})
        shuffled_scores.append(_score_rows(shuffled, dataset))
        changes += native_errors(shuffled, dataset) - errors
        _write_csv(io.checked(directory / f"shuffle_{n:02d}.csv"),
                   [dict(r, donor_id=donors[r["id"]]) for r in shuffled])
    paired["shuffle"] = paired_video_interval(ids, changes / shuffles, seed)
    gate_stats = {}
    for m in ("a", "v"):
        values = np.asarray([r[f"gate_{m}"] for r in normal if r[f"present_{m}"]])
        gate_stats[m] = {"n": int(values.size), "mean": float(values.mean()) if values.size else None,
                         "std": float(values.std()) if values.size else None}
    report = {"normal": _score_rows(normal, dataset), "mean_gate": _score_rows(mean_rows, dataset),
              "g_cal": _score_rows(gcal, dataset), "g_star": _score_rows(natural, dataset),
              "shuffle": shuffled_scores, "shuffle_delta_mae": paired["shuffle"]["mean"],
              "paired_control_minus_normal": paired, "utility_correlation": compare_reference(normal, matched),
              "observed_gate_statistics": gate_stats}
    return report


def _fit_identity(dataset, variant, seed, lock, base_sha, utility_sha, cache_sha, joint):
    return dict(dataset=dataset, variant=variant, seed=seed, recipe_key=lock["recipe_key"],
                sources_key=fingerprint(lock["sources"]), base_sha256=base_sha,
                utility_payload_sha256=utility_sha, utility_file_sha256=cache_sha,
                joint_loss_weight=float(joint), steps=FIT_STEPS, lr=LR, weight_decay=0.,
                router_source_sha256=file_hash(Path(__file__)), format=1)


def _restore(path, identity, device):
    payload = torch.load(io.checked(path), map_location="cpu", weights_only=True)
    if payload["identity"] != identity:
        raise ValueError(f"Router checkpoint identity mismatch at {path}")
    state = payload["state"]
    router = UtilityRouter(identity["variant"], state["mean"], state["scale"], state["constant"])
    router.load_state_dict(state, strict=True)
    return router.to(device).eval(), payload["fit"]


def _base_reference(ctx, model, dataset, split, seed, lock, loader):
    base = io.base_dir(dataset, lock["recipe"], seed)
    path = io.checked(base / split / "g_reference.csv")
    marker = io.checked((base if split == "valid" else base / "test") / "complete.json")
    if split == "valid" or marker.is_file():
        record = io.read(marker)
        if split == "test":
            parent = io.read(base / "complete.json")
            if record["checkpoint_sha256"] != parent["checkpoint_sha256"] or record["recipe_key"] != lock["recipe_key"]:
                raise ValueError(f"Test reference does not belong to the paired base at {base}")
        if not path.is_file() or file_hash(path) != record.get("reference_sha256"):
            raise ValueError(f"Five-condition reference checksum mismatch in {base}/{split}")
        return _read_csv(path)
    # The base test exporter can be writing this CSV concurrently. Publish from its
    # committed checksum only; otherwise evaluate in memory after the test grid guard.
    from .stage15_eval import corner_reference
    return corner_reference(model, loader, dataset, ctx.spec.scale)[0]


def _validate_completion(path, split, identity):
    report = io.read(path / split / "report.json")
    if (report["identity"] != identity or report["split"] != split
            or report["router_sha256"] != file_hash(io.checked(path / "router.pt"))
            or report.get("shuffles") != 20):
        raise ValueError(f"Stale or mismatched router completion at {path}/{split}")
    return report


def _evaluate_saved(ctx, model, dataset, variant, seed, split, run, lock, identity, reference, gcal_rows):
    report_path = io.checked(run / split / "report.json")
    if report_path.is_file():
        return _validate_completion(run, split, identity)
    router, fit = _restore(run / "router.pt", identity, ctx.device)
    loader = ctx.loader(split, lock["recipe"], seed)
    report = evaluate_router(model, router, loader, reference, ctx.spec.scale, dataset, split, seed,
                             run / split, fit["train_gate_means"], gcal_rows=gcal_rows)
    if split == "test" and dataset == "sims":
        from .posthoc import report_sims
        report_sims(ctx.path, io.checked(run / split), 20)
    report.update(identity=identity, fit=fit, shuffles=20, split=split,
                  router_sha256=file_hash(io.checked(run / "router.pt")))
    write_json(report_path, report)
    return report


def fit_and_validate(dataset, seed, joint_loss_weight=0., *, backbone=DEFAULT_BACKBONE, device=None):
    from .stage15_run import Context, restore_base
    from .stage15_teacher import load_utility, cache_path

    directory = run_dir(dataset, "G_cal", seed, joint_loss_weight)
    lock = io.require_confirmed(dataset)
    with io.claim(directory.parent.parent / ".claims" / f"fit_{seed}.lock") as acquired:
        if not acquired:
            raise RuntimeError("Another worker is fitting this paired router seed")
        ctx = Context(dataset, labels=("train", "valid"), backbone=backbone, device=device)
        if fingerprint(ctx.sources) != fingerprint(lock["sources"]):
            raise ValueError("Router context differs from locked parent recipe")
        utility = load_utility(dataset, lock, list(ctx.splits["train"].ids))
        cache_sha = file_hash(cache_path(dataset))
        table = training_table(ctx, utility)
        base, base_sha = restore_base(ctx, lock, seed)
        base.requires_grad_(False).eval()
        reference = _base_reference(ctx, base, dataset, "valid", seed, lock, ctx.loader("valid", lock["recipe"], seed))
        scores, gcal = {}, None
        for variant in VARIANTS:
            run = run_dir(dataset, variant, seed, joint_loss_weight)
            identity = _fit_identity(dataset, variant, seed, lock, base_sha, utility["payload_sha256"],
                                     cache_sha, joint_loss_weight)
            path = io.checked(run / "router.pt")
            if not path.is_file():
                joint = joint_loss_weight if variant != "G_cal" else 0.
                # Rebuild an equally seeded train stream for P and C.
                train = ctx.loader("train", lock["recipe"], seed, shuffle=True) if joint else None
                router, fit = fit_router(variant, seed, table, base=base, train_loader=train, dataset=dataset,
                                         scale=ctx.spec.scale, joint_loss_weight=joint)
                io.atomic_save(path, {"state": {k:v.cpu() for k,v in router.state_dict().items()},
                                      "identity":identity, "fit":fit})
            scores[variant] = _evaluate_saved(ctx, base, dataset, variant, seed, "valid", run, lock,
                                              identity, reference, gcal)
            if variant == "G_cal":
                gcal = _read_csv(io.checked(run / "valid" / "normal_predictions.csv"))
        return scores


def require_router_grid(dataset, lock, joint_loss_weight=0.):
    """Prove all paired validation artifacts and their static parents before loading test labels."""
    from .stage15_teacher import cache_path

    validations = {}
    teacher_path = cache_path(dataset)
    cache_sha = file_hash(teacher_path)
    # The identity check below binds to the teacher cache that exists now, including the OOF payload.
    utility_sha = None
    for seed in io.SEEDS:
        base_sha = io.check_base(dataset, lock["recipe"], seed)["checkpoint_sha256"]
        for variant in VARIANTS:
            run = run_dir(dataset, variant, seed, joint_loss_weight)
            report_path = io.checked(run / "valid" / "report.json")
            if not report_path.is_file():
                raise RuntimeError(f"Complete the three paired validity runs before test unlock: missing {report_path}")
            if utility_sha is None:
                utility_sha = io.read(report_path)["identity"]["utility_payload_sha256"]
            identity = _fit_identity(dataset, variant, seed, lock, base_sha, utility_sha, cache_sha,
                                     joint_loss_weight)
            _validate_completion(run, "valid", identity)
            validations[seed, variant] = identity
    return validations


def unlock_test(dataset, seed, joint_loss_weight=0., *, backbone=DEFAULT_BACKBONE, device=None):
    from .stage15_run import Context, restore_base

    directory = run_dir(dataset, "G_cal", seed, joint_loss_weight)
    lock = io.require_confirmed(dataset)
    grid = require_router_grid(dataset, lock, joint_loss_weight)
    with io.claim(directory.parent.parent / ".claims" / f"test_{seed}.lock") as acquired:
        if not acquired:
            raise RuntimeError("Another worker is evaluating this paired test seed")
        runs = {v:run_dir(dataset, v, seed, joint_loss_weight) for v in VARIANTS}
        if all(io.checked(run / "test" / "report.json").is_file() for run in runs.values()):
            return {v:_validate_completion(run, "test", grid[seed,v]) for v,run in runs.items()}
        ctx = Context(dataset, labels=("test",), backbone=backbone, device=device)
        if fingerprint(ctx.sources) != fingerprint(lock["sources"]):
            raise ValueError("Test context differs from locked parent recipe")
        base, base_sha = restore_base(ctx, lock, seed)
        base.requires_grad_(False).eval()
        if base_sha != grid[seed, "G_cal"]["base_sha256"]:
            raise ValueError("Restored base differs from the paired validation model")
        reference = _base_reference(ctx, base, dataset, "test", seed, lock, ctx.loader("test", lock["recipe"], seed))
        scores, gcal = {}, None
        for variant in VARIANTS:
            run = run_dir(dataset, variant, seed, joint_loss_weight)
            scores[variant] = _evaluate_saved(ctx, base, dataset, variant, seed, "test", run, lock,
                                              grid[seed, variant], reference, gcal)
            if variant == "G_cal":
                gcal = _read_csv(io.checked(run / "test" / "normal_predictions.csv"))
        return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=io.DATASETS)
    parser.add_argument("--seed", required=True, type=int, choices=io.SEEDS)
    parser.add_argument("--joint-loss-weight", default=0., type=float,
                        help="Adds one train task microbatch per P/C update at positive weight; G_cal always uses the analytic utility optimum")
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--unlock-test", action="store_true", help="Require all nine validation records, then evaluate test")
    args = parser.parse_args(argv)
    function = unlock_test if args.unlock_test else fit_and_validate
    results = function(args.dataset, args.seed, args.joint_loss_weight, backbone=args.backbone)
    for variant, scores in results.items():
        print(f"{variant} {scores['split']} MAE={scores['normal']['selection_mae']:.6f}", flush=True)
