"""Nested, source-video-grouped text experts for the Stage 1.6 train-only stack."""
from itertools import islice
import json
import math
from pathlib import Path

import torch

from .data import SPECS, fit_statistics
from .evaluation import metrics
from .oof_probe import _digest
from .runtime import atomic_target, file_hash, write_json
from .stage15_io import locked_recipe, lock_path
from .stage15_model import task_loss15
from .stage15_run import train_config
from .stage16_context import Context
from .stage15_teacher import cache_path, fold_plan, load_utility
from .stage16_io import checked
from .trainer import parameter_groups, restore_checkpoint, save_checkpoint

KINDS = ("inner", "T1", "T2")


def _directory(root, dataset, kind, fold):
    if dataset not in SPECS or kind not in KINDS or type(fold) is not int or fold not in range(5):
        raise ValueError("Invalid nested OOF dataset, role or fold")
    return checked(Path(root) / "oof" / dataset / kind / f"fold_{fold}")


def _save(path, payload):
    with atomic_target(checked(path)) as tmp:
        torch.save(payload, tmp)


def _read(path):
    return json.loads(checked(path).read_text(encoding="utf-8"))


def _roles(ids, folds, kind, k):
    if kind not in KINDS or type(k) is not int or k not in range(5):
        raise ValueError("Invalid teacher role or fold")
    folds = torch.as_tensor(folds)
    if folds.shape != (len(ids),) or set(folds.tolist()) != set(range(5)) or len(set(ids)) != len(ids):
        raise ValueError("Five complete, disjoint folds with unique IDs required")
    inner = (k + 1) % 5
    outer_held = folds == k
    stop = (folds == inner) if kind == "inner" else torch.zeros_like(outer_held)
    masks = {"fit": ~(outer_held | stop), "early_stop": stop, "outer_held": outer_held}
    indices = {name: mask.nonzero().flatten().tolist() for name, mask in masks.items()}
    role_ids = {name: [ids[i] for i in ix] for name, ix in indices.items()}
    videos = {name: sorted({sid.split("$_$", 1)[0] for sid in samples}) for name, samples in role_ids.items()}
    if sum(len(v) for v in videos.values()) != len(set().union(*videos.values())):
        raise ValueError("Source video leakage between fit, early-stop and outer holdout")
    return indices, role_ids, videos


def _upstream(ctx, lock):
    if ctx.sources != lock["sources"] or (lock["recipe"]["epochs"], lock["recipe"]["patience"]) != (20, 5):
        raise ValueError("Stage 1.5 input identity or declared 20-epoch/5-patience recipe differs")
    return {"recipe_key": lock["recipe_key"], "recipe_sha256": _digest(lock["recipe"]),
            "sources_sha256": _digest(ctx.sources), "recipe_lock_sha256": file_hash(lock_path(ctx.dataset)),
            "input_sha256": ctx.cache["data_sha256"], "probe_sha256": ctx.cache["payload_sha256"],
            "legacy_G_cache_sha256": file_hash(cache_path(ctx.dataset))}


@torch.inference_mode()
def _predict(model, stream, ids, native_labels):
    """Read z directly, retaining full unrounded native-unit precision for MAE."""
    model.eval()
    expected = dict(zip(ids, map(float, native_labels), strict=True))
    rows = {}
    for batch in stream:
        out = model(batch)["z_hat"].detach().double().reshape(-1).cpu()
        y = batch["labels"].detach().double().reshape(-1).cpu()
        for sid, pred, target in zip(batch["id"], out.tolist(), y.tolist(), strict=True):
            if sid in rows or sid not in expected or target != expected[sid] or not math.isfinite(pred):
                raise ValueError("Prediction IDs, labels or finite scores disagree with held split")
            rows[sid] = pred
    if rows.keys() != expected.keys() or not rows:
        raise ValueError("Incomplete held prediction coverage")
    return torch.tensor([rows[sid] for sid in ids], dtype=torch.float64)


def _fit(model, train, selection, *, recipe, dataset, scale, fixed, checkpoint, identity):
    """Stage 1.5 optimizer and accumulation; fixed refits retain the full LR horizon."""
    cfg = train_config(recipe)
    if (selection is None) == (fixed is None):
        raise ValueError("Choose either inner epoch selection or fixed outer refit")
    if fixed is not None and (type(fixed) is not int or not 1 <= fixed <= cfg.epochs):
        raise ValueError("Fixed epoch outside the original LR horizon")
    steps_per_epoch = math.ceil(len(train) / cfg.accumulation)
    if not steps_per_epoch:
        raise ValueError("Empty fit split")
    horizon = cfg.epochs * steps_per_epoch
    warmup = max(1, math.ceil(horizon * cfg.warmup))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = min(1., (step - warmup) / max(1, horizon - warmup))
        return .5 * (1 + math.cos(math.pi * phase))

    groups = parameter_groups(model, cfg)
    params = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    history, best, best_epoch = [], math.inf, None
    for epoch in range(1, (fixed or cfg.epochs) + 1):
        model.train()
        iterator = iter(train)
        total, count = 0., 0
        while window := list(islice(iterator, cfg.accumulation)):
            n = sum(b["labels"].numel() for b in window)
            n_sign = sum(int((b["labels"] != 0).sum()) for b in window) if dataset == "mosi" else n
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                loss = task_loss15(model(batch), batch, dataset, scale, (n, n_sign))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite text-expert loss")
                loss.backward()
                total += loss.detach().item() * n
            torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            count += n
        entry = {"epoch": epoch, "train_loss": total / count, "scheduler_step": scheduler.last_epoch}
        if selection is not None:
            stream, ids, labels = selection
            predictions = _predict(model, stream, ids, labels)
            mae = metrics(dataset, labels, (predictions.float() * scale).numpy())["selection_mae"]
            entry["inner_native_mae"] = mae
            if mae < best:
                best, best_epoch = mae, epoch
                save_checkpoint(model, checked(checkpoint), identity=identity, epoch=epoch, valid_mae=mae)
        history.append(entry)
        if selection is not None and epoch - best_epoch >= cfg.patience:
            break
    if fixed is not None:
        best, best_epoch = None, fixed
        save_checkpoint(model, checked(checkpoint), identity=identity, epoch=fixed, valid_mae=None)
    restored_epoch, restored_mae = restore_checkpoint(model, checked(checkpoint), identity)
    if (restored_epoch, restored_mae) != (best_epoch, best):
        raise ValueError("Text expert failed to restore selected checkpoint")
    model.eval()
    return best_epoch, best, history, horizon


def oof_task(root, dataset, kind, fold):
    directory = _directory(root, dataset, kind, fold)
    directory.mkdir(parents=True, exist_ok=True)
    ctx = Context(dataset, labels=("train",))
    lock = locked_recipe(dataset)
    sources = _upstream(ctx, lock)
    split = ctx.splits["train"]
    assignment, split_seed = fold_plan(split.ids, ctx.cache)
    indices, roles, videos = _roles(split.ids, assignment, kind, fold)
    seed = (12026 if kind == "T2" else 2026) + fold
    inner = _directory(root, dataset, "inner", fold)
    fixed = None
    if kind != "inner":
        selected = _read(inner / "run.json")
        inner_identity = selected["identity"]
        _, inner_roles, inner_videos = _roles(split.ids, assignment, "inner", fold)
        if (inner_identity["upstream"] != sources or inner_identity["sample_roles"] != inner_roles
                or inner_identity["video_roles"] != inner_videos or inner_identity["kind"] != "inner"
                or inner_identity["fold"] != fold or inner_identity["model_seed"] != 2026 + fold
                or inner_identity["protocol"] != Path(root).name
                or selected["checkpoint_sha256"] != file_hash(inner / "checkpoint.pt")):
            raise ValueError("Invalid parent inner selection")
        fixed = selected["e_k"]
    receipt = {"protocol": Path(root).name, "dataset": dataset, "kind": kind, "fold": fold,
               "early_stop_fold": (fold + 1) % 5 if kind == "inner" else None,
               "model_seed": seed, "split_seed": split_seed, "sample_roles": roles, "video_roles": videos,
               "role": "select_on_inner" if kind == "inner" else "refit_from_pretrained",
               "e_k_locked": fixed, "upstream": sources, "horizon_epochs": lock["recipe"]["epochs"],
               "inner_run_sha256": None if kind == "inner" else file_hash(inner / "run.json")}
    stats = fit_statistics(split, indices["fit"])
    receipt["statistics_sha256"] = _digest(stats)
    # Fresh local base on every role, including T1 after inner selection. No model state crosses the boundary.
    model = ctx.make_model(lock["recipe"], seed, variant="T")

    def loader(role, *, shuffle=False):
        return ctx.loader("train", lock["recipe"], seed, indices=indices[role], statistics=stats, shuffle=shuffle)

    selection = None
    if kind == "inner":
        selection = loader("early_stop"), roles["early_stop"], split.labels[indices["early_stop"]]
    ckpt, run, log = (directory / name for name in ("checkpoint.pt", "run.json", "history.json"))
    epoch, mae, history, horizon = _fit(model, loader("fit", shuffle=True), selection,
                                        recipe=lock["recipe"], dataset=dataset, scale=ctx.spec.scale,
                                        fixed=fixed, checkpoint=ckpt, identity=receipt)
    paths = [ckpt, run, log]
    report = {"identity": receipt, "e_k": epoch, "inner_native_mae": mae,
              "epochs_run": len(history), "scheduler_horizon_steps": horizon,
              "checkpoint_sha256": file_hash(ckpt)}
    if kind != "inner":
        labels = torch.as_tensor(split.labels[indices["outer_held"]], dtype=torch.float64)
        z_hat = _predict(model, loader("outer_held"), roles["outer_held"], labels)
        held = directory / "held.pt"
        _save(held, {"ids": roles["outer_held"], "z_hat": z_hat, "labels_native": labels,
                     "scale": ctx.spec.scale, "identity_sha256": _digest(receipt)})
        report["held_sha256"] = file_hash(held)
        paths.append(held)
    write_json(checked(log), history)
    write_json(checked(run), report)
    return paths


def _g_rows(ctx, lock, ids, folds):
    teacher = load_utility(ctx.dataset, lock, ids)
    labels = torch.as_tensor(ctx.splits["train"].labels, dtype=torch.float64)
    available = torch.tensor([[len(ctx.splits["train"].sequences[m][i]) > 0 for m in ("audio", "vision")]
                              for i in range(len(ids))])
    scale = ctx.spec.scale
    probe = ctx.cache["splits"]["train"]
    if (teacher["teacher_variant"] != "G" or teacher["scale"] != scale
            or teacher["dataset"] != ctx.dataset or list(teacher["ids"]) != list(ids)
            or not torch.equal(labels, teacher["labels"].double())
            or not torch.equal(teacher["fold"], folds) or not torch.equal(probe["presence"], available)
            or not torch.equal(teacher["presence"], available) or teacher["natural"].shape != labels.shape):
        raise ValueError("G teacher scale, sample labels, source folds or presence mismatch")
    quality = torch.as_tensor(ctx.splits["train"].quality)
    prob = probe["probabilities"]
    if (prob.shape != (len(ids), 3, 7) or quality.shape != (len(ids), 2)
            or not torch.isfinite(teacher["natural"]).all() or not torch.isfinite(quality).all()
            or not torch.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all()
            or not torch.allclose(prob.sum(-1), torch.ones_like(prob[..., 0]), atol=1e-5)
            or not ((quality >= 0) & (quality <= 1)).all()):
        raise ValueError("Nonfinite or invalid train-only diagnostic features or expert predictions")
    return {"ids": list(ids), "z": labels / scale, "G": teacher["natural"].double() / scale,
            "fold": folds, "presence": available, "quality": quality, "probabilities": prob,
            "scale": scale, "G_payload_sha256": teacher["payload_sha256"]}


def merge_task(root, dataset):
    ctx = Context(dataset, labels=("train",), device="cpu")
    lock = locked_recipe(dataset)
    sources = _upstream(ctx, lock)
    split = ctx.splits["train"]
    ids = split.ids
    assignment, _ = fold_plan(ids, ctx.cache)
    table = _g_rows(ctx, lock, ids, assignment)
    folds_summary = []
    for kind in ("T1", "T2"):
        predictions = torch.full((len(ids),), float("nan"), dtype=torch.float64)
        for fold in range(5):
            directory = _directory(root, dataset, kind, fold)
            run = _read(directory / "run.json")
            inner_run = _directory(root, dataset, "inner", fold) / "run.json"
            selected = _read(inner_run)
            idx, roles, videos = _roles(ids, assignment, kind, fold)
            identity = run["identity"]
            seed = (2026 if kind == "T1" else 12026) + fold
            if (identity["upstream"] != sources or identity["dataset"] != dataset
                    or identity["protocol"] != Path(root).name or identity["sample_roles"] != roles
                    or identity["video_roles"] != videos or identity["kind"] != kind
                    or (identity["fold"], identity["model_seed"]) != (fold, seed)
                    or not 1 <= run["e_k"] <= lock["recipe"]["epochs"]
                    or identity["e_k_locked"] != run["e_k"] or selected["e_k"] != run["e_k"]
                    or identity["inner_run_sha256"] != file_hash(inner_run)
                    or run["checkpoint_sha256"] != file_hash(directory / "checkpoint.pt")
                    or run["held_sha256"] != file_hash(directory / "held.pt")):
                raise ValueError("Expert fold recipe, selection parent, checkpoint or predictions changed")
            row = torch.load(checked(directory / "held.pt"), weights_only=True, map_location="cpu")
            held_idx = idx["outer_held"]
            z_hat, labels = row["z_hat"].double(), row["labels_native"].double()
            if (row["ids"] != roles["outer_held"] or row["scale"] != ctx.spec.scale
                    or row["identity_sha256"] != _digest(identity)
                    or not torch.equal(labels, torch.as_tensor(split.labels[held_idx], dtype=torch.float64))
                    or z_hat.shape != (len(held_idx),) or not torch.isfinite(z_hat).all()):
                raise ValueError("Held predictions or labels differ from official train split")
            predictions[held_idx] = z_hat
            folds_summary.append({"kind": kind, "fold": fold, "seed": seed, "e_k": run["e_k"],
                                  "run_sha256": file_hash(directory / "run.json"),
                                  "held_sha256": run["held_sha256"]})
        if not torch.isfinite(predictions).all():
            raise ValueError("Incomplete train OOF coverage")
        table[kind] = predictions
    table.update(protocol=Path(root).name, dataset=dataset, upstream=sources)
    path = checked(Path(root) / "oof" / dataset / "experts_train.pt")
    _save(path, table)
    manifest = checked(path.parent / "merge.json")
    write_json(manifest, {"dataset": dataset, "scale": ctx.spec.scale, "n": len(ids), "sources": sources,
                          "folds": folds_summary, "units": "all scores divided by dataset scale",
                          "table_sha256": file_hash(path)})
    split_manifest = checked(path.parent / "folds.json")
    roles_per_fold = []
    for fold in range(5):
        _, inner_roles, inner_videos = _roles(ids, assignment, "inner", fold)
        _, outer_roles, outer_videos = _roles(ids, assignment, "T1", fold)
        roles_per_fold.append({"outer_fold": fold, "inner_stop_fold": (fold + 1) % 5,
                               "inner": {"ids": inner_roles, "videos": inner_videos},
                               "outer_refit": {"ids": outer_roles, "videos": outer_videos}})
    write_json(split_manifest, {"split": "train", "ids": ids, "fold": assignment.tolist(),
                                "probe_payload_sha256": sources["probe_sha256"], "roles": roles_per_fold})
    return [path, manifest, split_manifest]
