"""Cross-fitted endpoint utilities from five independent 7B global-gate models.

Only the official training split is used. Each G model trains for the locked
G* pilot's best epoch under its original scheduler horizon. Held fold videos
enter after training for endpoint scoring.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import SPECS, fit_statistics
from .oof_probe import _digest, grouped_folds, shapley_utilities, utility_targets
from .runtime import file_hash
from .stage15_io import ROOT, atomic_save, checked, claim, locked_recipe

CORNERS = ("00", "10", "01", "11")
FOLDS = 5
SCHEMA = "stage15-7b-oof-2"


def _teacher_epochs(locked):
    value = locked.get("teacher_epochs")
    if type(value) is not int or not 1 <= value <= locked["recipe"]["epochs"]:
        raise ValueError("Lock must specify a positive teacher_epochs within the original scheduler horizon")
    return value


def fold_plan(split_ids, cache):
    train = cache["splits"]["train"]
    ids = list(split_ids)
    if ids != list(train["ids"]):
        raise ValueError("Training IDs/order differ from the Stage 1 probe")
    seed = int(cache["config"]["probe"]["seed"])
    assignment = torch.from_numpy(grouped_folds(ids, seed, FOLDS))
    if not torch.equal(assignment, torch.as_tensor(train["fold"])):
        raise ValueError("Source-video fold assignment differs from the Stage 1 probe")
    return assignment, seed


def _directory(dataset, locked, fold):
    if dataset not in SPECS or not 0 <= fold < FOLDS:
        raise ValueError("Invalid dataset or fold")
    key = str(locked["recipe_key"])
    if key in ("", ".", "..") or Path(key).name != key:
        raise ValueError("Invalid recipe key")
    return checked(ROOT / dataset / "teacher" / key / f"fold_{fold}")


def cache_path(dataset):
    if dataset not in SPECS:
        raise ValueError("Invalid teacher dataset")
    return checked(ROOT / "cache" / f"oof_7b_utility_{dataset}.pt")


def _save(path, payload):
    atomic_save(path, {**payload, "payload_sha256": _digest(payload)})


def _load(path):
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item.get("payload_sha256") != _digest({k: v for k, v in item.items() if k != "payload_sha256"}):
        raise ValueError(f"Teacher payload checksum mismatch: {path}")
    return item


def _videos(ids):
    return sorted({sid.split("$_$", 1)[0] for sid in ids})


def _identity(dataset, locked, ids, folds, split_seed, fold):
    train_ids = [sid for sid, f in zip(ids, folds.tolist()) if f != fold]
    held_ids = [sid for sid, f in zip(ids, folds.tolist()) if f == fold]
    train_videos, held_videos = _videos(train_ids), _videos(held_ids)
    if not train_ids or not held_ids or set(train_videos) & set(held_videos):
        raise ValueError("Invalid or overlapping teacher video folds")
    return {
        "schema": SCHEMA, "teacher_code_sha256": file_hash(Path(__file__)),
        "dataset": dataset, "recipe_key": locked["recipe_key"],
        "recipe_sha256": _digest(locked["recipe"]), "sources_sha256": _digest(locked["sources"]),
        "fold": fold, "split_seed": split_seed, "model_seed": split_seed + fold,
        "selection": "locked_pilot_epoch", "teacher_epochs": _teacher_epochs(locked),
        "fit_ids": train_ids, "held_ids": held_ids, "fit_videos": train_videos,
        "held_videos": held_videos,
    }


def _check_held_rows(rows, expected_ids, labels, availability):
    mapping = {row["id"]: row for row in rows}
    if set(mapping) != set(expected_ids) or len(rows) != len(expected_ids):
        raise ValueError("Held-out predictions have duplicate or missing sample IDs")
    ordered = []
    for sid, label, present in zip(expected_ids, labels, availability, strict=True):
        row = mapping[sid]
        values = {k: float(row[k]) for k in ("label", "natural", *CORNERS)}
        if not np.isfinite(list(values.values())).all() or not np.isclose(
                values["label"], float(label), atol=1e-6, rtol=0):
            raise ValueError(f"Invalid held label or endpoint for {sid}")
        available = [row["present_a"], row["present_v"]]
        if any(x not in (0, 1) for x in available) or list(map(bool, available)) != list(map(bool, present)):
            raise ValueError(f"Held presence differs from stored observations for {sid}")
        gates = [float(row[k]) for k in ("gate_a", "gate_v")]
        if not all(0 <= g <= 1 for g in gates):
            raise ValueError(f"Invalid natural gate for {sid}")
        ordered.append(dict(id=sid, present_a=bool(available[0]), present_v=bool(available[1]),
                            gate_a=gates[0], gate_v=gates[1], **values))
    return ordered


def _held_values(ctx, held):
    labels = np.asarray(ctx.splits["train"].labels)[held]
    availability = ctx.cache["splits"]["train"]["presence"][held]
    return labels, availability


def _check_sources(ctx, locked):
    if _digest(ctx.sources) != _digest(locked["sources"]):
        raise ValueError("Locked base recipe refers to different data, cache, code or backbone")


def build_fold(ctx, locked, fold):
    """Claim independently, or skip if another job owns this fold."""
    from .stage15_run import train_base
    from .stage15_eval import corner_reference
    from .trainer import restore_checkpoint

    _check_sources(ctx, locked)
    split = ctx.splits["train"]
    folds, seed = fold_plan(split.ids, ctx.cache)
    identity = _identity(ctx.dataset, locked, split.ids, folds, seed, fold)
    directory = _directory(ctx.dataset, locked, fold)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "held_predictions.pt"
    with claim(directory / "teacher.lock") as owned:
        if not owned:
            return "claimed"
        if path.exists():
            if _load(path)["identity"] != identity:
                raise ValueError("Existing teacher fold belongs to another recipe")
            return "complete"
        fit = np.flatnonzero(folds.numpy() != fold)
        held = np.flatnonzero(folds.numpy() == fold)
        statistics = fit_statistics(split, fit)
        recipe = locked["recipe"]
        model = ctx.make_model(recipe, identity["model_seed"], variant="G")
        checkpoint = directory / "best_valid_mae.pt"
        if checkpoint.is_file():
            epoch, valid_mae = restore_checkpoint(model, checkpoint, identity)
            if epoch != identity["teacher_epochs"] or valid_mae is not None:
                raise ValueError("Interrupted teacher run has an incompatible fixed-epoch checkpoint")
        else:
            train = ctx.loader("train", recipe, identity["model_seed"], indices=fit, statistics=statistics, shuffle=True)
            train_base(model, train, None, recipe=recipe, seed=identity["model_seed"], dataset=ctx.dataset,
                       scale=ctx.spec.scale, directory=directory, identity=identity, fixed_epochs=identity["teacher_epochs"])
        holdout = ctx.loader("train", recipe, identity["model_seed"], indices=held, statistics=statistics)
        rows, _ = corner_reference(model, holdout, ctx.dataset, ctx.spec.scale)
        rows = _check_held_rows(rows, identity["held_ids"], *_held_values(ctx, held))
        _save(path, {"identity": identity, "rows": rows, "statistics_sha256": _digest(statistics),
                     "checkpoint_sha256": file_hash(checkpoint)})
    return "built"


def _assemble(dataset, locked, ids, folds, split_seed, rows, digests):
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError("All five folds must cover the official train IDs exactly once")
    ordered = [by_id[sid] for sid in ids]
    labels = torch.tensor([r["label"] for r in ordered], dtype=torch.float32)
    natural = torch.tensor([r["natural"] for r in ordered], dtype=torch.float32)
    endpoints = torch.tensor([[r[k] for k in CORNERS] for r in ordered], dtype=torch.float32)
    presence = torch.tensor([[r["present_a"], r["present_v"]] for r in ordered], dtype=torch.bool)
    scale = SPECS[dataset].scale
    losses = (endpoints - labels[:, None]).abs() / scale
    utilities = shapley_utilities(losses)
    tau, targets, weights = utility_targets(utilities, presence)
    payload = {"schema": SCHEMA, "teacher_code_sha256": file_hash(Path(__file__)),
               "dataset": dataset, "teacher_variant": "G", "teacher_epochs": _teacher_epochs(locked),
               "recipe_key": locked["recipe_key"], "recipe_sha256": _digest(locked["recipe"]),
               "sources": locked["sources"], "ids": list(ids), "fold": folds, "split_seed": split_seed,
               "fold_file_sha256": digests, "labels": labels, "natural": natural,
               "natural_gates": torch.tensor([[r["gate_a"], r["gate_v"]] for r in ordered]),
               "corners": list(CORNERS), "endpoints": endpoints, "scale": scale, "losses": losses,
               "utilities": utilities, "utility_target": targets, "utility_weight": weights,
               "presence": presence, "tau_u": tau, "units": "absolute_error_divided_by_dataset_scale"}
    if dataset == "sims":
        payload["utilities_clipped"] = shapley_utilities((endpoints.clamp(-scale, scale) - labels[:, None]).abs() / scale)
    return payload


def merge(ctx, locked, *, require=True):
    """Verify five immutable folds before publishing a single ID-aligned cache."""
    _check_sources(ctx, locked)
    split = ctx.splits["train"]
    assignment, seed = fold_plan(split.ids, ctx.cache)
    path = cache_path(ctx.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    with claim(path.with_suffix(".lock")) as owned:
        if not owned:
            return "claimed"
        rows, hashes = [], []
        for f in range(FOLDS):
            fold_path = _directory(ctx.dataset, locked, f) / "held_predictions.pt"
            if not fold_path.is_file():
                if require:
                    raise FileNotFoundError(f"Teacher fold {f} incomplete: {fold_path}")
                return "pending"
            artifact = _load(fold_path)
            identity = _identity(ctx.dataset, locked, split.ids, assignment, seed, f)
            if artifact["identity"] != identity:
                raise ValueError(f"Fold {f} does not match the locked recipe or video partition")
            if file_hash(fold_path.parent / "best_valid_mae.pt") != artifact["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch for teacher fold {f}")
            held = np.flatnonzero(assignment.numpy() == f)
            rows.extend(_check_held_rows(artifact["rows"], identity["held_ids"], *_held_values(ctx, held)))
            hashes.append(file_hash(fold_path))
        assembled = _assemble(ctx.dataset, locked, split.ids, assignment, seed, rows, hashes)
        if path.exists():
            if _load(path)["payload_sha256"] != _digest(assembled):
                raise ValueError("Existing combined teacher cache differs from the current folds")
            return "complete"
        _save(path, assembled)
        return "merged"


def load_utility(dataset, locked, ids):
    """Bind Step B to the exact Step A recipe, train ID order and held teacher artifacts."""
    cache = _load(cache_path(dataset))
    expected = {"schema": SCHEMA, "teacher_code_sha256": file_hash(Path(__file__)),
                "dataset": dataset, "recipe_key": locked["recipe_key"],
                "recipe_sha256": _digest(locked["recipe"]), "teacher_epochs": _teacher_epochs(locked),
                "ids": list(ids)}
    if any(cache.get(k) != v for k, v in expected.items()) or _digest(cache["sources"]) != _digest(locked["sources"]):
        raise ValueError("OOF teacher cache does not match locked recipe, source hashes or train IDs")
    folds = torch.from_numpy(grouped_folds(ids, cache["split_seed"], FOLDS))
    if not torch.equal(cache["fold"], folds):
        raise ValueError("Invalid OOF teacher fold assignments")
    hashes = [file_hash(_directory(dataset, locked, f) / "held_predictions.pt") for f in range(FOLDS)]
    if hashes != cache["fold_file_sha256"]:
        raise ValueError("Teacher fold files differ from the combined cache")
    return cache


def main(argv=None):
    from .stage15_run import Context
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(SPECS))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fold", type=int, choices=range(FOLDS), help="Build one numbered fold, 0 through 4")
    modes.add_argument("--worker", action="store_true", help="Claim unfinished folds, one model at a time")
    modes.add_argument("--merge-only", "--merge", action="store_true", help="Verify existing folds and merge on CPU")
    args = parser.parse_args(argv)
    locked = locked_recipe(args.dataset)
    ctx = Context(args.dataset, labels=("train",), device="cpu" if args.merge_only else None)
    if not args.merge_only:
        for fold in ([args.fold] if args.fold is not None else range(FOLDS)):
            print(f"{args.dataset} fold {fold}: {build_fold(ctx, locked, fold)}", flush=True)
    status = merge(ctx, locked, require=args.merge_only)
    print(f"{args.dataset} OOF cache: {status} ({cache_path(args.dataset)})", flush=True)
