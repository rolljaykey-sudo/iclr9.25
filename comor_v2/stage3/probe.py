"""Five train-only source folds and one full-train Stage 2 auxiliary probe."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..oof_probe import CoalitionProbe, grouped_folds
from ..runtime import fingerprint
from ..stage2.probe import BATCH, EPOCHS, LR, _checkpoint, _fit, _predict, _stream
from .data import open_part, save_npz, save_torch
from .protocol import DATASETS, atomic_json, check_split


def _validated(rows, ids):
    if any(len(column) != len(ids) or not np.isfinite(column).all() for column in rows.values()):
        raise ValueError("Nonfinite or misaligned probe outputs")
    if rows["probabilities"].shape != (len(ids), 3, 7):
        raise ValueError("Expected three seven-bin probe distributions")
    return dict(ids=np.asarray(ids, dtype=str), **rows)


def probe_train(root, ds):
    spec = DATASETS[ds]
    train = open_part(root, ds, "train", "probe")
    directory = Path(root) / ds / "probe"
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())
    assignment = grouped_folds(train.ids, seed=2026, folds=5)
    rows, roles = {}, []
    for fold in range(5):
        fit, held = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
        fit_ids = [train.ids[i] for i in fit]
        held_ids = [train.ids[i] for i in held]
        path = directory / f"fold_{fold}.pt"
        seed = 2026 + fold
        identity = {"fold": fold, "fit": fingerprint(fit_ids), "held": fingerprint(held_ids),
                    "raw_sha256": spec["sha256"], "epochs": EPOCHS, "seed": seed}
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError("Cached probe fold identity mismatch")
            model = CoalitionProbe(SimpleNamespace(**spec)).to(device)
            model.load_state_dict(state["weights"])
            model.eval()
            stats, hours = state["statistics"], state["training_gpu_hours"]
            del state
        else:
            model, stats, hours = _fit(train, fit, spec, device, seed=seed)
            checkpoint = _checkpoint(model, stats, spec, seed)
            save_torch(path, dict(checkpoint, identity=identity, training_gpu_hours=hours))
            del checkpoint
        predictions = _predict(model, _stream(train, stats, held), device, held_ids)
        for key, column in predictions.items():
            if key not in rows:
                rows[key] = np.empty((len(train.ids), *column.shape[1:]), dtype=column.dtype)
            rows[key][held] = column
        roles.append({"fold": fold, "seed": seed, "fit_ids": fit_ids, "held_ids": held_ids,
                      "training_gpu_hours": hours})
        del model
    rows["fold"] = assignment
    save_npz(directory / "train.npz", **_validated(rows, train.ids))
    full, stats, hours = _fit(train, range(len(train.ids)), spec, device, seed=2026)
    checkpoint = _checkpoint(full, stats, spec, 2026)
    save_torch(directory / "deploy.pt", dict(checkpoint, train_ids_sha256=fingerprint(train.ids)))
    summary = {"dataset": ds, "raw_sha256": spec["sha256"], "folds": roles,
               "deploy_fit_ids": train.ids, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
               "deploy_training_gpu_hours": hours,
               "training_gpu_hours": hours + sum(r["training_gpu_hours"] for r in roles)}
    atomic_json(directory / "manifest.json", summary)
    return summary


def load_probe(root, ds, device):
    spec = DATASETS[ds]
    data = torch.load(Path(root) / ds / "probe" / "deploy.pt", weights_only=True, map_location="cpu")
    if data["raw_sha256"] != spec["sha256"] or data["epochs"] != EPOCHS or data["seed"] != 2026:
        raise ValueError("Unexpected full-train probe identity")
    model = CoalitionProbe(SimpleNamespace(**spec))
    model.load_state_dict(data["weights"])
    return model.to(device).eval(), data["statistics"]


def probe_infer(root, ds, split, *, unlock_test=False):
    check_split(root, split, unlock_test=unlock_test)
    if split == "train":
        raise ValueError("Training features must come from held-out probe folds")
    prepared = open_part(root, ds, split, "probe", unlock_test=unlock_test)
    device = torch.device("cuda", torch.cuda.current_device())
    model, stats = load_probe(root, ds, device)
    raw = _predict(model, _stream(prepared, stats, None), device, prepared.ids)
    path = Path(root) / ds / "probe" / (split + ".npz")
    save_npz(path, **_validated(raw, prepared.ids))
    return path
