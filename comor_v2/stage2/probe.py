"""Grouped, fixed-epoch lightweight probe and OOF-centred visual evidence features."""
import json
import resource
from time import perf_counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..oof_probe import CoalitionProbe, grouped_folds, probe_loss
from ..stage16_features import _moments, _probe, features, visual_residual
from .data import Prepared, PreparedDataset, collate_batch, fit_statistics

EPOCHS = 15
BATCH = 128
LR = 1e-3


def _stream(prepared, stats, indices, *, fit=False, seed=2026):
    rows = PreparedDataset(prepared, stats, indices, labels=fit)
    return DataLoader(rows, batch_size=BATCH, shuffle=fit, collate_fn=collate_batch,
                      generator=torch.Generator().manual_seed(seed))


def _device_batch(batch, device):
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


def _fit(prepared, indices, spec, device, seed):
    torch.manual_seed(seed)
    stats = fit_statistics(prepared, indices)
    model = CoalitionProbe(SimpleNamespace(**spec)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = _stream(prepared, stats, indices, fit=True, seed=seed)
    model.train()
    torch.cuda.synchronize(device)
    started = perf_counter()
    for _ in range(EPOCHS):
        for raw in loader:
            batch = _device_batch(raw, device)
            pred, logits = model(batch)
            loss = probe_loss(pred, logits, batch, spec["scale"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite lightweight probe objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    torch.cuda.synchronize(device)
    return model.eval(), stats, (perf_counter() - started) / 3600


@torch.inference_mode()
def _forward(model, batch, device):
    pred, logits = model(_device_batch(batch, device))
    return {"reference": pred.float().cpu().numpy(), "probabilities": logits.float().softmax(-1).cpu().numpy(),
            "quality": batch["quality"].cpu().numpy(), "presence": batch["presence"].cpu().numpy()}


def _predict(model, loader, device, expected_ids):
    seen = []
    rows = {}
    for batch in loader:
        seen.extend(batch["id"])
        for key, col in _forward(model, batch, device).items():
            rows.setdefault(key, []).append(col)
    if seen != list(expected_ids):
        raise ValueError("Probe prediction rows differ from held/inference order")
    return {k: np.concatenate(v) for k, v in rows.items()}


def fit_feature_stats(oof):
    mean, scale = _moments(oof, range(3))
    return {"mean": mean, "scale": scale, "d_scale": 0.1}


def diagnostic_features(rows, feature_stats):
    """Use archived anchor/missingness semantics and its exact C_pred corroboration."""
    n = len(rows["presence"])
    zeros = np.zeros(n, dtype=np.float64)
    # The penultimate C_pred column is independent of the placeholder endpoints.
    coords = features(rows, "C_pred", feature_stats, zeros, zeros)
    mu = np.stack([_probe(rows, j)[1] for j in range(3)], axis=1)
    quality = np.where(rows["presence"], rows["quality"], 0.)
    return {"mu": mu, "r_V": visual_residual(rows, feature_stats),
            "U_T": coords[:, 5], "C_AV": coords[:, -2],
            "Q_A": quality[:, 0], "Q_V": quality[:, 1]}


def infer_batch(model, batch, feature_stats, device):
    rows = _forward(model, batch, device)
    rows.update(diagnostic_features(rows, feature_stats))
    return rows


def _checkpoint(model, stats, spec, seed, *, feature_stats=None):
    return {"weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "statistics": stats, "feature_stats": feature_stats,
            "seed": seed, "epochs": EPOCHS, "raw_sha256": spec["sha256"]}


def load_deploy(directory, spec, device):
    data = torch.load(Path(directory) / "deploy.pt", weights_only=True, map_location="cpu")
    if data["raw_sha256"] != spec["sha256"] or data["epochs"] != EPOCHS:
        raise ValueError("Lightweight deployment identity mismatch")
    model = CoalitionProbe(SimpleNamespace(**spec))
    model.load_state_dict(data["weights"], strict=True)
    return model.to(device).eval(), data["statistics"], data["feature_stats"]


def _save_rows(out, split, ids, rows, feature_stats):
    fields = {**rows, **diagnostic_features(rows, feature_stats)}
    if any(len(col) != len(ids) or not np.isfinite(col).all() for col in fields.values()):
        raise ValueError(f"Nonfinite or misaligned probe features on {split}")
    np.savez(out / f"{split}.npz", ids=np.array(ids), **fields)


def probe_task(root, ds, out):
    from .protocol import DATASETS

    directory, out = Path(root) / ds / "prepare", Path(out)
    spec = DATASETS[ds]
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (info["raw_sha256"] != spec["sha256"] or info["raw_path"] != str(Path(spec["path"]).resolve())
            or any(info[key] != spec[key] for key in ("audio_dim", "vision_dim", "scale"))):
        raise ValueError("Probe prepare cache differs from the locked corpus")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Probe task requires an empty staging directory")
    device = torch.device("cuda")
    train = Prepared(directory, "train", "probe")
    n = len(train.ids)
    assignment = grouped_folds(train.ids, seed=2026, folds=5)
    rows, role_log = {}, []
    for k in range(5):
        fit, held = np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)
        fit_ids, held_ids = [train.ids[i] for i in fit], [train.ids[i] for i in held]
        model, stats, hours = _fit(train, fit, spec, device, seed=2026 + k)
        predictions = _predict(model, _stream(train, stats, held), device, held_ids)
        for key, col in predictions.items():
            if key not in rows:
                rows[key] = np.empty((n, *col.shape[1:]), dtype=col.dtype)
            rows[key][held] = col
        torch.save(_checkpoint(model, stats, spec, 2026 + k), out / f"fold_{k}.pt")
        role_log.append({"fold": k, "seed": 2026 + k, "fit_ids": fit_ids, "held_ids": held_ids,
                         "training_gpu_hours": hours})
        del model
    rows["fold"] = assignment
    feature_stats = fit_feature_stats(rows)
    _save_rows(out, "train", train.ids, rows, feature_stats)
    deploy_seed = 2026
    model, stats, deploy_hours = _fit(train, range(n), spec, device, seed=deploy_seed)
    torch.save(_checkpoint(model, stats, spec, deploy_seed, feature_stats=feature_stats), out / "deploy.pt")
    for name in ("valid", "test"):
        prepared = Prepared(directory, name, "probe")
        predictions = _predict(model, _stream(prepared, stats, None), device, prepared.ids)
        _save_rows(out, name, prepared.ids, predictions, feature_stats)
    report = {"dataset": ds, "raw_sha256": spec["sha256"], "folds": role_log, "feature_stats": feature_stats,
              "deploy_seed": deploy_seed, "deploy_fit_ids": train.ids, "fold_seed": 2026, "epochs": EPOCHS,
              "batch": BATCH, "learning_rate": LR, "clip_norm": 1., "supervision": "official_train_M",
              "device": torch.cuda.get_device_name(device), "deploy_training_gpu_hours": deploy_hours,
              "training_gpu_hours": sum(fold["training_gpu_hours"] for fold in role_log) + deploy_hours,
              "training_time_scope": "Synchronized wall time for training loops, including batch loading",
              "process_peak_rss_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / "manifest.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return report
