"""Grouped cross-fitting of the seven-bin probe used by the pure readout."""

from __future__ import annotations

import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from ..oof_probe import MaskedAttnPool, ordinal_target
from ..stage2.data import PreparedDataset, collate_batch
from ..stage3.data import save_npz, save_torch
from ..stage3.protocol import DATASETS, atomic_json, file_hash, fingerprint, read_json
from ..stage3.readout import align
from . import ROOT, fit_role_statistics, grouped_plan, pooled_epoch, prepared, probe_v1


PILOT_EPOCHS = 25
BATCH_SIZE = 64
LR = 1e-3
FINAL_LR = 5e-5
WEIGHT_DECAY = .01
MODALITIES = ("T", "A", "V")


class TemporalEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Dropout(.2))
        self.rnn = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.LayerNorm(128), nn.Dropout(.2))
        self.pool = MaskedAttnPool()

    def forward(self, features, lengths):
        mask = torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None]
        packed = pack_padded_sequence(self.project(features), lengths.clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed, _ = self.rnn(packed)
        encoded, _ = pad_packed_sequence(packed, batch_first=True, total_length=features.shape[1])
        return self.pool(self.output(encoded), mask)


class CoalitionProbeV2(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.text_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(),
                                             nn.Dropout(.2))
        self.text_pool = MaskedAttnPool()
        self.audio = TemporalEncoder(spec["audio_dim"])
        self.vision = TemporalEncoder(spec["vision_dim"])
        self.heads = nn.ModuleList(nn.Linear(128, 7) for _ in MODALITIES)
        self.fusion = nn.Sequential(nn.Linear(386, 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Dropout(.2), nn.Linear(128, 1))

    def encode(self, batch):
        states = (self.text_pool(self.text_projection(batch["text"]), batch["text_mask"]),
                  self.audio(batch["audio"], batch["audio_lengths"]),
                  self.vision(batch["vision"], batch["vision_lengths"]))
        logits = torch.stack([head(h) for head, h in zip(self.heads, states)], dim=1)
        return states, logits

    def forward(self, batch, fusion_mask=None):
        states, logits = self.encode(batch)
        present = batch["presence"]
        mask = present if fusion_mask is None else present & fusion_mask
        mask = mask.to(states[0].dtype)
        features = torch.cat((states[0], states[1] * mask[:, :1], states[2] * mask[:, 1:], mask), dim=1)
        return self.fusion(features).squeeze(-1), logits


def _sample_mask(presence):
    # 0..5 natural, 6 force 11, 7 force 10, 8 force 01, 9 force 00.
    choice = torch.randint(10, (len(presence),), device=presence.device)
    audio = choice <= 7
    vision = (choice <= 6) | (choice == 8)
    return presence & torch.stack((audio, vision), dim=1)


def _label_mask(presence):
    return torch.cat((torch.ones_like(presence[:, :1]), presence), dim=1)


def _unimodal_terms(logits, z):
    probabilities = logits.softmax(-1)
    anchors = torch.linspace(-1., 1., 7, device=logits.device, dtype=logits.dtype)
    mu = probabilities @ anchors
    ce = -(ordinal_target(z)[:, None] * logits.log_softmax(-1)).sum(-1)
    return mu, ce


def probe_loss(fused, logits, batch, scale):
    z = batch["labels"] / scale
    mu, ce = _unimodal_terms(logits, z)
    mask = _label_mask(batch["presence"])
    error = F.huber_loss(mu, z[:, None].expand_as(mu), delta=.1, reduction="none")
    return (F.huber_loss(fused, z, delta=.1) +
            (.3 * (mask * ce).sum() + .25 * (mask * error).sum()) / mask.sum())


def _stream(part, stats, indices=None, *, shuffle=False, labels=False, seed=2026):
    data = PreparedDataset(part, stats, indices, labels=labels)
    rows = [data[i] for i in range(len(data))]
    return DataLoader(rows, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate_batch,
                      generator=torch.Generator().manual_seed(seed))


def _on_device(batch, device):
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


@torch.inference_mode()
def infer_batch(model, batch, device):
    """Run the three unimodal heads on a collated fit-normalized probe view."""
    _, logits = model.encode(_on_device(batch, device))
    return {"probabilities": logits.softmax(-1).float().cpu().numpy(),
            "presence": batch["presence"].detach().cpu().numpy(),
            "quality": batch["quality"].detach().cpu().numpy()}


@torch.inference_mode()
def _pilot_metrics(model, loader, device, scale):
    model.eval()
    totals = torch.zeros(3, 4, device=device, dtype=torch.float64)
    for raw in loader:
        batch = _on_device(raw, device)
        z = batch["labels"] / scale
        fused, logits = model(batch)
        mu, ce = _unimodal_terms(logits, z)
        mask = _label_mask(batch["presence"])
        totals[0, :3] += mask.sum(0)
        totals[0, 3] += len(z)
        totals[1, :3] += ((mu - z[:, None]).abs() * mask).sum(0, dtype=torch.float64)
        totals[1, 3] += (fused - z).abs().sum(dtype=torch.float64)
        totals[2, :3] += (ce * mask).sum(0, dtype=torch.float64)
    counts, errors, entropy = totals.cpu().numpy()
    names = (*MODALITIES, "fusion_natural")
    maes = {name: float(err/n) if n else None for name, err, n in zip(names, errors, counts)}
    ces = {name: float(e/n) if n else None for name, e, n in zip(MODALITIES, entropy, counts)}
    return {"mae": maes, "ordinal_ce": ces,
            "selection_mae": float(np.mean([v for v in maes.values() if v is not None]))}


def _fit(source, indices, spec, device, seed, epochs, stop=None):
    start = perf_counter()
    torch.manual_seed(seed)
    stats = fit_role_statistics(source, indices)
    model = CoalitionProbeV2(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train = _stream(source, stats, indices, labels=True, shuffle=True, seed=seed)
    validation = None if stop is None else _stream(source, stats, stop, labels=True)
    steps = epochs * len(train)
    if steps == 1:
        optimizer.param_groups[0]["lr"] = FINAL_LR
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps - 1, eta_min=FINAL_LR)
    curve = []
    for _ in range(epochs):
        model.train()
        for raw in train:
            batch = _on_device(raw, device)
            fused, logits = model(batch, _sample_mask(batch["presence"]))
            loss = probe_loss(fused, logits, batch, spec["scale"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite V2 probe objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None and scheduler.last_epoch < scheduler.T_max:
                scheduler.step()
        if validation is not None:
            curve.append(_pilot_metrics(model, validation, device, spec["scale"]))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return model.eval(), stats, curve, (perf_counter() - start) / 3600


def _predict(model, part, indices, stats, device):
    ids, columns = [], {}
    for batch in _stream(part, stats, indices):
        ids.extend(batch["id"])
        for key, value in infer_batch(model, batch, device).items():
            columns.setdefault(key, []).append(value)
    if ids != [part.ids[i] for i in indices]:
        raise ValueError("V2 probe prediction IDs differ from requested order")
    result = {key: np.concatenate(values) for key, values in columns.items()}
    n = len(ids)
    if (result["probabilities"].shape != (n, 3, 7) or result["quality"].shape != (n, 2)
            or result["presence"].shape != (n, 2) or result["presence"].dtype != np.bool_
            or not all(np.isfinite(v).all() for v in result.values())
            or not np.allclose(result["probabilities"].sum(-1), 1., atol=1e-6)):
        raise ValueError("Invalid V2 probe outputs")
    return result


def _diagnose(rows, z, scale):
    target = ordinal_target(torch.from_numpy(z)).numpy()
    scores = {}
    for j, name in enumerate(MODALITIES):
        available = np.ones(len(z), dtype=bool) if j == 0 else np.asarray(rows["presence"][:, j-1], bool)
        n = int(available.sum())
        entry = dict(rows=n, mae=None, mae_native=None, corr=None, ordinal_ce=None)
        if n:
            p = np.asarray(rows["probabilities"][available, j], dtype=np.float64)
            if (p.shape != (n, 7) or not np.isfinite(p).all() or (p < 0.).any()
                    or not np.allclose(p.sum(-1), 1., atol=1e-5)):
                raise ValueError("Invalid observed unimodal distribution in probe comparison")
            mu = p @ np.linspace(-1., 1., 7)
            labels = z[available]
            mae = float(np.mean(np.abs(mu - labels)))
            entry.update(mae=mae, mae_native=scale*mae,
                         ordinal_ce=float(-(target[available] * np.log(p.clip(1e-300))).sum(1).mean()))
            if n > 1 and np.ptp(labels) > 0 and np.ptp(mu) > 0:
                entry["corr"] = float(np.corrcoef(labels, mu)[0, 1])
        scores[name] = entry
    return scores


def _diagnostics(ds, part, v2, scale):
    v1 = align(probe_v1(ds, part.split), np.asarray(part.ids, dtype=str))
    if not np.array_equal(v1["presence"], v2["presence"]):
        raise ValueError("V1 and V2 probe availability differs on common IDs")
    if part.split == "train" and not np.array_equal(v1["fold"], v2["fold"]):
        raise ValueError("V1 and V2 OOF fold assignments differ")
    z = np.asarray(part.labels, np.float64) / scale
    if z.shape != (len(part.ids),) or not np.isfinite(z).all():
        raise ValueError("Invalid labels for probe comparison")
    return {"v1": _diagnose(v1, z, scale), "v2": _diagnose(v2, z, scale)}


def _directory(ds):
    if ds not in DATASETS:
        raise ValueError(f"Unregistered probe dataset {ds!r}")
    return ROOT / "probes_v2" / ds


def _model_from_state(ds, state, device):
    model = CoalitionProbeV2(DATASETS[ds])
    model.load_state_dict(state["weights"])
    return model.to(device).eval(), state["statistics"]


def _refit(directory, name, source, indices, ds, device, seed, epochs, run_id):
    path = directory / (name + ".pt")
    identity = {"dataset": ds, "raw_sha256": DATASETS[ds]["sha256"], "run_id": run_id,
                "name": name, "epochs": epochs, "seed": seed,
                "fit_ids_sha256": fingerprint([source.ids[i] for i in indices])}
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["identity"] != identity:
            raise ValueError(f"Incompatible cached {name} checkpoint")
        model, stats = _model_from_state(ds, state, device)
        return model, stats, state["hours"]
    model, stats, _, hours = _fit(source, indices, DATASETS[ds], device, seed, epochs)
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_torch(path, {"identity": identity, "weights": weights, "statistics": stats, "hours": hours})
    return model, stats, hours


def load_probe_v2(ds, device):
    directory = _directory(ds)
    manifest = read_json(directory / "manifest.json")
    path = directory / "deploy.pt"
    if file_hash(path) != manifest["files"][path.name]:
        raise ValueError("V2 deployment checkpoint hash mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    identity = state["identity"]
    if (identity["run_id"] != manifest["run_id"] or identity["name"] != "deploy"
            or identity["raw_sha256"] != DATASETS[ds]["sha256"] or identity["dataset"] != ds
            or identity["seed"] != 2026 or identity["epochs"] != manifest["K_deploy"]):
        raise ValueError("Unexpected V2 deployment identity")
    return _model_from_state(ds, state, device)


def train_probe(ds, device):
    """Publish OOF predictions, full-train validation predictions and diagnostics."""
    directory = _directory(ds)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _train_locked(ds, device, directory)


def _train_locked(ds, device, directory):
    source = prepared(ds, "train", "probe")
    valid = prepared(ds, "valid", "probe")
    plan = grouped_plan(source.ids)
    spec = DATASETS[ds]
    id_roles = [{role: [source.ids[i] for i in indices] for role, indices in fold.items()}
                for fold in plan]
    run_id = fingerprint({"implementation": file_hash(Path(__file__)), "raw_sha256": spec["sha256"],
                          "ids": source.ids, "valid_ids": valid.ids, "folds": id_roles})
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (manifest["run_id"] != run_id or
                any(file_hash(directory / f) != digest for f, digest in manifest["files"].items())):
            raise ValueError("V2 probe cache identity or contents changed")
        return manifest

    n = len(source.ids)
    oof = {"fold": np.full(n, -1, dtype=np.int64)}
    folds, curves, sizes, files = [], [], [], []
    for k, (roles, ids) in enumerate(zip(plan, id_roles)):
        pilot_path = directory / f"pilot_{k}.json"
        if pilot_path.exists():
            pilot = read_json(pilot_path)
            if pilot["run_id"] != run_id:
                raise ValueError(f"Incompatible V2 pilot fold {k}")
        else:
            model, _, curve, hours = _fit(source, roles["fit"], spec, device, 2026 + k,
                                          PILOT_EPOCHS, roles["early_stop"])
            del model
            pilot = {"run_id": run_id, "curve": curve, "hours": hours}
            atomic_json(pilot_path, pilot)
        curve = [epoch["selection_mae"] for epoch in pilot["curve"]]
        if len(curve) != PILOT_EPOCHS or not np.isfinite(curve).all():
            raise ValueError("Invalid cached V2 pilot curve")
        selected = int(np.argmin(curve)) + 1
        curves.append(curve)
        sizes.append(len(roles["early_stop"]))
        name = f"fold_{k}"
        model, stats, hours = _refit(directory, name, source, roles["refit"], ds, device,
                                     12026 + k, selected, run_id)
        held = roles["outer_held"]
        if (oof["fold"][held] != -1).any():
            raise ValueError("Repeated OOF probe recipient")
        for key, col in _predict(model, source, held, stats, device).items():
            if key not in oof:
                oof[key] = np.empty((n, *col.shape[1:]), dtype=col.dtype)
            oof[key][held] = col
        oof["fold"][held] = k
        del model
        fold_info = {"fold": k, "roles": ids, "pilot_seed": 2026+k, "stop_seed": 3026+k,
                     "refit_seed": 12026+k, "K_fold": selected, "pilot_hours": pilot["hours"],
                     "refit_hours": hours, "pilot_metrics": pilot_path.name}
        fold_manifest = name + ".json"
        atomic_json(directory / fold_manifest, fold_info)
        files.extend([pilot_path.name, name + ".pt", fold_manifest])
        folds.append(fold_info)
    if len(folds) != 5 or np.any(oof["fold"] < 0):
        raise ValueError("Incomplete V2 grouped OOF coverage")
    deploy_epochs = int(pooled_epoch(curves, sizes))
    train_indices = range(n)
    model, stats, deploy_hours = _refit(directory, "deploy", source, train_indices, ds, device,
                                        2026, deploy_epochs, run_id)
    predictions = _predict(model, valid, range(len(valid.ids)), stats, device)
    diagnostics = {"oof": _diagnostics(ds, source, oof, spec["scale"]),
                   "valid": _diagnostics(ds, valid, predictions, spec["scale"])}
    atomic_json(directory / "diagnostics.json", diagnostics)
    save_npz(directory / "train.npz", ids=np.asarray(source.ids, dtype=str), **oof)
    save_npz(directory / "valid.npz", ids=np.asarray(valid.ids, dtype=str), **predictions)
    files.extend(("diagnostics.json", "deploy.pt", "train.npz", "valid.npz"))
    manifest = {"dataset": ds, "raw_sha256": spec["sha256"], "run_id": run_id, "folds": folds,
                "K_deploy": deploy_epochs, "deploy_seed": 2026, "deploy_fit_ids": source.ids,
                "pilot_epochs": PILOT_EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "final_lr": FINAL_LR,
                "weight_decay": WEIGHT_DECAY, "schedule": "cosine over each run's own optimizer steps",
                "selection": "earliest minimum mean of natural fusion MAE and available T/A/V MAEs in z units",
                "pooling": "inner-stop clip-count weighted mean of the five pilot selection curves",
                "deploy_hours": deploy_hours, "training_device": str(device),
                "training_hours": deploy_hours + sum(f["refit_hours"] + f["pilot_hours"] for f in folds),
                "diagnostics": diagnostics, "files": {name: file_hash(directory / name) for name in files}}
    atomic_json(manifest_path, manifest)
    return manifest
