"""Train the lightweight grouped OOF reference and create a verified Stage 1 cache."""
from __future__ import annotations
import onepass_paths as paths

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from .data import (FeatureDataset, MODALITIES, PROJECT, SPECS, collate_batch,
                   fit_statistics, load_splits, read_total_labels, sha256_file)

CACHE_VERSION = 1
DEFAULT_CACHE = paths.OUTPUT / "outputs/cache"
SUBSETS = ("T", "TA", "TV", "TAV")


@dataclass(frozen=True)
class ProbeConfig:
    seed: int = 2026
    epochs: int = 15
    batch_size: int = 128
    lr: float = 0.001

    def __post_init__(self):
        if self.epochs < 1 or self.batch_size < 1 or not 0 < self.lr < 1:
            raise ValueError("Probe epochs, batch size and learning rate must be positive")


def grouped_folds(ids, seed=2026, folds=5):
    """Greedily balance fold sizes with seeded tie order at the source-video level."""
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in the official training split")
    groups = {}
    for i, sid in enumerate(ids):
        source, marker, clip = str(sid).partition("$_$")
        if not marker or not source or not clip:
            raise ValueError(f"Invalid video/clip sample ID: {sid!r}")
        groups.setdefault(source, []).append(i)
    if not 2 <= folds <= len(groups):
        raise ValueError("Insufficient distinct videos for grouped folds")
    order = np.random.default_rng(seed).permutation(sorted(groups)).tolist()
    order.sort(key=lambda g: -len(groups[g]))
    sizes = np.zeros(folds, dtype=int)
    assignment = np.empty(len(ids), dtype=int)
    for group in order:
        fold = int(np.argmin(sizes))
        assignment[groups[group]] = fold
        sizes[fold] += len(groups[group])
    return assignment


def _inner_holdout(ids, seed):
    groups = [sid.split("$_$")[0] for sid in ids]
    order = np.random.default_rng(seed).permutation(sorted(set(groups)))
    holdout = set(order[:max(1, int(round(0.15 * len(order))))])
    mask = np.array([group in holdout for group in groups])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


class MaskedAttnPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(128, 1)

    def forward(self, x, mask):
        scores = self.score(x).squeeze(-1).float().masked_fill(~mask, -1e30)
        weights = torch.softmax(scores, dim=1) * mask
        return (weights.unsqueeze(-1) * x).sum(dim=1)


class TemporalProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.down = nn.Linear(dim, 64)
        self.rnn = nn.GRU(64, 64, bidirectional=True, batch_first=True)
        self.pool = MaskedAttnPool()

    def forward(self, x, lengths):
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        packed = pack_padded_sequence(F.gelu(self.down(x)), lengths.clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        outputs, _ = self.rnn(packed)
        values, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.shape[1])
        return self.pool(values, mask)


class CoalitionProbe(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.text_projection = nn.Linear(768, 128)
        self.text_pool = MaskedAttnPool()
        self.audio = TemporalProbe(spec.audio_dim)
        self.vision = TemporalProbe(spec.vision_dim)
        self.heads = nn.ModuleList(nn.Linear(128, 7) for _ in range(3))
        self.fusion = nn.Sequential(nn.Linear(386, 128), nn.GELU(), nn.Linear(128, 1))
        self.register_buffer("conditions", torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]))

    def forward(self, batch):
        t = self.text_pool(self.text_projection(batch["text"]), batch["text_mask"])
        a = self.audio(batch["audio"], batch["audio_lengths"])
        v = self.vision(batch["vision"], batch["vision_lengths"])
        logits = torch.stack([layer(x) for layer, x in zip(self.heads, (t, a, v))], dim=1)
        masks = (self.conditions[None] * batch["presence"][:, None]).to(t.dtype)
        combined = torch.cat([t[:, None].expand(-1, 4, -1), a[:, None]*masks[:, :, :1],
                              v[:, None]*masks[:, :, 1:], masks], dim=-1)
        return self.fusion(combined).squeeze(-1), logits


def ordinal_target(z):
    position = ((z.clamp(-1., 1.) + 1) * 3).unsqueeze(-1)
    bins = torch.arange(7, device=z.device)
    return (1 - (position - bins).abs()).clamp_min(0.)


def probe_loss(f, logits, batch, scale):
    z = batch["labels"] / scale
    reference = F.huber_loss(f, z[:, None].expand_as(f), delta=0.1)
    soft_ce = -(ordinal_target(z)[:, None] * logits.log_softmax(-1)).sum(-1)
    mask = torch.cat([torch.ones_like(batch["presence"][:, :1]), batch["presence"]], dim=1)
    return reference + 0.3 * (soft_ce * mask).sum() / mask.sum()


def shapley_utilities(losses):
    t, ta, tv, tav = losses.unbind(dim=-1)
    return torch.stack([(t-ta+tv-tav)/2, (t-tv+ta-tav)/2], dim=-1)


def utility_targets(utilities, presence):
    values = utilities[presence.bool()].detach().double().cpu().numpy()
    mad = np.median(np.abs(values-np.median(values))) if len(values) else 0.
    tau = max(0.02, 1.4826 * float(mad))
    return tau, (utilities/tau).sigmoid(), (utilities.abs()/tau).clamp(max=1) * presence


def _loader(split, stats, ids, config, *, labels, shuffle=False, seed=0):
    dataset = FeatureDataset(split, stats, ids, probe=True, labels=labels)
    return DataLoader(dataset, config.batch_size, shuffle=shuffle, collate_fn=collate_batch,
                      generator=torch.Generator().manual_seed(seed))


def _on_device(batch, device):
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    fs, ps = [], []
    for batch in loader:
        f, logits = model(_on_device(batch, device))
        fs.append(f.cpu())
        ps.append(logits.softmax(dim=-1).cpu())
    return torch.cat(fs), torch.cat(ps)


def _fit(split, indices, config, spec, device, seed, *, holdout=None):
    torch.manual_seed(seed)
    stats = fit_statistics(split, indices)
    loader = _loader(split, stats, indices, config, labels=True, shuffle=True, seed=seed)
    model = CoalitionProbe(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    best_mae, best_epoch = float("inf"), config.epochs
    if holdout is not None:
        validation = _loader(split, stats, holdout, config, labels=False)
    for epoch in range(1, config.epochs+1):
        model.train()
        for raw in loader:
            batch = _on_device(raw, device)
            f, logits = model(batch)
            loss = probe_loss(f, logits, batch, spec.scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reference loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if holdout is not None:
            f, _ = _predict(model, validation, device)
            labels = torch.from_numpy(split.labels[holdout]) / spec.scale
            mae = (f - labels[:, None]).abs().mean().item()
            if mae < best_mae:
                best_mae, best_epoch = mae, epoch
    return model, stats, best_epoch


def _code_identity():
    return {p.name: sha256_file(p) for p in (Path(__file__), Path(__file__).with_name("data.py"))}


def _digest(value):
    digest = hashlib.sha256()

    def update(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().cpu().contiguous().numpy()
            update(("tensor", str(a.dtype), list(a.shape)))
            digest.update(a.tobytes())
        elif isinstance(x, dict):
            digest.update(b"{")
            for k in sorted(x):
                update(k)
                update(x[k])
            digest.update(b"}")
        elif isinstance(x, (tuple, list)):
            digest.update(b"[")
            for item in x:
                update(item)
            digest.update(b"]")
        else:
            digest.update(json.dumps(x, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\0")
    update(value)
    return digest.hexdigest()


def _atomic_write(path, writer):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as handle:
            tmp = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _corr(targets, probabilities, present=None):
    scores = (probabilities @ torch.linspace(-1., 1., 7)).numpy()
    result = {}
    for i, m in enumerate(("text", "audio", "vision")):
        keep = np.ones(len(scores), dtype=bool) if i == 0 or present is None else present[:, i-1]
        a, b = scores[keep, i].astype(np.float64), np.asarray(targets, dtype=np.float64)[keep]
        result[m] = (float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.ptp(a) and np.ptp(b) else None)
    return result


def build_cache(dataset, data_path, config, device):
    """All fitted quantities and targets use official training M alone."""
    spec = SPECS[dataset]
    data_hash = sha256_file(data_path)
    splits = load_splits(dataset, data_path, label_splits=("train",))
    train = splits["train"]
    n = len(train.ids)
    folds = grouped_folds(train.ids, config.seed)
    oof_scores = torch.empty(n, 4)
    oof_prob = torch.empty(n, 3, 7)
    for fold in range(5):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        model, stats, _ = _fit(train, fit, config, spec, device, config.seed+fold)
        loader = _loader(train, stats, held, config, labels=False)
        oof_scores[held], oof_prob[held] = _predict(model, loader, device)
    z = torch.from_numpy(train.labels) / spec.scale
    losses = (z[:, None] - oof_scores).abs()
    u = shapley_utilities(losses)
    present = torch.tensor([[len(train.sequences[m][i]) > 0 for m in MODALITIES] for i in range(n)])
    tau, target, weight = utility_targets(u, present)
    rows = {"train": {"ids": train.ids, "probabilities": oof_prob, "reference": oof_scores, "presence": present,
                      "losses": losses, "utilities": u, "utility_target": target,
                      "utility_weight": weight, "fold": torch.from_numpy(folds)}}
    fit, held = _inner_holdout(train.ids, config.seed)
    _, _, epochs = _fit(train, fit, config, spec, device, config.seed+5, holdout=held)
    deploy_config = ProbeConfig(**{**asdict(config), "epochs": epochs})
    deploy, stats, _ = _fit(train, range(n), deploy_config, spec, device, config.seed+6)
    for split in ("valid", "test"):
        loader = _loader(splits[split], stats, None, config, labels=False)
        f, p = _predict(deploy, loader, device)
        part = splits[split]
        available = torch.tensor([[len(part.sequences[m][i]) > 0 for m in MODALITIES]
                                  for i in range(len(part.ids))])
        rows[split] = {"ids": part.ids, "reference": f, "probabilities": p, "presence": available}
    if not all(torch.isfinite(row[key]).all() for row in rows.values()
               for key in ("reference", "probabilities")):
        raise FloatingPointError("Non-finite probe predictions")
    metadata = {"dataset": dataset, "version": CACHE_VERSION, "probe": asdict(config),
                "source_sha256": _code_identity(), "subsets": list(SUBSETS)}
    result = {"config": metadata, "config_sha256": _digest(metadata), "data_sha256": data_hash,
              "splits": rows, "statistics": stats, "tau_u": tau, "deploy_epochs": epochs,
              "deploy_state": {k: v.cpu() for k, v in deploy.state_dict().items()},
              "mask_audit": {s: part.audit for s, part in splits.items()}}
    result["payload_sha256"] = _digest(result)
    return result, _oof_report(result, train.labels)


def _oof_report(cache, train_labels):
    rows = cache["splits"]["train"]
    present = rows["presence"]
    report = {"oof_corr": _corr(train_labels, rows["probabilities"], present.numpy()),
              "tau_u": cache["tau_u"], "deploy_epochs": cache["deploy_epochs"],
              "utility_distribution": {}}
    for i, m in enumerate(MODALITIES):
        values = rows["utilities"][present[:, i], i].numpy()
        report["utility_distribution"][m] = {
            "n": len(values), "quantile_0_25_50_75_100": np.quantile(values, [0,.25,.5,.75,1]).tolist() if len(values) else [],
            "mean": float(values.mean()) if len(values) else None}
    return report


def load_cache(dataset, path_to_pkl, cache_path, expected_config=None):
    """Validate the model/data contract and tensor contents before student training."""
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    metadata = cache["config"]
    if (metadata["dataset"] != dataset or metadata["version"] != CACHE_VERSION
            or metadata["source_sha256"] != _code_identity()
            or cache["config_sha256"] != _digest(metadata)):
        raise ValueError("Cache dataset, code or configuration hash mismatch")
    if expected_config is not None:
        requested = asdict(expected_config) if isinstance(expected_config, ProbeConfig) else expected_config
        if any(metadata["probe"].get(k) != v for k, v in requested.items()):
            raise ValueError("Cache probe hyperparameters differ from the requested configuration")
    if cache["data_sha256"] != sha256_file(path_to_pkl):
        raise ValueError("Data file hash mismatch")
    if _digest({k: v for k, v in cache.items() if k != "payload_sha256"}) != cache["payload_sha256"]:
        raise ValueError("Cache payload hash mismatch")
    return cache


def report_valid_corr(data_path, cache):
    """Read only valid M after deployment inference and cache serialization."""
    rows = cache["splits"]["valid"]
    scale = SPECS[cache["config"]["dataset"]].scale
    labels = read_total_labels(data_path, "valid", rows["ids"], scale)
    return _corr(labels, rows["probabilities"], rows["presence"].numpy())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPECS, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args(argv)
    out = args.output_dir.resolve()
    if not out.is_relative_to(PROJECT):
        parser.error("OOF outputs must be under CoMoR_v2")
    out.mkdir(parents=True, exist_ok=True)
    data_path = args.data or SPECS[args.dataset].path
    config = ProbeConfig(args.seed, args.epochs, args.batch_size, args.lr)
    cache_path = out / f"oof_cache_{args.dataset}.pt"
    report_path = out / f"probe_report_{args.dataset}.json"
    with (out / (cache_path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_path.exists():
            cache = load_cache(args.dataset, data_path, cache_path, config)
            if report_path.exists():
                try:
                    current = json.loads(report_path.read_text())
                except json.JSONDecodeError:
                    current = {}
                if current.get("payload_sha256") == cache["payload_sha256"]:
                    print(cache_path)
                    return
            train_y = read_total_labels(data_path, "train", cache["splits"]["train"]["ids"], SPECS[args.dataset].scale)
            report = _oof_report(cache, train_y)
        else:
            cache, report = build_cache(args.dataset, data_path, config, torch.device(args.device))
            _atomic_write(cache_path, lambda file: torch.save(cache, file))
        report["valid_corr"] = report_valid_corr(data_path, cache)
        for key in ("data_sha256", "config_sha256", "payload_sha256"):
            report[key] = cache[key]
        _atomic_write(report_path, lambda file: file.write(
            json.dumps(report, indent=2, allow_nan=False).encode("utf-8")))
    print(cache_path)


if __name__ == "__main__":
    main()
