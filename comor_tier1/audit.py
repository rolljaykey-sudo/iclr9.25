"""Evaluation of a fixed checkpoint. Intervention predictions never select epochs."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import collate, move, SENSORS
from .math_utils import PREFIX_ARCHES, hl_gauss
from .metrics import correlation, metrics
from .model import saved_control

MODES = ("T", "A", "V")
SEED = 20261213


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def moments(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), std=float(x.std()), min=float(x.min()),
                max=float(x.max()), range=float(np.ptp(x)))


def alignment_ratio(log_odds, presence):
    """Fraction of centered variation parallel to the mean log-odds vector."""
    r = np.asarray(log_odds, dtype=np.float64)[np.asarray(presence, dtype=bool).all(1)]
    if len(r) < 2 or not np.ptp(r, axis=0).any():
        return None
    mean = r.mean(0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return None
    centered = r - mean
    parallel = centered @ (mean / norm)
    return float(np.clip(parallel.dot(parallel) / np.square(centered).sum(), 0., 1.))


def token_summary(n, total, squares, units):
    # Sum of pairwise inner products follows from ||sum(unit vectors)||^2.
    return dict(relative_variation=float(np.sqrt(max(0., 1 - total.dot(total) / max(n * squares, 1e-30)))),
                pairwise_cosine=float((units.dot(units) - n) / (n * (n - 1))) if n > 1 else None)


def cross_source(ids, seed=SEED):
    videos = np.asarray([s.partition("$_$")[0] for s in ids])
    rng = np.random.default_rng(seed)
    donor = rng.permutation(len(ids))
    for i in np.flatnonzero(videos[donor] == videos):
        if videos[i] == videos[donor[i]]:
            other = np.flatnonzero((videos[donor] != videos[i]) & (videos != videos[donor[i]]))
            if not len(other):
                raise ValueError("No cross-source permutation exists. Check video IDs and source counts.")
            j = rng.choice(other)
            donor[i], donor[j] = donor[j], donor[i]
    return donor


def shuffle_indices(presence, seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(presence))
    for group in np.unique(presence, axis=0):
        indices = np.flatnonzero((presence == group).all(1))
        order[indices] = rng.permutation(indices)
    return order


def batches(data, size, donor=None, sensors=()):
    for start in range(0, len(data), size):
        rows = []
        for i in range(start, min(start + size, len(data))):
            row = data[i]
            if donor is not None:
                source = data[int(donor[i])]
                for key in sensors:
                    row[key] = source[key]
                    row[key + "_mask"] = source[key + "_mask"]
            rows.append(row)
        yield start, collate(rows)


@torch.no_grad()
def train_prior(model, labels):
    return hl_gauss(labels.cpu() / model.scale, model.anchors.cpu()).mean(0)


@torch.no_grad()
def evaluate(model, dataset, data, size, prior, include_tokens=False):
    model.eval()
    keys = ("y_hat", "weights", "gates", "log_odds", "conflicts", "entropy", "p", "logits_diag", "presence")
    parts = {key: [] for key in keys}
    totals = {}
    for _, batch in batches(data, size):
        out = model(move(batch, model.rho.device))
        for key in parts:
            parts[key].append(out[key].cpu())
        if include_tokens:
            for i, name in enumerate(("A", "V")):
                x = out["tokens"][:, i].flatten(1).cpu().numpy().astype(np.float64)
                unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)
                if name not in totals:
                    totals[name] = [np.zeros(x.shape[1]), 0., np.zeros(x.shape[1])]
                totals[name][0] += x.sum(0)
                totals[name][1] += np.square(x).sum()
                totals[name][2] += unit.sum(0)
    values = {k: torch.cat(v) for k, v in parts.items()}
    p = values["p"]
    pred = values["y_hat"].numpy()
    y = data.labels.numpy()
    anchors = model.anchors.cpu()
    q = hl_gauss(data.labels / model.scale, anchors).double()
    prior_ce = -(q * prior.double().clamp_min(1e-38).log()).sum(1)
    diag_ce = -(q[:, None] * values["logits_diag"].double().log_softmax(-1)).sum(-1)
    scores = (p @ anchors * model.scale).numpy()
    diagnostics = {}
    for i, name in enumerate(MODES):
        x = p[:, i].double()
        score = scores[:, i].astype(np.float64)
        rel = x.var(0, unbiased=False).mean().sqrt() / x.square().mean().sqrt()
        u = values["entropy"][:, i].numpy()
        diagnostics[name] = dict(entropy_error_corr=correlation(u, np.abs(score - y)),
                                 MAE=float(np.abs(score - y).mean()), Corr=correlation(score, y),
                                 CE=diag_ce[:, i].mean().item(), prior_CE=prior_ce.mean().item(),
                                 probability_relative_variation=rel.item(), score=moments(score))
    normal = metrics(dataset, pred, y)
    extreme = np.abs(y / model.scale) >= .9
    normal["extreme_count"] = int(extreme.sum())
    normal["extreme_MAE"] = (float(np.abs(pred[extreme].astype(float) - y[extreme]).mean())
                             if extreme.any() else None)
    report = dict(n=len(y), metrics=normal, diagnostic=diagnostics,
                  alpha=model.readout.beta.softmax(0).tolist(),
                  tokens={k: token_summary(len(y), *v) for k, v in totals.items()})
    samples = dict(id=data.ids, label=y, prediction=pred)
    for key, prefix, names in (("weights", "w", MODES), ("conflicts", "C", ("TA", "TV", "AV")),
                               ("entropy", "U", MODES)):
        report[key] = {}
        for i, name in enumerate(names):
            a = values[key][:, i].numpy()
            report[key][name] = moments(a)
            samples[prefix + "_" + name] = a
    for i, name in enumerate(MODES):
        samples["score_" + name] = scores[:, i]
    for key in ("gates", "log_odds"):
        report[key] = {name: moments(values[key][:, i]) for i, name in enumerate(("A", "V"))}
    report["log_odds"]["R"] = alignment_ratio(values["log_odds"], values["presence"])
    if model.arch != "tier1":
        router = model.router
        report["router"] = dict(b=router.b.tolist(), theta=router.theta.tolist(),
                                theta_norms=router.theta.norm(dim=1).tolist())
    if model.arch in PREFIX_ARCHES:
        report["training_sensor_dropout"] = model.sensor_dropout
    if model.arch == "v2_2":
        report["gate_mode"] = model.gate_mode
        report["control"] = model.control
        report["conflict_metric"] = {"cosine_conflict": "cosine", "js_conflict": "js"}.get(
            model.control, "w1")
    return report, samples, values


@torch.no_grad()
def intervene(model, data, size, weights=None, donor=None, sensors=(), gates=None):
    predictions = []
    for start, batch in batches(data, size, donor, sensors):
        sl = slice(start, start + len(batch["ids"]))
        w = None if weights is None else weights[sl]
        g = None if gates is None else gates[sl]
        out = model(move(batch, model.rho.device), weights_override=w, gates_override=g)
        predictions.append(out["y_hat"].cpu())
    return torch.cat(predictions).numpy()


def change(dataset, y, original, new):
    p, ref, truth = (np.asarray(a, dtype=np.float64) for a in (new, original, y))
    polarity = (lambda x: x >= 0) if dataset == "mosei" else (lambda x: x > 0)
    mae = float(np.abs(p - truth).mean())
    return dict(MAE=mae, delta_mae=mae - float(np.abs(ref - truth).mean()),
                prediction_change_rate=float(np.mean(p != ref)),
                mean_abs_shift=float(np.abs(p - ref).mean()),
                polarity_flip_rate=float(np.mean(polarity(p) != polarity(ref))))


def audit_split(model, dataset, data, size, prior):
    report, samples, values = evaluate(model, dataset, data, size, prior, include_tokens=True)
    original, y = samples["prediction"], samples["label"]
    key = "gates" if model.arch != "tier1" else "weights"
    w, presence = values[key], values["presence"].numpy()
    shuffled = []
    for seed in range(SEED, SEED + 10):
        order = shuffle_indices(presence, seed)
        pred = intervene(model, data, size, **{key: w[order]})
        samples[f"shuffle_{seed}"] = pred
        shuffled.append(change(dataset, y, original, pred)["MAE"])
    report["shuffled"] = dict(seeds=list(range(SEED, SEED + 10)), mae=shuffled,
                              mean=float(np.mean(shuffled)), std=float(np.std(shuffled, ddof=1)),
                              shuffle_delta_mae=float(np.mean(shuffled) - report["metrics"]["MAE_unrounded"]))
    mean = w.clone()
    for group in np.unique(presence, axis=0):
        idx = np.flatnonzero((presence == group).all(1))
        mean[idx] = w[idx].double().mean(dim=0).to(w) if key == "gates" else w[idx].mean(dim=0)
    fixed = intervene(model, data, size, **{key: mean})
    samples["mean_gate"] = fixed
    report["mean_gate"] = change(dataset, y, original, fixed)
    donor = cross_source(data.ids)
    samples["donor_id"] = np.asarray(data.ids)[donor]
    report["swap_seed"] = SEED
    report["swaps"] = {}
    for name, sensors in (("AV", SENSORS), ("A", ("audio",)), ("V", ("vision",))):
        new = intervene(model, data, size, donor=donor, sensors=sensors)
        report["swaps"][name] = change(dataset, y, original, new)
        samples["swap_" + name] = new
    for field, prefix in (("gates", "g"), ("log_odds", "r")):
        for i, sensor in enumerate(("A", "V")):
            samples[f"{prefix}_{sensor}"] = values[field][:, i].numpy()
    return report, samples


def audit(model, corpus, config, outdir, epoch, valid_mae):
    if saved_control(config) != model.control:
        raise ValueError("Audit control mismatch")
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    prior = train_prior(model, corpus.train.labels)
    reports = {}
    with (outdir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for split in ("valid", "test"):
            print(f"Auditing {split} at epoch {epoch}", flush=True)
            report, samples = audit_split(model, config["dataset"], corpus.split(split),
                                          config["microbatch"], prior)
            reports[split] = report
            if split == "valid":
                writer.writerow(["split", *samples])
            for row in zip(*samples.values()):
                writer.writerow([split, *row])
    write_json(outdir / "audit.json", reports)
    result = dict(status="complete", config=config, selection_split="valid",
                  best_epoch=epoch, best_valid_mae=valid_mae,
                  valid=reports["valid"]["metrics"], test=reports["test"]["metrics"])
    write_json(outdir / "result.json", result)
    return result
