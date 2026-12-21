"""Post-selection evaluation and ID-aligned, fixed-checkpoint routing interventions."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .runtime import atomic_target, file_hash, fingerprint, project_output, write_json


def _write_csv(path, rows):
    with atomic_target(path) as dest, dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def metrics(dataset, labels, predictions):
    from sklearn.metrics import f1_score, r2_score
    """Upstream score conventions; selection_mae retains precision for checkpoint ties."""
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    p = np.asarray(predictions, dtype=np.float32).reshape(-1)
    if not len(y) or len(y) != len(p) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected equal-length, nonempty, finite labels and predictions")
    if dataset not in {"mosi", "sims"}:
        raise ValueError(f"Unknown Stage 1 dataset {dataset!r}")
    if dataset == "sims":
        y, p = np.clip(y, -1., 1.), np.clip(p, -1., 1.)
    error = float(np.mean(np.abs(p - y)))
    result = {"MAE": error, "Corr": _corr(p, y)}
    if dataset == "mosi":
        nonzero = y != 0
        for tag, yp, pp in [("Has0", y >= 0, p >= 0), ("Non0", y[nonzero] > 0, p[nonzero] > 0)]:
            result[tag + "_acc_2"] = float(np.mean(yp == pp)) if len(yp) else None
            result[tag + "_F1_score"] = float(f1_score(yp, pp, average="weighted", zero_division=0)) if len(yp) else None
        for k in (5, 7):
            bound = k // 2
            result[f"Mult_acc_{k}"] = float(np.mean(np.round(np.clip(y, -bound, bound)) ==
                                                     np.round(np.clip(p, -bound, bound))))
        # The upstream MAE is rounded in numpy float32, other measures in float64.
        result = {key: None if value is None else float(np.round(
            np.float32(value) if key == "MAE" else value, 4)) for key, value in result.items()}
    else:
        result["Mult_acc_2"] = float(np.mean((y > 0) == (p > 0)))
        result["F1_score"] = float(f1_score(y > 0, p > 0, average="weighted", zero_division=0))
        weak = np.abs(y) <= np.float32(0.4)
        result["Mult_acc_2_weak"] = float(np.mean((p[weak] > 0) == (y[weak] > 0))) if weak.any() else None
        for k, bounds in [(3, [-0.1, 0.1]), (5, [-0.7, -0.1, 0.1, 0.7])]:
            # Upstream interval upper bounds are inclusive, compared in the input dtype.
            boundaries = np.asarray(bounds, dtype=np.float32)
            result[f"Mult_acc_{k}"] = float(np.mean(np.searchsorted(boundaries, y) == np.searchsorted(boundaries, p)))
        result["R_squre"] = float(r2_score(y, p)) if len(y) > 1 else None
    result["selection_mae"] = float(np.abs(p.astype(np.float64) - y.astype(np.float64)).mean())
    return result


def _index(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or not indexed:
        raise ValueError("Missing examples or duplicate sample ID")
    return indexed


@torch.inference_mode()
def predict(model, loader, scale, *, overrides=None, condition=None):
    """Interventions are keyed by recipient ID; loader batch order may vary."""
    rows = []
    model.eval()
    for batch in loader:
        ids = batch["id"]
        presence = batch["presence"].bool()
        if condition is not None:
            presence = presence & torch.tensor(condition, device=presence.device, dtype=torch.bool)
        forced = None
        if overrides is not None:
            forced = torch.as_tensor([overrides[i] for i in ids], dtype=torch.float32, device=presence.device)
        out = model(batch, presence=presence, gate_override=forced)
        predictions = (out["z_hat"].float().reshape(-1) * scale).cpu().tolist()
        gates = out["gates"].float().cpu().tolist()
        for i, y, pred, (a, v), (ga, gv) in zip(ids, batch["labels"].view(-1).cpu().tolist(),
                                                predictions, presence.cpu().tolist(), gates):
            rows.append(dict(id=i, label=y, prediction=pred, present_a=int(a), present_v=int(v),
                             gate_a=ga, gate_v=gv))
    _index(rows)
    return rows


def _score_rows(rows, dataset):
    return metrics(dataset, [r["label"] for r in rows], [r["prediction"] for r in rows])


def native_errors(rows, dataset):
    labels = np.array([float(r["label"]) for r in rows])
    scores = np.array([float(r["prediction"]) for r in rows])
    if dataset == "sims":
        scores = np.clip(scores, -1, 1)
        labels = np.clip(labels, -1, 1)
    return np.abs(scores - labels)


def paired_video_interval(ids, deltas, seed=1111):
    """Clip-weighted paired MAE difference, bootstrapping whole source videos."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if len(ids) != len(deltas) or not len(ids) or not np.isfinite(deltas).all():
        raise ValueError("Expected matched finite clip differences")
    videos, group = np.unique([i.split("$_$")[0] for i in ids], return_inverse=True)
    support = np.bincount(group)
    sums = np.bincount(group, weights=deltas)
    result = {"mean": float(deltas.mean()), "n": len(ids), "videos": len(videos), "ci95": None}
    if len(videos) > 1:
        rng = np.random.default_rng(seed)
        sample = rng.integers(0, len(videos), size=(5000, len(videos)))
        draws = sums[sample].sum(1) / support[sample].sum(1)
        result["ci95"] = np.quantile(draws, [.025, .975]).tolist()
    return result


def validate(model, loader, dataset, scale):
    was_training = model.training
    try:
        return _score_rows(predict(model, loader, scale), dataset)
    finally:
        model.train(was_training)


@torch.inference_mode()
def training_gate_means(model, loader):
    model.eval()
    sums = np.zeros(2, np.float64)
    counts = np.zeros(2, np.int64)
    for batch in loader:
        presence = batch["presence"].bool()
        gates = model.compute_gates(batch, presence).float()
        sums += (gates.double() * presence).sum(0).cpu().numpy()
        counts += presence.sum(0).cpu().numpy()
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return means.tolist(), counts.tolist()


def gate_permutation(rows, rng):
    """Shuffle the A/V tuple together across the entire same-presence stratum."""
    groups = {}
    for r in rows:
        groups.setdefault((r["present_a"], r["present_v"]), []).append(r["id"])
    donors = {}
    for pattern in sorted(groups):
        ids = sorted(groups[pattern])
        donors.update(zip(ids, rng.permutation(ids).tolist()))
    return donors


def _effective(rows, controls):
    return all((r["gate_a"], r["gate_v"]) == tuple(controls[r["id"]]) for r in rows)


def _shapley(loss):
    return ((loss["T"] - loss["TA"] + loss["TV"] - loss["TAV"]) / 2,
            (loss["T"] - loss["TV"] + loss["TA"] - loss["TAV"]) / 2)


def _reference_rows(model, loader, normal, scale, dataset):
    f = {}
    for name, mask in [("T", (False, False)), ("TA", (True, False)), ("TV", (False, True))]:
        f[name] = _index(predict(model, loader, scale, condition=mask))
    f["TAV"] = _index(normal)
    ids = set(f["TAV"])
    if any(set(x) != ids for x in f.values()):
        raise ValueError("Four-condition evaluation returned differing sample IDs")
    ref = []
    for row in normal:
        i = row["id"]
        predictions = {k: cond[i]["prediction"] for k, cond in f.items()}
        loss = {k: abs(row["label"] - pred) / scale for k, pred in predictions.items()}
        a, v = _shapley(loss)
        if dataset == "sims":
            truth = np.clip(row["label"], -1., 1.)
            metric_loss = {k: abs(truth - np.clip(pred, -1., 1.)) / scale for k, pred in predictions.items()}
            official_a, official_v = _shapley(metric_loss)
        else:
            official_a, official_v = a, v
        ref.append(dict(id=i, label=row["label"], present_a=row["present_a"], present_v=row["present_v"],
                        **predictions, u_a=a, u_v=v, u_a_official=official_a, u_v_official=official_v))
    return ref


def compare_reference(rows, reference):
    from scipy.stats import rankdata
    observed, fixed = _index(rows), _index(reference)
    if set(observed) != set(fixed):
        raise ValueError("Routing and G reference have different sample IDs")
    for i, r in observed.items():
        if not np.isclose(float(r["label"]), float(fixed[i]["label"]), atol=1e-6, rtol=0):
            raise ValueError(f"Reference label mismatch for {i}")
        for m in ("a", "v"):
            if int(r[f"present_{m}"]) != int(fixed[i][f"present_{m}"]):
                raise ValueError(f"Reference presence mismatch for {i}")
    result = {"primary_utility": "Shapley from unrounded |z-f|, before clipping",
              "secondary_utility": "Shapley from official native MAE / scale (SIMS clipped before error)"}
    for m in ("a", "v"):
        ids = [i for i, r in observed.items() if int(r[f"present_{m}"])]
        g = [float(observed[i][f"gate_{m}"]) for i in ids]
        u = [float(fixed[i][f"u_{m}"]) for i in ids]
        official = [float(fixed[i][f"u_{m}_official"]) for i in ids]
        gate_ranks = rankdata(g)
        result[m] = {"n": len(ids), "pearson": _corr(g, u), "spearman": _corr(gate_ranks, rankdata(u)),
                     "official_pearson": _corr(g, official), "official_spearman": _corr(gate_ranks, rankdata(official))}
    both = [result[m]["spearman"] for m in ("a", "v")]
    result["mean_spearman"] = float(np.mean(both)) if all(v is not None for v in both) else None
    both_official = [result[m]["official_spearman"] for m in ("a", "v")]
    result["mean_spearman_official"] = float(np.mean(both_official)) if all(v is not None for v in both_official) else None
    return result


def attach_reference(run_dir):
    """Join only completed same-seed runs. Can run after either G or C finishes."""
    run_dir = Path(run_dir)
    ref_dir = run_dir.parent.parent / "G" / run_dir.name
    if not (run_dir/"evaluation.json").exists() or not (ref_dir/"evaluation.json").exists():
        return {}
    current = json.loads((run_dir/"evaluation.json").read_text())
    ref = json.loads((ref_dir/"evaluation.json").read_text())
    if current["variant"] not in {"C", "P", "C_post"}:
        return {}
    for key in ("dataset", "seed", "comparison_key", "scale"):
        if current[key] != ref[key]:
            raise ValueError(f"Cannot pair G and {current['variant']}: {key} differs")
    correlations = {}
    for split in ("valid", "test"):
        correlations[split] = compare_reference(_read_csv(run_dir/split/"normal_predictions.csv"),
                                                 _read_csv(ref_dir/split/"g_reference.csv"))
        correlations[split]["reference_checkpoint_sha256"] = ref["checkpoint_sha256"]
        write_json(run_dir/split/"utility_correlation.json", correlations[split])
    if current["dataset"] == "sims" and (run_dir/"test/posthoc_sims.json").is_file():
        from .posthoc import compare_sims_groups
        compare_sims_groups(run_dir/"test", ref_dir/"test", ref["checkpoint_sha256"])
    return correlations


@torch.inference_mode()
def post_evaluate(model, loaders, dataset, variant, scale, out_dir, seed, *,
                  data_path=None, shuffles=20, comparison_key=None):
    if shuffles < 1:
        raise ValueError("shuffles must be positive")
    out_dir = project_output(out_dir)
    checkpoint = out_dir / "best_valid_mae.pt"
    protocol_key = None
    manifest = out_dir / "manifest.json"
    if manifest.is_file():
        common = json.loads(manifest.read_text())["common"]
        if common["seed"] != seed or fingerprint(common) != comparison_key:
            raise ValueError("Evaluation identity disagrees with the run manifest")
        protocol_key = fingerprint({k: v for k, v in common.items() if k != "seed"})
    means, counts = training_gate_means(model, loaders["train"])
    result = dict(dataset=dataset, variant=variant, scale=scale, seed=seed, comparison_key=comparison_key, protocol_key=protocol_key,
                  checkpoint_sha256=file_hash(checkpoint) if checkpoint.is_file() else None, shuffles=shuffles,
                  train_gate_means=means, train_gate_support=counts)
    for split_no, split in enumerate(("valid", "test")):
        normal = predict(model, loaders[split], scale)
        _write_csv(out_dir/split/"normal_predictions.csv", normal)
        indexed = _index(normal)
        controls = {r["id"]: [means[0]*r["present_a"], means[1]*r["present_v"]] for r in normal}
        fixed = normal if _effective(normal, controls) else predict(model, loaders[split], scale, overrides=controls)
        _write_csv(out_dir/split/"mean_gate_predictions.csv", fixed)
        scores = {"normal": _score_rows(normal, dataset), "mean_gate": _score_rows(fixed, dataset), "shuffle": []}
        ids = list(indexed)
        base_errors = native_errors(normal, dataset)
        paired_changes = np.zeros_like(base_errors)
        for n in range(shuffles):
            rng = np.random.default_rng(np.random.SeedSequence([seed, split_no, n]))
            donors = gate_permutation(normal, rng)
            controls = {i: [indexed[d]["gate_a"], indexed[d]["gate_v"]] for i, d in donors.items()}
            shuffled = normal if _effective(normal, controls) else predict(model, loaders[split], scale, overrides=controls)
            scores["shuffle"].append(_score_rows(shuffled, dataset))
            reordered = _index(shuffled)
            paired_changes += native_errors([reordered[i] for i in ids], dataset) - base_errors
            _write_csv(out_dir/split/f"shuffle_{n:02d}.csv", [dict(row, donor_id=donors[row["id"]]) for row in shuffled])
        scores["shuffle_delta_mae"] = float(np.mean([v["selection_mae"] - scores["normal"]["selection_mae"]
                                                     for v in scores["shuffle"]]))
        scores["shuffle_paired_by_video"] = paired_video_interval(ids, paired_changes/shuffles, seed)
        if variant == "G":
            reference = _reference_rows(model, loaders[split], normal, scale, dataset)
            _write_csv(out_dir/split/"g_reference.csv", reference)
        if split == "test" and dataset == "sims" and data_path is not None:
            from .posthoc import report_sims
            report_sims(data_path, out_dir/split, shuffles)
        result[split] = scores
    write_json(out_dir/"evaluation.json", result)
    if variant == "G":
        for other in ("C", "P", "C_post"):
            attach_reference(out_dir.parent.parent/other/out_dir.name)
    elif variant in {"C", "P", "C_post"}:
        attach_reference(out_dir)
    return result
