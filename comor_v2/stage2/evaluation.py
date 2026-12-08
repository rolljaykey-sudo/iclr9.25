"""Paired Stage 2 evaluation of frozen readouts and joint raw A/V donor forwards."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np

from ..evaluation import metrics
from ..stage16_evaluation import donor_table, paired_permutations
from .readout import _split_table, method_keys, predict


KINDS = ("gate_shuffle", "mean_gate", "av_frozen_gate", "av_recomputed_gate")
METRIC_DATASETS = {"mosi": "mosi", "mosei": "mosi", "sims": "sims", "simsv2": "sims"}
BOOTSTRAP_SEED = 2026


def donor_plans(table, ds, split):
    """Stable in clip IDs, independent of deployment seed and readout."""
    args = (table["ids"], table["presence"], METRIC_DATASETS[ds], split)
    return (np.asarray(paired_permutations(*args, "av", 5)),
            np.asarray(paired_permutations(*args, "gate", 20)))


def _check_plan(plan, presence, repeats):
    plan = np.asarray(plan)
    n = len(presence)
    if plan.shape != (repeats, n) or plan.dtype.kind not in "iu":
        raise ValueError("Donor plan has incorrect shape or index type")
    order = np.arange(n)
    if not np.all(np.sort(plan, axis=1) == order):
        raise ValueError("Donors must form a split-wide permutation")
    if not np.all(presence[plan] == presence):
        raise ValueError("Donors changed A/V presence")
    _, group, counts = np.unique(presence, axis=0, return_counts=True, return_inverse=True)
    if np.any((plan == order) & (counts[group] > 1)):
        raise ValueError("Only singleton presence strata may use self-donors")
    return plan


def _intervals(ids, differences):
    """Share the exact same 5,000 whole-video draws across all paired contrasts."""
    diffs = np.asarray(differences, dtype=np.float64)
    videos, group, support = np.unique([i.split("$_$", 1)[0] for i in ids],
                                       return_inverse=True, return_counts=True)
    sums = np.stack([np.bincount(group, weights=delta) for delta in diffs], axis=1)
    v = len(videos)
    intervals = [dict(mean=float(delta.mean()), n=len(ids), videos=v, ci95=None) for delta in diffs]
    if v < 2:
        return intervals
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((5000, len(diffs)))
    for start in range(0, len(draws), 100):
        indices = rng.integers(0, v, size=(100, v))
        # Count whole videos once so memory use does not grow as draws * videos * methods.
        offsets = v * np.arange(100)[:, None]
        counts = np.bincount((offsets + indices).ravel(), minlength=100 * v).reshape(100, v)
        draws[start:start + 100] = (counts @ sums) / (counts @ support)[:, None]
    bounds = np.quantile(draws, [.025, .975], axis=0).T
    for interval, bound in zip(intervals, bounds, strict=True):
        interval["ci95"] = bound.tolist()
    return intervals


def evaluate_tables(table, fits, ds, seed, split, out, *, donors=None, donor_scores=None,
                    permutations=None):
    """Evaluate a complete grid; donor_scores must come from real recipient-text/donor-A/V G forwards.

    Input expert scores and z are normalized. Exported labels, predictions, errors and
    intervals are native. Indices in interventions.npz index the exported recipient IDs.
    """
    if ds not in METRIC_DATASETS or split not in ("valid", "test"):
        raise ValueError("Unexpected cohort or split for Stage 2 evaluation")
    if set(fits) != set(method_keys(ds)):
        raise ValueError("Expected the complete preregistered readout grid")
    ids = np.asarray(table["ids"])
    n = len(ids)
    presence = np.asarray(table["presence"])
    if (ids.shape != (n,) or ids.dtype.kind != "U" or not n or len(set(ids)) != n
            or presence.shape != (n, 2) or not np.isin(presence, [False, True]).all()
            or np.shape(table["quality"]) != (n, 2) or np.shape(table["probabilities"]) != (n, 3, 7)):
        raise ValueError("Misaligned, duplicate or missing evaluation records")
    if donors is None or permutations is None:
        raw, shuffled = donor_plans(table, ds, split)
        donors = raw if donors is None else donors
        permutations = shuffled if permutations is None else permutations
    donors = _check_plan(donors, presence, 5)
    permutations = _check_plan(permutations, presence, 20)
    donor_scores = np.asarray(donor_scores, np.float64)
    if donor_scores.shape != donors.shape or not np.isfinite(donor_scores).all():
        raise ValueError("Five aligned raw donor G forwards are required")
    scale = 3. if METRIC_DATASETS[ds] == "mosi" else 1.
    labels = scale * np.asarray(table["z"], np.float64)
    for x in (labels, table["T1"], table["G"]):
        if np.shape(x) != (n,) or not np.isfinite(x).all():
            raise ValueError("Misaligned native labels or normalized endpoints")

    def errors(p):
        if METRIC_DATASETS[ds] == "sims":
            return np.abs(np.clip(p, -1., 1.) - np.clip(labels, -1., 1.))
        return np.abs(p - labels)

    def score(p):
        return metrics(METRIC_DATASETS[ds], labels, p)

    swaps = [donor_table(table, index, g) for index, g in zip(donors, donor_scores, strict=True)]
    clips = dict(ids=ids, labels=labels, T=table["T1"], G=table["G"], presence=presence,
                 quality=table["quality"], probabilities=table["probabilities"])
    for name in ("reference", "mu", "r_V", "U_T", "C_AV", "Q_A", "Q_V"):
        if name in table:
            clips[name] = table[name]
    audit = dict(ids=ids, av_donors=donors, gate_donors=permutations, swapped_G=donor_scores)
    reports = {}
    for key in method_keys(ds):
        fit = fits[key]
        if key != "/".join(fit[k] for k in ("family", "track", "variant")):
            raise ValueError("Readout identity differs from its fit key")

        def infer(x, gate=None):
            p, h = predict(fit, x, gate)
            if (p.shape != (n,) or h.shape != (n,) or not np.isfinite(p).all()
                    or not np.isfinite(h).all() or np.any((h < 0.) | (h > 1.))):
                raise ValueError(f"Invalid deployed readout for {key}")
            return scale * p, h

        normal, gates = infer(table)
        base_errors = errors(normal)
        train_mean = fit["train_mean_gate"]
        mean_scores, _ = infer(table, train_mean)
        clips[key + "/prediction"] = normal
        clips[key + "/gate"] = gates
        clips[key + "/mean_gate"] = errors(mean_scores) - base_errors
        clips[key + "/mean_gate_prediction"] = mean_scores
        # Constant gate controls can reuse their normal prediction exactly.
        if np.ptp(gates) == 0.:
            shuffled = np.broadcast_to(normal, permutations.shape)
        else:
            shuffled = np.stack([infer(table, gates[index])[0] for index in permutations])
        frozen, recomputed, updated_gates = [], [], []
        for swapped in swaps:
            p, _ = infer(swapped, gates)
            q, h = infer(swapped)
            frozen.append(p)
            recomputed.append(q)
            updated_gates.append(h)
        predictions = {"gate_shuffle": shuffled, "av_frozen_gate": np.asarray(frozen),
                       "av_recomputed_gate": np.asarray(recomputed)}
        replicate_metrics = {}
        for name, values in predictions.items():
            audit[key + "/" + name] = values
            # Subtract before averaging so unchanged predictions produce bit-exact zeros.
            clips[key + "/" + name] = (errors(values) - base_errors).mean(axis=0)
            if name == "gate_shuffle" and np.ptp(gates) == 0.:
                replicate_metrics[name] = [score(normal)] * len(values)
            else:
                replicate_metrics[name] = [score(p) for p in values]
        audit[key + "/av_recomputed_free_gate"] = np.asarray(updated_gates)
        reports[key] = {
            "normal": score(normal), "mean_gate": score(mean_scores), "train_mean_gate": train_mean,
            "replicate_metrics": replicate_metrics,
            "gate_summary": {"mean": float(gates.mean()), "std": float(gates.std()),
                             "quantiles": np.quantile(gates, [0, .25, .5, .75, 1]).tolist()},
            "paired_control_minus_normal": {}}

    intervals = iter(_intervals(ids, [clips[k + "/" + name] for k in reports for name in KINDS]))
    for row in reports.values():
        row["paired_control_minus_normal"] = {name: next(intervals) for name in KINDS}
    result = dict(dataset=ds, split=split, seed=int(seed), rows=reports, scale=scale,
                  bootstrap={"unit": "source_video", "draws": 5000, "seed": BOOTSTRAP_SEED},
                  score_units={"T": "normalized", "G": "normalized", "swapped_G": "normalized",
                               "prediction": "native", "label": "native", "error_delta": "native"})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", **clips)
    np.savez_compressed(out / "interventions.npz", **audit)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return [out / p for p in ("results.json", "predictions.npz", "interventions.npz")]


def eval_task(root, ds, seed, split, out, *, unlock_test=False):
    """Evaluate one deployment seed. Cross the release boundary before opening test inputs."""
    if ds not in ("mosei", "simsv2") or split not in ("valid", "test") or seed not in (1111, 2222, 3333):
        raise ValueError("Unexpected Stage 2 deployment task")
    if split == "test":
        from .pipeline import require_release
        require_release(root, ds, unlock_test)
    from .data import Prepared
    from .experts import Predictor

    cohort = Path(root) / ds
    part = Prepared(cohort / "prepare", split, "T")
    if split == "test":
        with np.load(cohort / "release_labels" / "labels.npz", allow_pickle=False) as release:
            if list(part.ids) != release["ids"].tolist():
                raise ValueError("Released test labels do not match prepared IDs")
            labels = release["labels"]
    else:
        labels = part.labels
    table = _split_table(root, ds, split, labels)
    if list(part.ids) != table["ids"].tolist():
        raise ValueError("Prepared and probe IDs disagree")
    fit_artifact = json.loads((cohort / "fits" / "fits.json").read_text())
    if fit_artifact["dataset"] != ds:
        raise ValueError("Readout fit dataset mismatch")
    donors, permutations = donor_plans(table, ds, split)
    for role, name in (("T", "T1"), ("G", "G")):
        model = Predictor(root, ds, role, seed, split)
        if list(model.ids) != list(part.ids):
            raise ValueError("Expert IDs disagree with the prepared split")
        table[name] = model.predict()
        if role == "G":
            displaced = [model.predict(donors=index) for index in donors]
        del model
        gc.collect()
    return evaluate_tables(table, fit_artifact["fits"], ds, seed, split, out,
                           donors=donors, donor_scores=displaced, permutations=permutations)
