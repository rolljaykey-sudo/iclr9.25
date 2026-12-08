"""Stage 2 readouts fitted once to normalized, grouped out-of-fold expert predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .. import stage16_routing as archived
from ..stage16_features import column, legacy_probe_mean


DYNAMIC = ("E_score", "P_pred", "P_cap", "C_pred")
FAMILIES = {
    "base": ("T", "G"),
    "single_7b": ("G_affine", "G_cal", *DYNAMIC),
    "dual_7b": ("S_static", "S_mae_archived", "U_noV", "U_four", *DYNAMIC),
}
BETA = .1
PENALTY = .005


def method_keys(ds):
    if ds not in ("mosei", "mosi", "simsv2", "sims"):
        raise ValueError(f"Unknown Stage 2 readout dataset {ds}")
    return tuple(f"{family}/{track}/{name}"
                 for family, names in FAMILIES.items()
                 for track in (("plain", "safe") if family == "dual_7b" and ds in ("mosei", "mosi")
                               else ("plain",))
                 for name in names)


def _visual(table, center):
    present = np.asarray(table["presence"], dtype=bool)[:, 1]
    mu = legacy_probe_mean(table, 2)
    if center is None:
        center = float(mu[present].mean()) if present.any() else 0.
    return np.where(present, mu - center, 0.), center


def _fit_nested(table, variant):
    g, y = column(table, "G"), column(table, "z")
    features = {}
    if variant != "S_static":
        features["b"] = np.ones_like(g)
    if variant in ("S_static", "U_noV", "U_four"):
        features["w"] = column(table, "T1") - g
    if variant != "S_static":
        features["a"] = g
    center = 0.
    if variant in ("G_cal", "U_four"):
        features["c"], center = _visual(table, None)
    design = np.column_stack(list(features.values()))
    penalized = np.array([key in ("a", "c") for key in features])
    init = np.array([.5 if key == "w" else 0. for key in features])
    bounds = [(0., 1.) if key == "w" else (None, None) for key in features]

    def objective(x):
        residual = g + design @ x - y
        absolute = np.abs(residual)
        loss = np.where(absolute <= BETA, .5 * residual**2 / BETA, absolute - .5 * BETA)
        reg = x * penalized
        grad = design.T @ np.clip(residual / BETA, -1., 1.) / len(y)
        return loss.mean() + PENALTY * (reg @ reg), grad + 2. * PENALTY * reg

    solution = minimize(objective, init, jac=True, method="L-BFGS-B", bounds=bounds,
                        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000, "maxls": 70})
    x = solution.x
    value, grad = objective(x)
    projected = np.asarray([
        v - np.clip(v - d, 0., 1.) if key == "w" else d
        for key, v, d in zip(features, x, grad, strict=True)])
    kkt = float(np.max(np.abs(projected)))
    if not np.isfinite(value) or not np.isfinite(kkt) or kkt > 2e-6:
        raise ArithmeticError(f"{variant} constrained SmoothL1 fit failed KKT check: {kkt:g}")
    params = dict.fromkeys(("b", "w", "a", "c"), 0.)
    params.update({key: float(v) for key, v in zip(features, x, strict=True)})
    return dict(**params, visual_center=center, train_mean_gate=params["w"],
                trainable=list(features), gate_definition="fixed fitted weight on T minus G",
                certificate={"solver": "lbfgsb", "objective": float(value),
                             "projected_gradient_max": kkt, "iterations": int(solution.nit)})


def fit_all(table, ds):
    """Return JSON-serializable fits keyed by family/track/variant."""
    ids = np.asarray(table["ids"])
    if ids.ndim != 1 or not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("OOF readout fit needs unique IDs")
    for key in ("T1", "G", "z"):
        if len(column(table, key)) != len(ids):
            raise ValueError(f"OOF readout fit misaligned {key}")
    fits = {}
    for key in method_keys(ds):
        family, track, variant = key.split("/")
        if track == "safe":
            # Safety is a deployment rule. Reuse exactly the plain fit.
            model = fits[f"{family}/plain/{variant}"].copy()
        elif family == "base":
            model = dict(train_mean_gate=float(variant == "G"), gate_definition="fixed base expert",
                         certificate={"solver": "passthrough"})
        elif variant in DYNAMIC or variant == "S_mae_archived":
            name = "S_static" if variant == "S_mae_archived" else variant
            model = archived.fit_family(table, family, name)
            model.update(archived_variant=name, gate_definition="weight on high endpoint")
            if not np.any(model["theta"]):
                model["train_mean_gate"] = model["b"]
        else:
            model = _fit_nested(table, variant)
        model.update(family=family, track=track, variant=variant, n_train=len(ids))
        fits[key] = model
    return fits


def predict(fit, table, gate_override=None):
    """Normalized score and free gate. Safe scores use the G in the evaluated table."""
    name = fit["variant"]
    if fit["family"] == "base":
        scores = column(table, "T1" if name == "T" else "G")
        gates = np.full(len(scores), fit["train_mean_gate"])
    elif "archived_variant" in fit:
        plain = dict(fit, variant=fit["archived_variant"], protected=False)
        scores, gates = archived.predict(plain, table, gate_override)
    else:
        g = column(table, "G")
        scores = fit["b"] + (1. + fit["a"]) * g
        if "w" in fit["trainable"]:
            scores = scores + fit["w"] * (column(table, "T1") - g)
        if "c" in fit["trainable"]:
            scores = scores + fit["c"] * _visual(table, fit["visual_center"])[0]
        gates = np.full(len(scores), fit["w"])
    if fit["track"] == "safe":
        anchor = column(table, "G")
        sign = np.sign(anchor)
        scores = sign * np.maximum(sign * scores, .1 * np.abs(anchor))
    return scores, gates


def _split_table(root, ds, split, labels):
    with np.load(Path(root) / ds / "probe" / f"{split}.npz", allow_pickle=False) as probe:
        table = {k: probe[k] for k in ("ids", "presence", "probabilities", "quality")}
        for key in ("reference", "mu", "r_V", "U_T", "C_AV", "Q_A", "Q_V"):
            if key in probe:
                table[key] = probe[key]
    ids = table["ids"]
    n = len(ids)
    if (ids.shape != (n,) or ids.dtype.kind != "U" or len(set(ids)) != n or not n
            or table["presence"].shape != (n, 2) or table["quality"].shape != (n, 2)
            or table["probabilities"].shape != (n, 3, 7)):
        raise ValueError(f"Invalid probe split {ds}/{split}")
    from .protocol import DATASETS
    y = np.asarray(labels, np.float64).reshape(-1)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError(f"Missing or misaligned labels for {ds}/{split}")
    table["z"] = y / float(DATASETS[ds]["scale"])
    return table


def fit_task(root, ds, out):
    """Require exact grouped held coverage on both experts before training the readouts."""
    from .data import Prepared, grouped_plan

    cohort = Path(root) / ds
    part = Prepared(cohort / "prepare", "train", "T")
    table = _split_table(root, ds, "train", part.labels)
    ids = table["ids"]
    if list(part.ids) != ids.tolist():
        raise ValueError("OOF prepared/probe IDs disagree")
    plan = grouped_plan(ids.tolist())
    lookup = {sid: i for i, sid in enumerate(ids)}
    for key, role in (("T1", "T"), ("G", "G")):
        scores = np.full(len(ids), np.nan)
        for fold, item in enumerate(plan):
            path = cohort / "oof" / role / str(fold) / "held.npz"
            with np.load(path, allow_pickle=False) as held:
                held_ids, held_scores = held["ids"], held["scores"]
            expected = ids[np.asarray(item["outer_held"], dtype=int)]
            if (len(held_ids) != len(expected) or set(held_ids) != set(expected)
                    or held_scores.shape != (len(held_ids),) or not np.isfinite(held_scores).all()):
                raise ValueError(f"Invalid grouped held scores for {role} fold {fold}")
            scores[[lookup[sid] for sid in held_ids]] = held_scores
        table[key] = scores
    fits = fit_all(table, ds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fits.json"
    path.write_text(json.dumps({"dataset": ds, "fits": fits}, indent=2, allow_nan=False) + "\n")
    return [path]
