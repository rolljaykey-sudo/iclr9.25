"""Frozen endpoint calibration and bounded residual readouts trained on grouped held rows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, ndtr, softmax, xlogy

from .. import stage16_routing
from ..stage16_features import _probe, column
from ..stage2 import readout as s2

ROUTERS = ("R_score", "R_anchor", "R_post")
FEATURES = ("abs_T_minus_G", "abs_T_minus_abs_G", "opposite_sign",
            "vision_preference_T", "audio_preference_T", "text_preference_T", "U_T",
            "entropy_T_minus_G", "JS")
DIM = dict(zip(ROUTERS, (3, 7, 9)))
BETA, RIDGE = .1, .005
FIELDS = ("T", "G", "logits_T", "logits_G")


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def checked_ids(values):
    ids = np.asarray(values)
    if ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique, nonempty string IDs")
    return ids


def align(record, ids):
    source = checked_ids(record["ids"])
    if len(source) != len(ids) or set(source) != set(ids):
        raise ValueError("Artifact coverage differs from the expected IDs")
    index = {sid: i for i, sid in enumerate(source)}
    order = [index[sid] for sid in ids]
    return {k: np.asarray(v)[order] for k, v in record.items()}


def with_endpoints(probe, endpoints):
    merged = dict(probe)
    rows = align(endpoints, checked_ids(probe["ids"]))
    for k in FIELDS:
        merged[k] = rows[k]
    merged["T1"] = merged["T"]
    return merged


def hl_targets(labels):
    z = np.asarray(labels, np.float64)
    if z.ndim != 1 or not np.isfinite(z).all() or (np.abs(z) > 1.000001).any():
        raise ValueError("Expected normalized HL labels in [-1,1]")
    anchors = np.linspace(-1., 1., 31)
    edges = np.r_[-1., (anchors[:-1] + anchors[1:]) * .5, 1.]
    mass = np.diff(ndtr((edges - z[:, None]) / .05), axis=1)
    return mass / mass.sum(1, keepdims=True)


def _logits(table, role):
    logits = np.asarray(table["logits_" + role], np.float64)
    if logits.shape != (len(table["G"]), 31) or not np.isfinite(logits).all():
        raise ValueError("Expected 31 finite endpoint logits per clip")
    return logits


def fit_temperature(logits, targets):
    def ce(temp):
        scaled = logits / temp
        return float(np.mean(logsumexp(scaled, axis=1) - np.sum(targets * scaled, axis=1)))
    sol = minimize_scalar(ce, method="bounded", bounds=(.5, 3.), options={"xatol": 1e-12})
    temp = min((1., .5, 3., float(sol.x)), key=ce)
    if not sol.success or not np.isfinite(ce(temp)):
        raise ArithmeticError("Failed to calibrate an endpoint temperature")
    return {"temperature": temp, "train_ce": ce(temp), "uncalibrated_ce": ce(1.)}


def feature_matrix(table, temperatures=None, dim=7):
    t, g = column(table, "T1"), column(table, "G")
    coords = [np.abs(t - g), np.abs(t) - np.abs(g), (t * g < 0)]
    if dim > 3:
        for m in (2, 1, 0):
            prob, mu, valid = _probe(table, m)
            coords.append(valid * (np.abs(mu - g) - np.abs(mu - t)))
        coords.append(2 * np.minimum(prob[:, :3].sum(1), prob[:, 4:].sum(1)))
    if dim == 9:
        p, q = [softmax(_logits(table, m) / temperatures[m]["temperature"], axis=1) for m in ("T", "G")]
        def entropy(x):
            return -xlogy(x, x).sum(1)
        hp, hq = entropy(p), entropy(q)
        coords.extend(((hp - hq) / np.log(31.), (entropy((p + q) / 2) - (hp + hq) / 2) / np.log(2.)))
    matrix = np.column_stack(coords)
    if matrix.shape != (len(t), dim) or not np.isfinite(matrix).all():
        raise ValueError("Invalid residual router feature matrix")
    return matrix


def _static_fit(table, name):
    family = "single_7b" if name == "G_cal" else "dual_7b"
    return dict(s2._fit_nested(table, name), family=family, variant=name, track="plain")


def _router_fit(table, static, x):
    """Piecewise smooth multistart. The recorded stationarity diagnostic is local."""
    y, delta = column(table, "z"), column(table, "T1") - column(table, "G")
    base, _ = s2.predict(static, table)
    w = static["w"]
    def fg(theta, clipped=True):
        raw = w + x @ theta
        gate = np.clip(raw, 0., 1.) if clipped else raw
        residual = base + (gate - w) * delta - y
        absolute = np.abs(residual)
        loss = np.where(absolute <= BETA, residual**2 / (2 * BETA), absolute - BETA / 2)
        slope = np.clip(residual / BETA, -1., 1.) * delta
        if clipped:
            slope = slope * ((raw > 0.) & (raw < 1.))
        grad = x.T @ slope / len(y) + 2 * RIDGE * theta
        return float(loss.mean() + RIDGE * (theta @ theta)), grad
    zero = np.zeros(x.shape[1], np.float64)
    options = {"maxiter": 1500, "ftol": 1e-15, "gtol": 1e-10, "maxls": 75}
    ridge = minimize(fg, zero, args=(False,), jac=True, method="L-BFGS-B", options=options)
    starts = [zero, ridge.x]
    for row in .01 * np.eye(len(zero)):
        starts.extend((row, -row))
    best, best_value = zero, fg(zero)[0]
    runs = []
    for start in starts:
        sol = minimize(fg, start, jac=True, method="L-BFGS-B", options=options)
        for theta in (start, sol.x):
            val, grad = fg(theta)
            if not np.isfinite(val) or not np.isfinite(grad).all():
                raise ArithmeticError("Nonfinite multistart router fit")
            if val < best_value or (val == best_value and theta @ theta < best @ best):
                best, best_value = theta.copy(), val
        runs.append({"objective": float(sol.fun), "iterations": int(sol.nit),
                     "converged": bool(sol.success), "status": str(sol.message)})
    raw = w + x @ best
    gate = np.clip(raw, 0., 1.)
    return {"theta": best.tolist(), "train_mean_gate": float(gate.mean()),
            "certificate": {"solver": "fp64_piecewise_lbfgs_multistart", "runs": runs,
                            "objective": best_value, "zero_objective": fg(zero)[0],
                            "gradient_max_abs": float(np.abs(fg(best)[1]).max()),
                            "gate_saturated_fraction": float(np.mean((raw <= 0.) | (raw >= 1.))),
                            "unclipped_objective": float(ridge.fun)}}


def fit_all(table, ds):
    checked_ids(table["ids"])
    table = dict(table, T1=table["T"])
    for key in ("T1", "G", "z"):
        if column(table, key).shape != (len(table["ids"]),):
            raise ValueError("Misaligned OOF endpoint or label")
    models = {name: _static_fit(table, name) for name in ("G_cal", "S_static", "U_four")}
    if ds == "simsv2":
        models["C_G"] = stage16_routing.fit_family(table, "single_7b", "C_pred")
    targets = hl_targets(column(table, "z"))
    temps = {role: fit_temperature(_logits(table, role), targets) for role in ("T", "G")}
    x = feature_matrix(table, temps, 9)
    for name, dim in DIM.items():
        models[name] = dict(_router_fit(table, models["U_four"], x[:, :dim]), features=list(FEATURES[:dim]))
    return {"dataset": ds, "n_oof": len(table["ids"]), "temperatures": temps, "models": models}


def predict(fits, name, table, gate_override=None):
    """Use raw normalized endpoints, including when temperature-scaled posteriors are present."""
    table = dict(table, T1=table["T"])
    models = fits["models"]
    if name in ("T", "G"):
        return column(table, name), np.full(len(table[name]), float(name == "T"))
    if name == "C_G":
        return stage16_routing.predict(models[name], table)
    if name in ("G_cal", "U_four", "S_static"):
        return s2.predict(models[name], table)
    if name.endswith("_guard"):
        if fits["dataset"] != "simsv2":
            raise ValueError("Polarity guard requires CH-SIMS v2")
        raw, gates = predict(fits, name.removesuffix("_guard"), table, gate_override)
        gcal, _ = predict(fits, "G_cal", table)
        donor, _ = predict(fits, "C_G", table)
        return apply_guard(raw, gcal, donor), gates
    static = models["U_four"]
    w = static["w"]
    base, _ = s2.predict(static, table)
    if gate_override is None:
        x = feature_matrix(table, fits["temperatures"], DIM[name])
        gate = np.clip(w + x @ models[name]["theta"], 0., 1.)
    else:
        gate = np.broadcast_to(np.asarray(gate_override, np.float64), base.shape)
        if not np.isfinite(gate).all() or ((gate < 0) | (gate > 1)).any():
            raise ValueError("External gate outside [0,1]")
    return base + (gate - w) * (column(table, "T1") - column(table, "G")), gate


def apply_guard(raw, gcal, donor):
    replace = (np.abs(gcal) < .05) & ((raw > 0.) != (donor > 0.))
    return np.where(replace, np.where(donor > 0., 1e-6, 0.), raw)


def fit_readout(root, ds, backbone, variant):
    from . import protocol
    from .data import open_part

    root = Path(root)
    probe = load_npz(root / ds / "probe" / "train.npz")
    ids = checked_ids(probe["ids"])
    part = open_part(root, ds, "train", "T")
    if not np.array_equal(part.ids, ids):
        raise ValueError("Probe IDs differ from official training IDs")
    folds = np.asarray(probe["fold"])
    if folds.shape != ids.shape or set(folds) != set(range(5)):
        raise ValueError("Incomplete grouped OOF probe")
    if any(len(set(folds[ix])) != 1 for ix in _video_indices(ids)):
        raise ValueError("Source videos span probe folds")
    endpoints = {}
    for k in range(5):
        held = load_npz(protocol.fit_dir(root, ds, backbone, variant, "oof", k) / "held.npz")
        mask = folds == k
        held = align(held, ids[mask])
        for key in FIELDS:
            vals = np.asarray(held[key], np.float64)
            if key not in endpoints:
                endpoints[key] = np.empty((len(ids), *vals.shape[1:]), np.float64)
            endpoints[key][mask] = vals
    scale = float(protocol.DATASETS[ds]["scale"])
    table = dict(probe, **endpoints, z=np.asarray(part.labels, np.float64).reshape(-1) / scale)
    result = dict(fit_all(table, ds), backbone=backbone, variant=variant, source="grouped_train_oof")
    path = protocol.cell_dir(root, ds, backbone, variant) / "readouts" / "fits.json"
    protocol.atomic_json(path, result)
    return [path]


def _video_indices(ids):
    groups = {}
    for i, sid in enumerate(ids):
        video, sep, clip = sid.partition("$_$")
        if not sep or not video or not clip:
            raise ValueError("Missing source video or clip ID")
        groups.setdefault(video, []).append(i)
    return groups.values()
