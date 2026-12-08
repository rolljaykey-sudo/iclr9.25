"""Frozen-expert Stage 1.6B calibration and source-video cross-validated routing.

All scores and regression losses use normalized units. Returned gates are free
gates (before safety). A donor gate always interpolates the recipient's own
protected endpoints. No prediction path accesses labels, fold IDs or sample IDs.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..stage16_features import column, features, fit_stats, legacy_probe_mean, safety_floor
from ..stage16_routing import _smooth_fit

ROUTES = ("S_static", "E_score", "V_corrob", "P_pred", "P_cap", "C_pred")
CONTROLS = ("t_only", "m_only", "m_tilde")
LAMBDAS = (.0001, .0003, .001, .003, .01, .03, .1, .3, 1., np.inf)
BETA = .01


def _validate_train(table):
    ids = list(table["ids"])
    folds = np.asarray(table["fold"])
    if (len(ids) != len(set(ids)) or folds.shape != (len(ids),)
            or set(folds.tolist()) != set(range(5))):
        raise ValueError("Expected unique sample IDs and five nonempty Stage 1.6B folds")
    video_fold = {}
    for sid, fold in zip(ids, folds):
        video = str(sid).split("$_$", 1)[0]
        if video_fold.setdefault(video, int(fold)) != fold:
            raise ValueError(f"Source video {video} appears in multiple folds")
    n = len(ids)
    for name in ("z", "t", "m"):
        if column(table, name).shape != (n,):
            raise ValueError(f"Misaligned score/label column {name}")
    for name, shape in (("quality", (n, 2)), ("presence", (n, 2)),
                        ("probabilities", (n, 3, 7))):
        if np.shape(table[name]) != shape:
            raise ValueError(f"Misaligned {name} in training table")
    return folds


def _subset(table, mask):
    keys = ("ids", "fold", "t", "m", "presence", "probabilities", "quality", "z")
    return {k: np.asarray(table[k])[mask] for k in keys}


def _calibrate(train):
    m = column(train, "m")
    present = np.asarray(train["presence"], bool)[:, 1]
    mu = legacy_probe_mean(train, 2)
    center = float(mu[present].mean()) if present.any() else 0.
    residual = np.where(present, mu-center, 0.)
    # Reuse the certified convex solver for mean SmoothL1(.1) + .005*(a²+beta_v²).
    bias, slopes, _, _, cert = _smooth_fit(column(train, "z"), m,
                                            np.column_stack((m, residual)))
    return {"b0": bias, "a": float(slopes[0]), "beta_v": float(slopes[1]),
            "visual_mean": center, "certificate": cert}


def calibrated_score(table, calibration):
    m = column(table, "m")
    present = np.asarray(table["presence"], bool)[:, 1]
    residual = np.where(present, legacy_probe_mean(table, 2)-calibration["visual_mean"], 0.)
    return calibration["b0"] + (1.+calibration["a"])*m + calibration["beta_v"]*residual


def endpoints(track, t, m, calibrated):
    """Return the oriented segment after applying the recipient's sign policy."""
    if track == "plain":
        return t, calibrated
    if track == "safe_tilde":
        floor = safety_floor(t, calibrated)
        # The inherited floor keeps concordant predictions unchanged; when crossing
        # zero it starts the segment at precisely .1 * calibrated. Avoid cancellation.
        start = np.where(floor != 0., .1*calibrated, t)
        return start, calibrated
    if track == "safe_m":
        # Orthogonal projection of each endpoint onto sign(m)*x >= .1*abs(m).
        # If both endpoints violate the margin, the entire segment is the boundary.
        # A zero raw anchor fixes both endpoints at exactly zero.
        sign, margin = np.sign(m), .1*np.abs(m)
        return sign*np.maximum(sign*t, margin), sign*np.maximum(sign*calibrated, margin)
    raise ValueError(f"Unknown protection track: {track}")


def _coords(table, calibration, stats=None):
    mt = calibrated_score(table, calibration)
    low = column(table, "t")
    source = dict(table, T1=low, G=mt)
    if stats is None:
        stats = fit_stats(source, "dual_7b", "C_pred")
    return source, low, mt, stats


def _x(source, low, high, stats, variant):
    base = "P_pred" if variant == "V_corrob" else variant
    x = features(source, base, stats, low, high)
    if variant == "V_corrob":
        return np.column_stack((x[:, :6], x[:, 12:18]))
    return x


def _standard(x):
    mean, std = x.mean(0), x.std(0)
    active = (np.ptp(x, axis=0) != 0.) & (std > 0.)
    return {"mean": mean.tolist(), "std": np.where(active, std, 1.).tolist(),
            "active": active.tolist()}


def _transform(x, standard):
    active = np.asarray(standard["active"], dtype=bool)
    out = np.zeros_like(x)
    out[:, active] = ((x[:, active] - np.asarray(standard["mean"])[active])
                      / np.asarray(standard["std"])[active])
    return out


def _objective(residual):
    absolute = np.abs(residual)
    return np.where(absolute < BETA, .5*residual**2/BETA, absolute-.5*BETA)


def _constant(low, delta, y):
    """Midpoint of the optimal closed static-gate interval, including flat objectives."""
    def derivative(g):
        return float(np.mean(np.clip((low+g*delta-y)/BETA, -1., 1.)*delta))

    bounds = []
    for lower_edge in (True, False):
        lo, hi = 0., 1.
        for _ in range(56):
            mid = (lo+hi)*.5
            slope = derivative(mid)
            if slope < 0. or (not lower_edge and slope == 0.):
                lo = mid
            else:
                hi = mid
        bounds.append((lo+hi)*.5)
    return float(np.mean(bounds))


def _gate_fit(x, low, high, y, lam, static=None):
    delta = high-low
    if np.isinf(lam) or x.shape[1] == 0:
        g = _constant(low, delta, y) if static is None else static
        return {"constant": g, "b": 0., "theta": np.zeros(x.shape[1]).tolist(),
                "objective": float(_objective(low+g*delta-y).mean())}
    n, p = x.shape

    def loss_grad(w):
        theta = w[1:]
        gate = expit(w[0]+x@theta)
        residual = low+gate*delta-y
        derivative = np.clip(residual/BETA, -1., 1.)*delta*gate*(1.-gate)/n
        value = _objective(residual).mean() + lam*(theta@theta)
        return value, np.r_[derivative.sum(), x.T@derivative+2*lam*theta]

    starts = (0., np.log(3.), -np.log(3.))
    best = None
    for i, bias in enumerate(starts):
        theta = np.random.default_rng(16080+i).normal(0., .01, p)
        out = minimize(loss_grad, np.r_[bias, theta], method="L-BFGS-B", jac=True,
                       options={"maxiter": 650, "maxls": 50, "ftol": 1e-13, "gtol": 1e-8})
        if not np.isfinite(out.fun) or not np.isfinite(out.x).all() or not out.success:
            raise ArithmeticError(f"Sigmoid gate optimization failed at start {i}: {out.message}")
        if best is None or out.fun < best["objective"]:
            best = {"constant": None, "b": float(out.x[0]), "theta": out.x[1:].tolist(),
                    "objective": float(out.fun), "start": i, "iterations": int(out.nit)}
    return best


def _gates(model, x):
    if model["constant"] is not None:
        return np.full(len(x), model["constant"])
    return expit(model["b"]+x@np.asarray(model["theta"]))


def _native_errors(dataset, pred, y):
    if dataset == "sims":
        return np.abs(np.clip(pred, -1., 1.)-np.clip(y, -1., 1.))
    return 3.*np.abs(pred-y)


def _name(lam):
    return "inf" if np.isinf(lam) else str(lam)


def _fold_parts(train, held):
    cal = _calibrate(train)
    source, low, high, stats = _coords(train, cal)
    held_source, held_low, held_high, _ = _coords(held, cal, stats)
    data = {}
    for variant in ROUTES:
        train_x = _x(source, low, high, stats, variant)
        normal = _standard(train_x)
        held_x = _x(held_source, held_low, held_high, stats, variant)
        data[variant] = (_transform(train_x, normal), _transform(held_x, normal), normal)
    return {"calibration": cal, "stats": stats, "train": (low, column(train, "m"), high),
            "held": (held_low, column(held, "m"), held_high), "x": data,
            "train_z": column(train, "z"), "held_z": column(held, "z")}


def fit_routes(table, dataset):
    """Fit all routes on train OOF scores; choose lambda via pooled held-fold native MAE."""
    if dataset not in ("mosi", "sims"):
        raise ValueError(f"Unsupported training dataset: {dataset}")
    folds = _validate_train(table)
    parts = [_fold_parts(_subset(table, folds != f), _subset(table, folds == f))
             for f in range(5)]
    cal = _calibrate(table)
    source, low, high, stats = _coords(table, cal)
    raw = column(table, "m")
    y = column(table, "z")
    tracks = ("plain", "safe_m", "safe_tilde") if dataset == "mosi" else ("plain",)
    fits = {}
    for v in CONTROLS:
        g = float(v != "t_only")
        fits["plain/"+v] = {"dataset": dataset, "variant": v, "track": "plain",
                            "n_train": len(y), "calibration": cal, "train_mean_gate": g}
    for track in tracks:
        start, end = endpoints(track, low, raw, high)
        boundaries = []
        for f in parts:
            a, b = endpoints(track, *f["train"])
            c, d = endpoints(track, *f["held"])
            boundaries.append((a, b, c, d, _constant(a, b-a, f["train_z"])))
        for variant in ROUTES:
            grid = (np.inf,) if variant == "S_static" else LAMBDAS
            results = {}
            for lam in grid:
                error_sum, scores = 0., []
                for f, (a, b, c, d, static) in zip(parts, boundaries):
                    tx, vx, _ = f["x"][variant]
                    model = _gate_fit(tx, a, b, f["train_z"], lam, static)
                    pred = c+(d-c)*_gates(model, vx)
                    errors = _native_errors(dataset, pred, f["held_z"])
                    scores.append(float(errors.mean()))
                    error_sum += float(errors.sum())
                results[_name(lam)] = {"pooled_mae": error_sum/len(y), "fold_mae": scores}
            optimum = min(v["pooled_mae"] for v in results.values())
            lam = max(v for v in grid if results[_name(v)]["pooled_mae"] <= optimum+1e-10)
            train_x = _x(source, low, high, stats, variant)
            normal = _standard(train_x)
            train_x = _transform(train_x, normal)
            model = _gate_fit(train_x, start, end, y, lam)
            fits[track+"/"+variant] = {
                "dataset": dataset, "track": track, "variant": variant, "n_train": len(y),
                "lambda_selected": "inf" if np.isinf(lam) else float(lam), "cv": results,
                "fold_sizes": [len(f["held_z"]) for f in parts],
                "fold_preprocessing": [{"calibration": f["calibration"], "stats": f["stats"],
                                        "standardization": f["x"][variant][2]} for f in parts],
                "calibration": cal, "stats": stats, "standardization": normal, **model,
                "train_mean_gate": float(_gates(model, train_x).mean())}
    return fits


def predict(fit, table, gate_override=None):
    """Predict in normalized units. Readout-only controls ignore the gate override."""
    variant = fit["variant"]
    if variant in CONTROLS:
        if variant == "m_tilde":
            score = calibrated_score(table, fit["calibration"])
        else:
            score = column(table, "t" if variant == "t_only" else "m")
        return score, np.full(len(score), fit["train_mean_gate"])
    src, low, high, stats = _coords(table, fit["calibration"], fit["stats"])
    if gate_override is None:
        x = _x(src, low, high, stats, variant)
        g = _gates(fit, _transform(x, fit["standardization"]))
    else:
        g = np.broadcast_to(np.asarray(gate_override, dtype=np.float64), low.shape)
    if not np.isfinite(g).all() or ((g < 0.) | (g > 1.)).any():
        raise ValueError("Free gate overrides must be finite and in [0,1]")
    a, b = endpoints(fit["track"], low, column(table, "m"), high)
    return (1.-g)*a + g*b, g
