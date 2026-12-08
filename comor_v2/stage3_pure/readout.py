"""Train-OOF pure routers and paired validation. All inputs are in normalized units."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, xlogy

from ..stage16_features import _moments, _probe, column, visual_residual
from ..stage3 import analysis, evaluation, protocol, readout as legacy


C_FEATURES = ("abs_T_minus_G", "abs_T_minus_abs_G", "opposite_sign",
              "vision_preference_T", "audio_preference_T", "text_preference_T",
              "opp_V", "C_AV")
U_FEATURES = ("ambiguity_T", "ambiguity_V", "ambiguity_A",
              "entropy_T_minus_G", "JS", "Q_V")
FEATURES = C_FEATURES + U_FEATURES
LAMBDAS = (.001, .003, .01, .03, .1, .3, 1., 3., 10.)
ROUTERS = tuple(f"{host}_R_{axes}" for host in ("S", "U4") for axes in ("C", "U", "CU")) + ("DG_R_CU",)
STATIC = ("S_static", "U_four")
METHODS = ("T", "G", *STATIC, *ROUTERS)
BETA = .1


def _prepare(table):
    t, g = column(table, "T"), column(table, "G")
    n = len(t)
    presence = np.asarray(table["presence"])
    if (g.shape != t.shape or presence.shape != (n, 2) or not np.isin(presence, (0, 1)).all()
            or np.shape(table["probabilities"]) != (n, 3, 7) or np.shape(table["quality"]) != (n, 2)):
        raise ValueError("Mismatched endpoint, probe or modality-availability rows")
    return dict(table, T1=t)


def _features(table, stats):
    t, g = column(table, "T"), column(table, "G")
    probes = [_probe(table, m) for m in range(3)]
    vt, va, vv = [np.tanh(mu / s) for (_, mu, _), s in zip(probes, stats["probe_scale"], strict=True)]
    _, (pa, _, ok_a), (pv, _, ok_v) = probes
    opp_a, opp_v = np.maximum(0., -vt * va) * ok_a, np.maximum(0., -vt * vv) * ok_v
    # Half the Wasserstein-1 distance on seven equally spaced anchors spanning [-1,1].
    w_half = np.abs(np.cumsum(pa - pv, axis=1)[:, :-1]).mean(axis=1)
    corroboration = opp_a * opp_v * (1. - w_half)
    pref = [valid * (np.abs(mu - g) - np.abs(mu - t)) for _, mu, valid in reversed(probes)]
    amb = [2. * np.minimum(p[:, :3].sum(1), p[:, 4:].sum(1)) * valid for p, _, valid in probes]
    p, q = (softmax(legacy._logits(table, role) / stats["temperatures"][role]["temperature"], axis=1)
            for role in ("T", "G"))

    def entropy(prob):
        return -xlogy(prob, prob).sum(axis=1)

    hp, hq = entropy(p), entropy(q)
    ent_delta = (hp - hq) / np.log(31.)
    js = (entropy((p + q) / 2.) - .5 * (hp + hq)) / np.log(2.)
    quality = np.where(ok_v, np.asarray(table["quality"], dtype=np.float64)[:, 1], 0.)
    if not np.isfinite(quality).all() or ((quality < 0.) | (quality > 1.)).any():
        raise ValueError("Present visual quality must be finite and within [0,1]")
    return np.column_stack((np.abs(t - g), np.abs(t) - np.abs(g), t * g < 0,
                            *pref, opp_v, corroboration, amb[0], amb[2], amb[1], ent_delta, js, quality))


def _preprocess(table):
    targets = legacy.hl_targets(column(table, "z"))
    stats = {"probe_scale": _moments(table, range(3))[1],
             "temperatures": {r: legacy.fit_temperature(legacy._logits(table, r), targets) for r in ("T", "G")}}
    raw = _features(table, stats)
    stats.update(feature_names=list(FEATURES), mean=raw.mean(axis=0).tolist(),
                 std=np.maximum(raw.std(axis=0), .001).tolist())
    models = {name: legacy._static_fit(table, name) for name in STATIC}
    return stats, models


def _standardize(table, stats):
    return (_features(table, stats) - stats["mean"]) / stats["std"]


def _inputs(name, table, x, models):
    axis = name.rsplit("_", 1)[-1]
    if axis == "C":
        x = x[:, :len(C_FEATURES)]
    elif axis == "U":
        x = x[:, len(C_FEATURES):]
    design = np.column_stack((np.ones(len(x)), x))
    t, g = column(table, "T"), column(table, "G")
    directions = [t - g]
    host = models["S_static" if name.startswith("S_") else "U_four"]
    offset = g + host["b"] + host["a"] * g
    reference, lower, upper = [host["w"]], [0.], [1.]
    if not name.startswith("S_"):
        rv = visual_residual(table, {"mean": [0., 0., host["visual_center"]]})
        if name == "DG_R_CU":
            c0 = host["c"]
            directions.append(rv)
            reference.append(c0)
            lower.append(min(0., c0) - .05)
            upper.append(max(.35, 2. * abs(c0)))
        else:
            offset = offset + host["c"] * rv
    return (design, offset, np.column_stack(directions), np.asarray(reference),
            np.asarray(lower), np.asarray(upper))


def _apply(data, gates):
    return data[1] + (data[2] * gates).sum(axis=-1)


def _route(model, data):
    design, _, _, ref, lo, hi = data
    gates = np.clip(ref + design @ np.asarray(model["theta"]), lo, hi)
    return _apply(data, gates), gates


def _fit_router(data, y, penalty):
    design, base, directions, ref, lo, hi = data
    shape = (design.shape[1], len(ref))

    def objective(params, clip=True):
        coef = params.reshape(shape)
        raw = ref + design @ coef
        gates = np.clip(raw, lo, hi) if clip else raw
        residual = base + (directions * gates).sum(axis=1) - y
        abs_r = np.abs(residual)
        loss = np.where(abs_r < BETA, .5 * residual ** 2 / BETA, abs_r - BETA / 2)
        slopes = np.clip(residual / BETA, -1., 1.)[:, None] * directions
        if clip:
            slopes *= (raw > lo) & (raw < hi)
        grad = (design.T @ slopes) / len(y)
        grad[1:] += 2. * penalty * coef[1:]
        return float(loss.mean() + penalty * np.sum(coef[1:] ** 2)), grad.ravel()

    zeros = np.zeros(shape)
    opts = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400, "maxls": 50}
    free = minimize(objective, zeros.ravel(), args=(False,), jac=True, method="L-BFGS-B", options=opts)
    starts = [zeros.ravel(), free.x]
    # Move each gate away from a possibly saturated host at zero slopes.
    for fraction in (.25, .75):
        interior = zeros.copy()
        interior[0] = lo + fraction * (hi - lo) - ref
        starts.append(interior.ravel())
    best, best_value = starts[0], objective(starts[0])[0]
    statuses = []
    for start in starts:
        sol = minimize(objective, start, jac=True, method="L-BFGS-B", options=opts)
        for point in (start, sol.x):
            value, grad = objective(point)
            if not np.isfinite(value) or not np.isfinite(grad).all():
                raise ArithmeticError("Nonfinite pure router fit")
            if value < best_value:
                best, best_value = point, value
        statuses.append({"status": int(sol.status), "iterations": int(sol.nit), "objective": float(sol.fun)})
    model = {"lambda": penalty, "theta": best.reshape(shape).tolist(),
             "reference": ref.tolist(), "lower": lo.tolist(), "upper": hi.tolist(),
             "certificate": {"objective": best_value, "static_objective": objective(starts[0])[0],
                             "gradient_max_abs": float(np.max(np.abs(objective(best)[1]))),
                             "starts": statuses}}
    model["train_mean_gate"] = _route(model, data)[1].mean(axis=0).tolist()
    return model


def fit_readout(train_table, ds):
    """Select each router's L2 penalty on held source videos and refit on all OOF rows."""
    if ds not in protocol.DATASETS:
        raise ValueError("Unknown dataset")
    table = _prepare(train_table)
    ids = legacy.checked_ids(table["ids"])
    folds = np.asarray(table["fold"])
    if (folds.shape != ids.shape or set(folds) != set(range(5)) or len(table["G"]) != len(ids)
            or column(table, "z").shape != ids.shape):
        raise ValueError("Expected the five aligned train-OOF folds")
    if any(len(np.unique(folds[ix])) != 1 for ix in legacy._video_indices(ids)):
        raise ValueError("A source video spans readout folds")
    fields = ("T", "T1", "G", "z", "logits_T", "logits_G", "probabilities", "presence", "quality")
    cv = {name: np.zeros((5, len(LAMBDAS))) for name in ROUTERS}
    fold_sizes = [int(np.sum(folds == k)) for k in range(5)]
    for k in range(5):
        fit, held = ({f: np.asarray(table[f])[mask] for f in fields} for mask in (folds != k, folds == k))
        stats, static = _preprocess(fit)
        xfit, xheld = (_standardize(t, stats) for t in (fit, held))
        for name in ROUTERS:
            data_fit, data_held = _inputs(name, fit, xfit, static), _inputs(name, held, xheld, static)
            for j, lam in enumerate(LAMBDAS):
                model = _fit_router(data_fit, fit["z"], lam)
                pred, _ = _route(model, data_held)
                cv[name][k, j] = evaluation.prepare_errors(ds, held["z"], pred).mean()
    stats, models = _preprocess(table)
    x = _standardize(table, stats)
    tuning = {}
    for name, folds_mae in cv.items():
        scores = np.average(folds_mae, weights=fold_sizes, axis=0)
        index = min(range(len(LAMBDAS)), key=lambda i: (scores[i], -LAMBDAS[i]))
        models[name] = _fit_router(_inputs(name, table, x, models), column(table, "z"), LAMBDAS[index])
        tuning[name] = {"held_normalized_mae": scores.tolist(), "by_fold_mae": folds_mae.tolist(),
                        "selected_lambda": LAMBDAS[index]}
    return {"dataset": ds, "source": "grouped_train_oof", "n_oof": len(ids),
            "preprocessing": stats, "models": models, "cv": tuning, "lambda_grid": list(LAMBDAS),
            "cv_fold_sizes": fold_sizes, "cv_held_id_hashes":
                [protocol.fingerprint(sorted(ids[folds == k].tolist())) for k in range(5)]}


def predict(fits, name, table):
    """Predict without labels. Return normalized scores [N] and gate columns [N, K]."""
    if name in ("T", "G"):
        p = column(table, name)
        return p, np.full((len(p), 1), float(name == "T"))
    table = _prepare(table)
    if name in STATIC:
        pred, gate = legacy.s2.predict(fits["models"][name], table)
        return pred, gate[:, None]
    if name not in ROUTERS:
        raise ValueError(f"Unknown pure readout {name}")
    x = _standardize(table, fits["preprocessing"])
    data = _inputs(name, table, x, fits["models"])
    return _route(fits["models"][name], data)


def _valid_rows(fits, table, ds):
    ids = legacy.checked_ids(table["ids"])
    table = _prepare(table)
    z = column(table, "z")
    if z.shape != ids.shape or len(table["G"]) != len(ids) or (np.abs(z) > 1.000001).any():
        raise ValueError("Misaligned validation rows or labels outside normalized range")
    rows = {"ids": ids, "z": z, "presence": np.asarray(table["presence"])}
    plan = evaluation.gate_permutations(ids, rows["presence"], ds, "valid")
    rows["gate_donors"] = plan
    for name in METHODS:
        if name not in ROUTERS:
            rows[name] = predict(fits, name, table)[0]
    x = _standardize(table, fits["preprocessing"])
    for name in ROUTERS:
        data = _inputs(name, table, x, fits["models"])
        model = fits["models"][name]
        rows[name], gates = _route(model, data)
        rows[name + "_gate"] = gates
        # Both DG gate values follow the same donor. Directions, affine terms and
        # the recipient's original missingness stay fixed for each comparison.
        rows[name + "_mean"] = _apply(data, np.asarray(model["train_mean_gate"]))
        rows[name + "_shuffle"] = _apply(data, gates[plan])
    w = fits["models"]["U_four"]["w"]
    shift = rows["U_four"] - (rows["G"] + w * (rows["T"] - rows["G"]))
    for tag, offset in (("raw", 0.), ("translated", shift)):
        t, g = rows["T"] + offset, rows["G"] + offset
        et, eg = evaluation.prepare_errors(ds, z, t), evaluation.prepare_errors(ds, z, g)
        rows[f"{tag}_endpoint_oracle"] = np.where(et < eg, t, g)
        rows[f"{tag}_segment_oracle"] = np.clip(z, np.minimum(t, g), np.maximum(t, g))
    return rows


def _average_scores(results):
    return {"native_mae": float(np.mean([m["native_mae"] for m in results])),
            "normalized_mae": float(np.mean([m["normalized_mae"] for m in results])),
            "native_metrics": analysis._mean([m["native_metrics"] for m in results])}


def _summary(fits, ds, by_seed, mask):
    first = by_seed[str(protocol.SEEDS[0])]
    ids = first["ids"][mask]
    if not len(ids):
        return {"n": 0, "videos": 0, "methods": {}, "per_seed": {}, "comparisons": {}, "geometry": {}}

    per_seed, errors = {}, {}
    oracle_names = tuple(f"{space}_{kind}_oracle" for space in ("raw", "translated")
                         for kind in ("endpoint", "segment"))
    control_names = tuple(name + "_" + tag for name in ROUTERS for tag in ("mean", "shuffle"))
    for seed in protocol.SEEDS:
        rows = by_seed[str(seed)]
        z = rows["z"][mask]
        methods, geometry, gate_summary = {}, {}, {}
        for name in (*METHODS, *control_names, *oracle_names):
            # Average the independently scored shuffle repetitions, never the predictions.
            reps = np.atleast_2d(rows[name])[..., mask]
            m = _average_scores([evaluation.scores(ds, z, p) for p in reps])
            errors.setdefault(name, []).append(evaluation.prepare_errors(ds, z, reps).mean(axis=0))
            if name in oracle_names:
                geometry[name + "_normalized_mae"] = m["normalized_mae"]
                geometry[name + "_native_mae"] = m["native_mae"]
            else:
                methods[name] = m
        rt, rg = (rows[name][mask] - z for name in ("T", "G"))
        geom_corr = np.corrcoef(rt, rg)[0, 1] if len(z) >= 2 and np.ptp(rt) and np.ptp(rg) else None
        geometry["residual_correlation"] = None if geom_corr is None else float(geom_corr)
        geometry["mean_abs_disagreement"] = float(np.mean(np.abs(rt - rg)))
        for name in ROUTERS:
            gate_summary[name] = {}
            model = fits["models"][name]
            for j, gate in enumerate(rows[name + "_gate"][mask].T):
                gate_summary[name]["TG" if j == 0 else "V"] = {
                    "mean": float(gate.mean()), "std": float(gate.std()),
                    "quantiles": np.quantile(gate, [0., .25, .5, .75, 1.]).tolist(),
                    "fraction_lower": float(np.mean(gate == model["lower"][j])),
                    "fraction_upper": float(np.mean(gate == model["upper"][j]))}
        per_seed[str(seed)] = {"methods": methods, "geometry": geometry, "gate_summary": gate_summary}

    errors = {name: np.stack(rows) for name, rows in errors.items()}
    comparisons = {f"{name} over {ctrl}": errors[ctrl] - errors[name] for name in ROUTERS
                   for ctrl in (*STATIC, name + "_mean", name + "_shuffle")}
    comparisons.update({f"{oracle} over {static}": errors[static] - errors[oracle]
                        for oracle in oracle_names for static in STATIC})
    methods = {}
    for name in (*METHODS, *control_names):
        across_seeds = [r["methods"][name] for r in per_seed.values()]
        methods[name] = dict(_average_scores(across_seeds),
                             seed_sd_native_mae=float(np.std([m["native_mae"] for m in across_seeds], ddof=1)))
    return {"n": len(ids), "videos": len(legacy._video_indices(ids)), "methods": methods, "per_seed": per_seed,
            "geometry": analysis._mean([r["geometry"] for r in per_seed.values()]),
            "comparisons": analysis.paired(ids, comparisons)}


def evaluate_pure_valid(fits, valid_tables, ds, *, conflict=None):
    """Return per-seed arrays and JSON-safe paired metrics on the supplied official-valid rows."""
    if ds != fits["dataset"] or ds not in protocol.DATASETS:
        raise ValueError("Readout and evaluation datasets differ")
    tables = tuple(valid_tables)
    if len(tables) != len(protocol.SEEDS):
        raise ValueError("Supply three validation tables in protocol.SEEDS order")
    rows = {}
    for seed, table in zip(protocol.SEEDS, tables, strict=True):
        output = _valid_rows(fits, table, ds)
        if rows and any(not np.array_equal(rows[str(protocol.SEEDS[0])][k], output[k])
                        for k in ("ids", "presence", "z")):
            raise ValueError("The three seeds must have identical validation row order, labels and presence")
        rows[str(seed)] = output
    n = len(rows[str(protocol.SEEDS[0])]["ids"])
    full = np.ones(n, dtype=bool)
    report = _summary(fits, ds, rows, full)
    report["conflict"] = None
    if conflict is not None:
        mask = np.asarray(conflict)
        if ds not in ("sims", "simsv2") or mask.shape != (n,) or not np.isin(mask, (0, 1)).all():
            raise ValueError("Expected an aligned official SIMS validation conflict mask")
        report["conflict"] = _summary(fits, ds, rows, mask.astype(bool))
    report.update(dataset=ds, split="valid", prediction_units="normalized",
                  seeds=list(protocol.SEEDS), bootstrap_draws=5000, shuffle_repetitions=evaluation.REPEATS)
    return rows, report
