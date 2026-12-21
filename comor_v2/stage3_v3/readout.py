"""Pure four-coalition reporters and relative-error gates trained on grouped train OOF rows."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax, xlogy

from ..stage3 import analysis, evaluation, protocol
from ..stage3.readout import checked_ids, fit_temperature, hl_targets
from . import ROLES


ROUTERS = ("R_C", "R_U", "R_CU")
STATIC = "Static_Simplex"
MEAN = "R_CU_mean"
SHUFFLE = "R_CU_shuffle"
ORACLES = ("Oracle_2_hard", "Oracle_2_segment", "Oracle_4_hard", "Oracle_4_segment")
LIVE = (*ROLES, STATIC, *ROUTERS, MEAN)
LAMBDAS = (.03, .1, .3, 1., 3.)
ALPHAS = (0., .25, .5, 1.)
RISK_TEMPERATURE = .05
PAIRS = tuple(combinations(range(4), 2))
PAIR_NAMES = tuple(ROLES[a] + "_" + ROLES[b] for a, b in PAIRS)
C_FEATURES = (*("W1_half_" + p for p in PAIR_NAMES), *("opposite_" + p for p in PAIR_NAMES),
              "TA_minus_T", "TV_minus_T", "TAV_minus_TA_minus_TV_plus_T")
U_FEATURES = (*("entropy_" + r for r in ROLES), *("ambiguity_" + r for r in ROLES))
COMMON = ("present_A", "present_V", "quality_A", "quality_V")
FEATURES = C_FEATURES + U_FEATURES + COMMON
FEATURE_COLUMNS = {name: [FEATURES.index(f) for f in names + COMMON]
                   for name, names in zip(ROUTERS, (C_FEATURES, U_FEATURES, C_FEATURES + U_FEATURES))}
CONTINUOUS = np.array([not f.startswith(("opposite_", "present_")) for f in FEATURES])
ANCHORS = np.linspace(-1., 1., 31)
EDGES = np.r_[-1., .5 * (ANCHORS[:-1] + ANCHORS[1:]), 1.]


@dataclass
class _Rows:
    raw: np.ndarray
    logits: np.ndarray
    presence: np.ndarray
    quality: np.ndarray
    code: np.ndarray
    canonical: np.ndarray
    feasible: np.ndarray

    def take(self, index):
        return _Rows(**{k: v[index] for k, v in vars(self).items()})


def _rows(table, ds):
    if ds not in protocol.DATASETS:
        raise ValueError("Unknown dataset")
    presence = np.asarray(table["presence"])
    if presence.ndim != 2 or presence.shape[1] != 2 or not len(presence) or not np.isin(presence, (0, 1)).all():
        raise ValueError("Expected nonempty binary audio/vision presence [N,2]")
    presence = presence.astype(bool)
    n = len(presence)
    code = presence[:, 0].astype(int) + 2 * presence[:, 1]
    canonical = code[:, None] & np.arange(4)
    feasible = canonical == np.arange(4)
    quality = np.asarray(table["quality"], dtype=np.float64)
    if quality.shape != (n, 2):
        raise ValueError("Expected audio/vision quality [N,2]")
    quality = np.where(presence, quality, 0.)
    if not np.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError("Present quality must be finite and within [0,1]")
    raw = np.stack([np.asarray(table[k], dtype=np.float64) for k in ROLES], axis=1)
    logits = np.stack([np.asarray(table["logits_" + k], dtype=np.float64) for k in ROLES], axis=1)
    if raw.shape != (n, 4) or logits.shape != (n, 4, 31):
        raise ValueError("Expected four [N] scalar predictions and four [N,31] histograms")
    index = np.arange(n)[:, None]
    raw, logits = raw[index, canonical], logits[index, canonical]
    if not np.isfinite(raw).all() or not np.isfinite(logits).all():
        raise ValueError("Nonfinite feasible endpoint")
    if ds in ("sims", "simsv2"):
        raw = raw.clip(-1., 1.)
    return _Rows(raw, logits, presence, quality, code, canonical, feasible)


def _labels(table, n):
    z = np.asarray(table["z"], dtype=np.float64)
    if z.shape != (n,) or not np.isfinite(z).all() or (np.abs(z) > 1.000001).any():
        raise ValueError("Expected normalized multimodal labels [N] in [-1,1]")
    return z


def _groups(ids):
    parts = [s.partition("$_$") for s in ids]
    if any(not video or not separator or not clip for video, separator, clip in parts):
        raise ValueError("Each ID must contain its source video and clip")
    return np.unique([video for video, _, _ in parts], return_inverse=True)[1]


def _posteriors(rows, temperatures):
    p = softmax(rows.logits / np.asarray(temperatures)[None, :, None], axis=2)
    # Sharing raw logits is insufficient for a missing alias if its temperature differs.
    p = p[np.arange(len(p))[:, None], rows.canonical]
    cumulative = p.cumsum(axis=2)
    median_bin = (cumulative < .5).sum(axis=2).clip(max=30)
    pos = median_bin[..., None]
    mass = np.take_along_axis(p, pos, axis=2)[..., 0]
    high = np.take_along_axis(cumulative, pos, axis=2)[..., 0]
    fraction = (1. - (high - .5) / mass).clip(0., 1.)
    medians = EDGES[median_bin] + fraction * (EDGES[median_bin + 1] - EDGES[median_bin])
    return p, medians


def _fit_kappa(raw, medians, z, feasible):
    # Absolute-error minimization on this segment is a one-dimensional weighted median.
    shift = medians - raw
    use = feasible & (shift != 0.)
    if not use.any():
        return 0.
    with np.errstate(over="ignore", divide="ignore"):
        points = ((z[:, None] - raw)[use] / shift[use]).clip(0., 1.)
    weights = abs(shift[use])
    order = np.argsort(points, kind="stable")
    running = np.cumsum(weights[order])
    half = .5 * running[-1]
    # For a flat minimum take its left endpoint, nearest to the raw scalar.
    at = np.searchsorted(running, half - 8 * np.spacing(half), side="left")
    return float(points[order[at]])


def _features(rows, reports, p):
    cdf = p.cumsum(axis=2)[..., :-1]
    available = rows.feasible
    valid_pairs = [available[:, a] & available[:, b] for a, b in PAIRS]
    w1 = [np.abs(cdf[:, a] - cdf[:, b]).mean(axis=1) for a, b in PAIRS]
    opposite = [reports[:, a] * reports[:, b] < 0 for a, b in PAIRS]
    t, ta, tv, tav = reports.T
    delta = [ta - t, tv - t, tav - ta - tv + t]
    entropy = -xlogy(p, p).sum(axis=2) / np.log(31.)
    ambiguity = 2. * np.minimum(p[:, :, :15].sum(axis=2), p[:, :, 16:].sum(axis=2))
    values = np.column_stack((*w1, *opposite, *delta, entropy, ambiguity, rows.presence, rows.quality))
    eligible = np.column_stack((*valid_pairs, *valid_pairs, available[:, 1:], available, available,
                                np.ones_like(rows.presence), rows.presence))
    return values, eligible


def _feature_scale(values, eligible):
    count = np.maximum(eligible.sum(axis=0), 1)
    center = np.where(eligible, values, 0.).sum(axis=0) / count
    std = np.sqrt(np.where(eligible, (values - center) ** 2, 0.).sum(axis=0) / count)
    return dict(center=np.where(CONTINUOUS, center, 0.).tolist(),
                std=np.where(CONTINUOUS & (std > 1e-10), std, 1.).tolist())


def _standardize(values, eligible, scale):
    return np.where(eligible, (values - scale["center"]) / scale["std"], 0.)


def _simplex(scores, z):
    """Solve the MAE LP in its box-constrained dual, with one row per coalition."""
    n, m = scores.shape
    uniform = np.full(m, 1. / m)
    if m == 1:
        return uniform
    directions = scores - z[:, None]
    # max_s min_j sum_i s_i (score_ij - z_i), s_i in [-1,1].
    # The dual multipliers of the m inequalities are the optimal simplex weights.
    sol = linprog(np.r_[np.zeros(n), -1.], A_ub=np.column_stack((-directions.T, np.ones(m))),
                  b_ub=np.zeros(m), bounds=[(-1., 1.)] * n + [(None, None)], method="highs")
    if not sol.success:
        raise ArithmeticError("Static-simplex MAE optimization failed: " + sol.message)
    weights = (-sol.ineqlin.marginals).clip(min=0.)
    weights /= weights.sum()
    optimum = -sol.fun / n
    if not np.isclose(np.abs(scores @ weights - z).mean(), optimum, rtol=1e-7, atol=1e-8):
        raise ArithmeticError("Static-simplex primal and dual MAEs disagree")
    if np.abs(scores @ uniform - z).mean() <= optimum + 1e-12:
        return uniform
    return weights


def _uniform_strata():
    feasible = (np.arange(4)[:, None] & np.arange(4)) == np.arange(4)
    return feasible / feasible.sum(axis=1, keepdims=True)


def _fit_preprocessing(rows, z):
    targets = hl_targets(z)
    temperatures = []
    for j in range(4):
        keep = rows.feasible[:, j]
        temp = fit_temperature(rows.logits[keep, j], targets[keep])["temperature"] if keep.any() else 1.
        temperatures.append(float(temp))
    p, medians = _posteriors(rows, temperatures)
    kappa = _fit_kappa(rows.raw, medians, z, rows.feasible)
    reports = (1. - kappa) * rows.raw + kappa * medians
    values, eligible = _features(rows, reports, p)
    scale = _feature_scale(values, eligible)
    static = _uniform_strata()
    for c in np.unique(rows.code):
        keep = rows.code == c
        active = static[c] > 0.
        static[c, active] = _simplex(reports[keep][:, active], z[keep])
    context = dict(temperatures=temperatures, kappa=kappa, feature_scale=scale, static_simplex=static.tolist())
    return context, reports, _standardize(values, eligible, scale)


def _transform(rows, context):
    p, medians = _posteriors(rows, context["temperatures"])
    kappa = context["kappa"]
    reports = (1. - kappa) * rows.raw + kappa * medians
    values, eligible = _features(rows, reports, p)
    return reports, _standardize(values, eligible, context["feature_scale"])


def _risk_fit(x, reports, z, feasible, penalty):
    """Unpenalized intercept, ridge slopes, normalized per feasible target row."""
    errors = np.abs(reports - z[:, None])
    coefficients = np.zeros((x.shape[1] + 1, 3))
    for j in range(1, 4):
        keep = feasible[:, j]
        if not keep.any():
            continue
        design = x[keep]
        target = errors[keep, j] - errors[keep, 0]
        center = design.mean(axis=0)
        centered = design - center
        target_mean = target.mean()
        system = centered.T @ centered + (len(design) * penalty) * np.eye(design.shape[1])
        beta = np.linalg.solve(system, centered.T @ (target - target_mean))
        coefficients[1:, j - 1] = beta
        coefficients[0, j - 1] = target_mean - center @ beta
    return coefficients


def _risk_weights(x, feasible, coefficients):
    b = np.asarray(coefficients)
    risk = np.column_stack((np.zeros(len(x)), x @ b[1:] + b[0]))
    return softmax(np.where(feasible, -risk / RISK_TEMPERATURE, -np.inf), axis=1)


def _mix(static, risk_weights, alpha):
    return (1. - alpha) * static + alpha * risk_weights


def _cluster_se(losses, groups):
    n = len(groups)
    sums = np.bincount(groups, weights=losses - losses.mean())
    return float(np.sqrt((len(sums) / (len(sums) - 1.)) * (sums @ sums)) / n)


def _tune(losses, groups):
    means = losses.mean(axis=0)
    best = np.unravel_index(np.argmin(means), means.shape)
    se = _cluster_se(losses[:, best[0], best[1]], groups)
    lower_risk = means[best] + se + 1e-14
    eligible = zip(*np.nonzero(means <= lower_risk))
    i, j = min(eligible, key=lambda pair: (ALPHAS[pair[1]], -LAMBDAS[pair[0]]))
    return i, j, dict(native_mae=means.tolist(), best_native_mae=float(means[best]),
                      best_source_video_se=se, selected_lambda=LAMBDAS[i], selected_alpha=ALPHAS[j])


def fit_readout(table, ds):
    """Fit on one grouped train-OOF table and return a JSON-serializable dict.

    Required fields are unique string ids, normalized M labels z, source-grouped fold
    (0..4), four scalar columns T/TA/TV/TAV [N], logits_<role> [N,31], and
    presence/quality [N,2] in audio/vision order. Each CV candidate is scored on
    rows held from its calibration, standardization, static mixture and risk fit.
    """
    rows = _rows(table, ds)
    n = len(rows.raw)
    z = _labels(table, n)
    ids = checked_ids(table["ids"])
    folds = np.asarray(table["fold"])
    if len(ids) != n or folds.shape != (n,) or folds.dtype.kind not in "iu" or set(folds) != set(range(5)):
        raise ValueError("Expected one grouped 0..4 outer fold per train-OOF ID")
    groups = _groups(ids)
    if len(np.unique(np.column_stack((groups, folds)), axis=0)) != len(np.unique(groups)):
        raise ValueError("A source video crosses train-OOF folds")
    scale = evaluation.scale_for(ds)
    losses = {name: np.empty((n, len(LAMBDAS), len(ALPHAS))) for name in ROUTERS}
    held_static = np.empty((n, 4))
    held_cu_risk = np.empty((n, len(LAMBDAS), 4))
    for k in range(5):
        held = folds == k
        train_rows, held_rows = rows.take(~held), rows.take(held)
        ctx, train_scores, train_x = _fit_preprocessing(train_rows, z[~held])
        held_scores, held_x = _transform(held_rows, ctx)
        static = np.asarray(ctx["static_simplex"])[held_rows.code]
        held_static[held] = static
        for name in ROUTERS:
            cols = FEATURE_COLUMNS[name]
            x, hx = train_x[:, cols], held_x[:, cols]
            for i, penalty in enumerate(LAMBDAS):
                coef = _risk_fit(x, train_scores, z[~held], train_rows.feasible, penalty)
                risk = _risk_weights(hx, held_rows.feasible, coef)
                if name == "R_CU":
                    held_cu_risk[held, i] = risk
                for j, alpha in enumerate(ALPHAS):
                    pred = (_mix(static, risk, alpha) * held_scores).sum(axis=1)
                    losses[name][held, i, j] = scale * np.abs(pred - z[held])
    ctx, scores, x = _fit_preprocessing(rows, z)
    routers, cv = {}, {}
    for name in ROUTERS:
        i, j, cv[name] = _tune(losses[name], groups)
        cols = FEATURE_COLUMNS[name]
        coef = _risk_fit(x[:, cols], scores, z, rows.feasible, LAMBDAS[i])
        routers[name] = dict(coefficients=coef.tolist(), ridge_lambda=LAMBDAS[i], alpha=ALPHAS[j])
        if name == "R_CU":
            # OnePass deploys the static simplex. Keep the CV choice in cv.
            routers[name]["alpha"] = 0.0
            cu_weights = held_static
    stratum_mean = _uniform_strata()
    for c in np.unique(rows.code):
        stratum_mean[c] = cu_weights[rows.code == c].mean(axis=0)
    return dict(dataset=ds, roles=list(ROLES), feature_names=list(FEATURES),
                router_features={k: [FEATURES[i] for i in v] for k, v in FEATURE_COLUMNS.items()},
                fit_source="grouped_train_oof", n_oof=n, n_videos=int(groups.max()) + 1,
                fold_sizes=np.bincount(folds, minlength=5).tolist(), ridge_grid=list(LAMBDAS),
                alpha_grid=list(ALPHAS), risk_temperature=RISK_TEMPERATURE,
                preprocessing=ctx, routers=routers, cv=cv, mean_cu_weights=stratum_mean.tolist())


def predict_readout(fit, table, method=None):
    """Return (normalized predictions [N], weights [N,4]), each a dict keyed by method.

    Input uses T/TA/TV/TAV and logits_<role>, presence, quality as in fit_readout.
    IDs, folds and labels are unnecessary. Set method="R_CU" for its live path alone.
    Columns of every weight matrix are T, TA, TV, TAV, in that order.
    """
    rows = _rows(table, fit["dataset"])
    ctx = fit["preprocessing"]
    reports, x = _transform(rows, ctx)
    static = np.asarray(ctx["static_simplex"])[rows.code]
    predictions, weights = {}, {}
    for name in LIVE if method is None else (method,):
        if name in ROLES:
            w = np.eye(4)[rows.canonical[:, ROLES.index(name)]]
        elif name == STATIC:
            w = static
        elif name == MEAN:
            w = np.asarray(fit["mean_cu_weights"])[rows.code]
        elif name in ROUTERS:
            router = fit["routers"][name]
            risk = _risk_weights(x[:, FEATURE_COLUMNS[name]], rows.feasible, router["coefficients"])
            w = _mix(static, risk, router["alpha"])
        else:
            raise ValueError("Unknown label-free method " + str(name))
        weights[name] = w
        predictions[name] = (w * reports).sum(axis=1)
    return predictions, weights


def _valid_rows(fit, table, ds):
    pred, weights = predict_readout(fit, table)
    ids = checked_ids(table["ids"])
    z = _labels(table, len(ids))
    presence = np.asarray(table["presence"], dtype=bool)
    if len(pred["T"]) != len(ids):
        raise ValueError("Validation IDs and endpoint rows differ")
    scores = np.column_stack([pred[r] for r in ROLES])
    donors = evaluation.gate_permutations(ids, presence, ds, "valid")
    pred[SHUFFLE] = (weights["R_CU"][donors] * scores[None, :, :]).sum(axis=2)
    for size, candidates in ((2, scores[:, [0, 3]]), (4, scores)):
        closest = np.argmin(np.abs(candidates - z[:, None]), axis=1)
        pred[f"Oracle_{size}_hard"] = candidates[np.arange(len(z)), closest]
        pred[f"Oracle_{size}_segment"] = np.clip(z, candidates.min(axis=1), candidates.max(axis=1))
    return dict(ids=ids, z=z, presence=presence, gate_donors=donors, **pred,
                **{k + "_weights": weights[k] for k in (STATIC, *ROUTERS, MEAN)})


def evaluate_valid(fit, valid_tables, ds):
    """Return (rows_by_seed, report) for the three official validation deployments.

    Tables follow fit_readout's schema without fold. Supply them in 1111/2222/3333
    order, or keyed by seed. rows_by_seed[str(seed)] is NPZ-ready and retains all
    20 shuffle predictions [20,N], donor indices and gate weights. The report exposes
    methods[name]['native_mae'] and comparisons['R_CU over Static_Simplex'] in native
    units. Positive paired differences indicate lower error for the first method.
    """
    if ds != fit["dataset"]:
        raise ValueError("Readout and validation datasets differ")
    seeds = protocol.SEEDS
    if isinstance(valid_tables, dict):
        valid_tables = [valid_tables[s] if s in valid_tables else valid_tables[str(s)] for s in seeds]
    tables = tuple(valid_tables)
    if len(tables) != len(seeds):
        raise ValueError("Supply one validation table for each deployment seed")
    rows = {str(s): _valid_rows(fit, t, ds) for s, t in zip(seeds, tables)}
    first = rows[str(seeds[0])]
    for r in rows.values():
        if any(not np.array_equal(first[k], r[k]) for k in ("ids", "z", "presence")):
            raise ValueError("Deployment seeds must use identical validation IDs, labels and presence")
    scale = evaluation.scale_for(ds)
    names = (*LIVE, SHUFFLE, *ORACLES)
    errors, methods = {}, {}
    for k in names:
        seed_errs, seed_metrics = [], []
        for r in rows.values():
            reps = np.atleast_2d(r[k])
            seed_errs.append(scale * evaluation.prepare_errors(ds, r["z"], reps).mean(axis=0))
            scored = [evaluation.scores(ds, r["z"], p) for p in reps]
            seed_metrics.append(analysis._mean([m["native_metrics"] for m in scored]))
        e = np.stack(seed_errs)
        errors[k] = e
        by_seed = [float(row.mean()) for row in e]
        methods[k] = dict(
            native_mae=float(e.mean()),
            normalized_mae=float(e.mean() / scale),
            seed_sd_native_mae=float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0.0,
            native_metrics=analysis._mean(seed_metrics),
            by_seed_native_mae={str(s): v for s, v in zip(seeds, by_seed)},
        )
    contrasts = {f"{name} over {control}": errors[control] - errors[name]
                 for name in ROUTERS for control in (STATIC, *ROLES)}
    contrasts.update({f"R_CU over {k}": errors[k] - errors["R_CU"] for k in ("R_C", "R_U", MEAN, SHUFFLE)})
    contrasts.update({f"{k} over {ref}": errors[ref] - errors[k] for k in ORACLES for ref in (STATIC, "R_CU")})
    contrasts["Oracle_4_hard over Oracle_2_hard"] = errors["Oracle_2_hard"] - errors["Oracle_4_hard"]
    contrasts["Oracle_4_segment over Oracle_2_segment"] = errors["Oracle_2_segment"] - errors["Oracle_4_segment"]
    report = dict(dataset=ds, split="valid", seeds=list(seeds), n=len(first["ids"]),
                  videos=int(_groups(first["ids"]).max()) + 1, bootstrap_draws=5000,
                  shuffle_repetitions=len(first["gate_donors"]), prediction_units="normalized",
                  comparison_units="native", methods=methods, comparisons=analysis.paired(first["ids"], contrasts))
    return rows, report
