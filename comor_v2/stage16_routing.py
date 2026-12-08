"""Bounded, fold-fitted Round 7 gates with held-out prediction and optimality diagnostics."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from .stage16_features import (column, features, fit_stats, legacy_probe_mean,
                               safety_floor, segment, visual_residual)

_DYNAMIC = ("S_static", "E_score", "P_pred", "P_cap", "C_pred")
_CONTROLS = ("T", "G", "G_affine", "G_plus_V_round6", "G_plus_AV")
_REG = .005
_BETA = .1


def variants(family):
    if family == "dual_7b":
        return ("T", "G", *_DYNAMIC)
    if family == "text_pair":
        return ("Text_only", *_DYNAMIC)
    if family == "single_7b":
        return ("G", "G_affine", "G_plus_V_round6", "G_plus_AV", *_DYNAMIC)
    raise ValueError(f"Unknown family {family}")


def _median_gate(start, delta, target, offset, lower=0., upper=1.):
    active = delta != 0.
    if not active.any():
        return (lower+upper)/2
    vals = (target[active]-start[active])/delta[active] - offset[active]
    weights = np.abs(delta[active])
    order = vals.argsort(kind="stable")
    vals, weights = vals[order], weights[order]
    cum = weights.cumsum(dtype=np.longdouble)
    half = cum[-1]/2
    # Lower/upper optima coincide unless exactly half of the mass is on either side.
    i, j = np.searchsorted(cum, half, side="left"), np.searchsorted(cum, half, side="right")
    return float((np.clip(vals[i], lower, upper) + np.clip(vals[j], lower, upper))/2)


def _dual_lp(start, delta, y, x):
    n, k = x.shape
    design = np.column_stack([delta, delta[:,None]*x])
    if not k:
        b = _median_gate(start, delta, y, np.zeros(n))
        mae = float(np.abs(start+b*delta-y).mean())
        return b, np.zeros(0), {"solver":"weighted_median", "objective":mae, "gap":0.}
    # Variables b, theta, |theta| epigraph t, |residual| epigraph e.
    pad = sparse.csr_matrix((n,k))
    id_n = sparse.eye(n, format="csr")
    small = np.zeros((2*k+2, 1+2*k))
    idx = np.arange(k)
    small[idx, 1+idx] = 1
    small[k+idx, 1+idx] = -1
    small[idx, 1+k+idx] = small[k+idx, 1+k+idx] = -1
    small[-2, 0], small[-1, 0] = -1, 1
    small[-2:, 1+k:] = 1
    a_ub = sparse.vstack([sparse.hstack([design,pad,-id_n]), sparse.hstack([-design,pad,-id_n]),
                          sparse.hstack([small,sparse.csr_matrix((len(small),n))])],format="csr")
    rhs = np.r_[y-start,start-y,np.zeros(2*k+1),1.]
    objective = np.r_[np.zeros(1+2*k),np.full(n,1./n)]
    bounds = [(0,1)] + [(None,None)]*k + [(0,None)]*(n+k)
    options = {"primal_feasibility_tolerance":1e-10, "dual_feasibility_tolerance":1e-10,
               "ipm_optimality_tolerance":1e-10}
    def solve(cost, matrix, limit):
        # The tightly constrained tie-break face can be degenerate for dual simplex.
        # Use the interior-point algorithm first, with HiGHS crossover for a basic solution.
        for method in ("highs-ipm", "highs-ds"):
            result = linprog(cost, A_ub=matrix, b_ub=limit, bounds=bounds,
                             method=method, options=options)
            if result.success:
                return result
        raise ArithmeticError(f"Bounded MAE LP failed: {result.message}")

    primary = solve(objective, a_ub, rhs)
    tie = np.r_[np.zeros(1+k),np.ones(k),np.zeros(n)]
    secondary = solve(tie, sparse.vstack([a_ub,sparse.csr_matrix(objective)]),
                      np.r_[rhs,primary.fun+1e-9])
    theta = secondary.x[1:1+k]
    l1 = float(np.abs(theta).sum())
    if l1 > .5 + 1e-8:
        raise ArithmeticError("Infeasible secondary gate")
    if l1 > .5:
        theta = theta * (.5/l1)
        l1 = .5
    offset = x @ theta
    b = _median_gate(start, delta, y, offset, l1, 1.-l1)
    obj = float(np.abs(start+delta*(b+offset)-y).mean())
    gap = obj-primary.fun
    if gap > 2e-9 or gap < -1e-9:
        raise ArithmeticError(f"MAE LP certificate gap {gap}")
    return b, theta, {"solver":"highs_two_stage", "objective":obj, "primary_mae":float(primary.fun),
                      "l1_tiebreak":l1, "mae_slack":1e-9, "gap":float(max(0.,gap))}


def _huber(t):
    mag = np.abs(t)
    return np.where(mag <= _BETA, .5*t*t/_BETA, mag-.5*_BETA)


def _dual_residual(res):
    # Enforce intercept stationarity in the Huber dual: q lies in [-1,1] and mean(q)=0.
    raw = np.clip(res/_BETA, -1, 1)
    lo, hi = -2., 2.
    for _ in range(54):
        mid = (lo+hi)*.5
        if np.clip(raw-mid, -1, 1).sum() > 0:
            lo = mid
        else:
            hi = mid
    return np.clip(raw-(lo+hi)*.5, -1, 1)


def _smooth_fit(y, offset, slopes, r=None, x=None):
    """Convex SmoothL1 fit; report a feasible Huber-dual lower bound for the returned optimum."""
    gated = r is not None
    n, ns = slopes.shape
    k = x.shape[1] if gated else 0
    # b0, affine slopes (first adjusts G), optional b, theta+, theta-.
    dim = 1+ns
    if gated:
        design = np.column_stack([np.ones(n),slopes,2*r,2*r[:,None]*x,-2*r[:,None]*x])
        def unpack(w):
            return w[dim], w[dim+1:dim+1+k]-w[dim+1+k:]
    else:
        design = np.column_stack([np.ones(n),slopes])
    def fg(w):
        error = offset + design @ w - y
        avg = np.clip(error/_BETA, -1, 1)/n
        value, grad = _huber(error).mean(), design.T @ avg
        coeff = w[1:dim]
        value += _REG*(coeff @ coeff)
        grad[1:dim] += 2*_REG*coeff
        if gated:
            b, theta = unpack(w)
            value += _REG*((2*b-1)**2+4*(theta@theta))
            grad[dim] += 8*_REG*(b-.5)
            grad[dim+1:dim+1+k] += 8*_REG*theta
            grad[dim+1+k:] -= 8*_REG*theta
        return value, grad

    w0 = np.zeros(design.shape[1])
    w0[0] = np.median(y-offset)
    bounds, cons = None, ()
    if gated:
        w0[dim] = .5
        bounds = [(None,None)]*dim+[(0.,1.)]+[(0.,.5)]*(2*k)
        jac = np.zeros((2,len(w0)))
        jac[0,dim],jac[1,dim] = 1.,-1.
        jac[:,dim+1:] = -1.
        cons = ({"type":"ineq","fun":lambda w: np.array([0.,1.])+jac@w,"jac":lambda w:jac},)
    result = minimize(fg,w0,jac=True,method="SLSQP",bounds=bounds,constraints=cons,
                      options={"maxiter":1000,"ftol":1e-14})
    if not result.success:
        raise ArithmeticError(f"Smooth constrained fit failed: {result.message}")
    w = result.x.copy()
    b, theta = unpack(w) if gated else (.5,np.empty(0))
    violation = max(0., np.abs(theta).sum()-min(b,1-b)) if gated else 0.
    if violation > 1e-8:
        raise ArithmeticError(f"Infeasible SmoothL1 gate: {violation}")
    q = _dual_residual(offset+design@w-y)
    ds = slopes.T @ q/n
    lower = np.mean(q*(offset-y) - .5*_BETA*q*q) - ds@ds/(4*_REG)
    if gated:
        # The minimum of a linear functional over the gate polytope occurs at b=0,
        # b=1, or b=.5 and one signed theta coordinate of magnitude .5.
        qg = 2*r*q/n
        db, dt = 8*_REG*(b-.5), 8*_REG*theta
        linear_b, linear_t = qg.sum()+db, x.T@qg+dt
        min_linear = min(0.,linear_b,.5*(linear_b-np.max(np.abs(linear_t),initial=0.)))
        lower += _REG*((2*b-1)**2+4*(theta@theta))-db*b-dt@theta+min_linear
    objective = float(fg(w)[0])
    gap = objective-lower
    if not np.isfinite(gap) or gap < -1e-8 or gap > 2e-6:
        raise ArithmeticError(f"SmoothL1 primal-dual certificate failed: gap {gap}")
    cert = {"solver":"slsqp_huber_dual", "objective":objective, "dual_bound":float(lower),
            "gap":float(max(0.,gap)), "feasibility_violation":float(violation),
            "iterations":int(result.nit)}
    return float(w[0]),w[1:dim],float(b),theta,cert


def _legacy_slopes(table,variant):
    g = column(table,"G")
    slopes = [g]
    if variant == "G_plus_AV":
        slopes.append(legacy_probe_mean(table,1))
    if variant in ("G_plus_V_round6","G_plus_AV"):
        slopes.append(legacy_probe_mean(table,2))
    return np.column_stack(slopes)


def fit_family(table,family,variant,protected=False):
    if variant not in variants(family) or (protected and family != "dual_7b"):
        raise ValueError(f"Incompatible family, variant or protection: {family}/{variant}/{protected}")
    y = column(table,"z")
    fit = {"family":family,"variant":variant,"protected":bool(protected),"n_train":len(y)}
    if variant in ("T","G"):
        gate = float(variant=="G")
        fit.update(b=gate,theta=[],train_mean_gate=gate,stats={},certificate={"solver":"passthrough"})
        return fit
    if variant in _CONTROLS:
        slopes = _legacy_slopes(table,variant)
        inter, coefs, _, _, cert = _smooth_fit(y,column(table,"G"),slopes)
        fit.update(intercept=inter,coefs=coefs.tolist(),b=.5,theta=[],stats={},
                   train_mean_gate=.5,certificate=cert)
        return fit
    stats = fit_stats(table,family,variant)
    low, high = segment(table,family,stats)
    x = features(table,variant,stats,low,high)
    if family == "single_7b":
        g = column(table,"G")
        r = visual_residual(table,stats)
        inter,coefs,b,theta,cert = _smooth_fit(y,g-r,g[:,None],r,x)
        fit.update(intercept=inter, coefs=coefs.tolist())
    else:
        floor = safety_floor(low,high) if protected else 0.
        delta = (1-floor)*(high-low)
        start = low+floor*(high-low)
        b,theta,cert = _dual_lp(start,delta,y,x)
    fit.update(stats=stats,b=float(b),theta=theta.tolist(),certificate=cert,
               train_mean_gate=float(np.mean(b+x@theta)))
    return fit


def predict(fit,table,gate_override=None):
    """Return normalized scores and free gates. Overrides retain the recipient's safety floor."""
    family, variant = fit["family"],fit["variant"]
    if variant in ("T", "G"):
        score = column(table,"T1" if variant=="T" else "G").copy()
        return score,np.full(len(score),fit["b"])
    if variant in _CONTROLS:
        score = column(table,"G")+fit["intercept"]+_legacy_slopes(table,variant)@fit["coefs"]
        return score,np.full(len(score),fit["b"])
    low,high = segment(table,family,fit["stats"])
    if gate_override is None:
        x = features(table,variant,fit["stats"],low,high)
        gate = fit["b"]+x@np.asarray(fit["theta"])
    else:
        gate = np.broadcast_to(np.asarray(gate_override,dtype=np.float64),low.shape)
    if not np.isfinite(gate).all() or ((gate < -1e-8) | (gate > 1+1e-8)).any():
        raise ValueError("Gate outside [0,1]")
    gate = np.clip(gate,0.,1.)
    if family == "single_7b":
        g = column(table,"G")
        scores = fit["intercept"]+(1+fit["coefs"][0])*g+(2*gate-1)*visual_residual(table,fit["stats"])
    else:
        floor = safety_floor(low,high) if fit["protected"] else 0.
        scores = low+(floor+(1.-floor)*gate)*(high-low)
        if fit["protected"]:
            scores = np.where(high == 0., 0., scores)
    return scores,gate
