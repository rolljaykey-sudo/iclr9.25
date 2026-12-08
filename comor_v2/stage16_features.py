"""Bounded Round 7 routing coordinates and fold-local moment fitting (all scores normalized)."""
import numpy as np

PAIR = ("P_pred", "P_cap", "C_pred")


def column(table, key):
    x = np.asarray(table[key], dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite nonempty vector for {key}")
    return x


def _probe(table, m):
    # Text-only routing never reads A/V probabilities, quality or presence.
    p = np.asarray(table["probabilities"])[:, m].astype(np.float64)
    valid = np.ones(len(p), dtype=bool) if m == 0 else np.asarray(table["presence"], bool)[:, m-1]
    if p.shape != (len(valid), 7):
        raise ValueError("Expected seven ordered anchors per modality")
    observed = p[valid]
    if (not np.isfinite(observed).all() or (observed < -1e-7).any()
            or not np.allclose(observed.sum(1), 1., rtol=0, atol=1e-4)):
        raise ValueError("Invalid observed ordinal distribution")
    # Missing features are masked before arithmetic, including NaN-filled placeholders.
    p[~valid] = 0
    mu = (p[:, 4:] - p[:, 2::-1]) @ np.array([1/3, 2/3, 1.])
    return p, mu, valid


def _moments(table, indices):
    mean, scale = [0.]*3, [.15]*3
    for j in indices:
        _, mu, valid = _probe(table, j)
        if valid.any():
            mean[j], scale[j] = float(mu[valid].mean()), max(.15, float(mu[valid].std()))
    return mean, scale


def visual_residual(table, stats):
    _, mu, available = _probe(table, 2)
    return np.where(available, mu - stats["mean"][2], 0.)


def segment(table, family, stats):
    if family == "single_7b":
        g = column(table, "G")
        r = visual_residual(table, stats)
        return g-r, g+r
    low = column(table, "T1")
    return low, column(table, "G" if family == "dual_7b" else "T2")


def fit_stats(table, family, variant):
    indices = range(3) if variant in PAIR else ((2,) if family == "single_7b" else ())
    mean, scale = _moments(table, indices)
    stats = {"mean":mean, "scale":scale, "d_scale":.10}
    low, high = segment(table, family, stats)
    stats["d_scale"] = max(.10, float(np.std(high-low)))
    return stats


def safety_floor(low, high):
    lo, hi = np.asarray(low), np.asarray(high)
    protected = ((lo*hi <= 0) & (hi != 0))
    a, b = np.abs(lo), np.abs(hi)
    floor = np.divide(a+.1*b, a+b, out=np.zeros_like(a, dtype=np.float64), where=protected)
    return np.where(hi == 0., 1., floor)


def features(table, variant, stats, low, high):
    if variant == "S_static":
        return np.empty((len(low), 0), dtype=np.float64)
    p_t, mu_t, _ = _probe(table, 0)
    u = np.tanh((high-low) / stats["d_scale"])
    ambiguity = lambda p: 2*np.minimum(p[:, :3].sum(1), p[:, 4:].sum(1))
    cols = [np.tanh(low), u, np.abs(u), (low > 0) != (high > 0), mu_t, ambiguity(p_t)]
    if variant in PAIR:
        v = [np.tanh(mu_t / stats["scale"][0])]
        zt = np.clip((mu_t-stats["mean"][0])/stats["scale"][0], -3, 3)
        hs, opposed, ps, masks = [], [], [], []
        for i in (1,2):
            p, mu, valid = _probe(table, i)
            quality = np.where(valid, np.asarray(table["quality"])[:, i-1], 0.)
            if not np.isfinite(quality).all() or (quality < 0).any() or (quality > 1).any():
                raise ValueError("Observed quality must be in [0,1]")
            zi = np.clip((mu-stats["mean"][i])/stats["scale"][i], -3, 3)
            h = np.tanh((zi-zt)/2) * valid
            v.append(np.tanh(mu/stats["scale"][i]))
            o = np.maximum(-v[0]*v[i], 0.) * valid
            cols.extend([valid, h, o, ambiguity(p)*valid, quality, u*h])
            hs.append(h)
            opposed.append(o)
            ps.append(p)
            masks.append(valid)
        if variant == "P_cap":
            cols.extend([h*h for h in hs])
        elif variant == "C_pred":
            w_half = np.abs(np.cumsum(ps[0]-ps[1], axis=1)[:, :-1]).mean(1)
            c = masks[0]*masks[1]*opposed[0]*opposed[1]*(1-w_half)
            cols.extend([c, c*u*(v[1]+v[2])/2])
    elif variant not in ("Text_only", "E_score"):
        raise ValueError(f"Unknown routing features: {variant}")
    x = np.column_stack(cols)
    if not np.isfinite(x).all() or np.abs(x).max() > 1.0001:
        raise ValueError("Round 7 routing features escaped their unit bounds")
    return np.clip(x, -1, 1)


def legacy_probe_mean(table, modality):
    """Uncentered Round 6 calibration feature; a missing observation contributes zero."""
    _, mu, valid = _probe(table, modality)
    return mu * valid
