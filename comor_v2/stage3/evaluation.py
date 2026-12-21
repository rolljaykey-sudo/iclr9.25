"""One-deployment evaluation with fixed scalar controls and fresh decoder interventions."""
from __future__ import annotations
import onepass_paths as paths

import gc
import os
import tempfile
from pathlib import Path

import numpy as np

from ..evaluation import metrics
from ..runtime import PROJECT
from . import readout

STAGE2 = paths.OUTPUT / "outputs_stage2" / "c234d6e887186fe1f10021521f169903e9b9baa64c1a5bbf8a0db7270c1f1779"
ARCHIVED_U = "dual_7b/plain/U_four"
REPEATS = 20
CORPORA = ("mosi", "sims", "mosei", "simsv2")


def scale_for(ds):
    return 3. if ds in ("mosi", "mosei") else 1.


def prepare_errors(ds, y, p):
    if scale_for(ds) == 1.:
        p, y = np.clip(p, -1., 1.), np.clip(y, -1., 1.)
    return np.abs(p - y)


def scores(ds, y, p):
    scale = scale_for(ds)
    e = prepare_errors(ds, y, p)
    return {"normalized_mae": float(e.mean()), "native_mae": float(e.mean() * scale),
            "native_metrics": metrics("mosi" if scale == 3. else "sims", y * scale, p * scale)}


def gate_permutations(ids, presence, ds, split):
    """Uniform derangement within each nonsingleton A/V-presence stratum and repeat."""
    ids = readout.checked_ids(ids)
    flags = np.asarray(presence)
    if flags.shape != (len(ids), 2) or not np.isin(flags, (0, 1)).all():
        raise ValueError("Invalid availability stratum")
    rng = np.random.default_rng(np.random.SeedSequence([4616, CORPORA.index(ds), ("valid", "test").index(split)]))
    strata = {}
    for i, f in enumerate(flags):
        strata.setdefault(tuple(f), []).append(i)
    result = np.tile(np.arange(len(ids)), (REPEATS, 1))
    for donors in result:
        for key in sorted(strata):
            group = np.array(sorted(strata[key], key=lambda i: ids[i]))
            if len(group) > 1:
                permuted = rng.permutation(group)
                while np.any(permuted == group):
                    permuted = rng.permutation(group)
                donors[group] = permuted
    return result


def guard_bins(ds, rows):
    y = rows["z"]
    anchor = np.abs(rows["G_cal"])
    truth = y > 0.
    base_correct = (rows["U_four"] > 0.) == truth
    bins = {}
    for label, mask in (("[0,.05)", anchor < .05), ("[.05,.15)", (.05 <= anchor) & (anchor < .15)),
                        ("[.15,inf)", anchor >= .15)):
        report = {"n": int(mask.sum()), "ids": rows["ids"][mask].tolist(), "methods": {}}
        for name in ("T", "G", "S_static", "G_cal", "C_G", "U_four", "R_anchor", "U_four_guard", "R_anchor_guard"):
            if not mask.any():
                report["methods"][name] = None
                continue
            p = rows[name]
            pred_correct = (p > 0.) == truth
            met = scores(ds, y[mask], p[mask])
            raw = rows[name.removesuffix("_guard")]
            raw_correct = (raw > 0.) == truth
            report["methods"][name] = {
                "mae": met["native_mae"], "acc2": met["native_metrics"]["Mult_acc_2"],
                "weighted_f1": met["native_metrics"]["F1_score"],
                "gained_vs_U_four": int(np.sum(mask & pred_correct & ~base_correct)),
                "lost_vs_U_four": int(np.sum(mask & ~pred_correct & base_correct)),
                "guard_gained": int(np.sum(mask & pred_correct & ~raw_correct)),
                "guard_lost": int(np.sum(mask & ~pred_correct & raw_correct))}
        bins[label] = report
    return bins


def evaluate_table(table, fits, ds, split, *, intervention_predictor=None):
    ids = readout.checked_ids(table["ids"])
    z = np.asarray(table["z"], dtype=np.float64)
    if z.shape != ids.shape or not np.isfinite(z).all():
        raise ValueError("Misaligned normalized labels")
    rows = {"ids": ids, "z": z, "presence": np.asarray(table["presence"])}
    names = ["T", "G", "S_static", "G_cal", "U_four", *readout.ROUTERS]
    if ds == "simsv2":
        names += ["C_G", "U_four_guard", "R_anchor_guard"]
    result = {"methods": {}, "interventions": {}, "gate_summary": {}}
    plan = gate_permutations(ids, table["presence"], ds, split)
    rows["gate_donors"] = plan
    for name in names:
        pred, gate = readout.predict(fits, name, table)
        rows[name] = pred
        result["methods"][name] = scores(ds, z, pred)
        if name in readout.ROUTERS:
            rows[name + "_gate"] = gate
            result["gate_summary"][name] = {"mean": float(gate.mean()), "std": float(gate.std()),
                                             "quantiles": np.quantile(gate, [0., .25, .5, .75, 1.]).tolist()}
            delta = np.asarray(table["T"], np.float64) - table["G"]
            mean_gate = fits["models"][name]["train_mean_gate"]
            for control, gates in (("mean", np.array([[mean_gate]])), ("shuffle", gate[plan])):
                # Reapply the frozen host readout to recipients, preserving its static affine terms.
                controls = rows["U_four"] + (gates - fits["models"]["U_four"]["w"]) * delta
                key = name + "_" + control
                rows[key + "_predictions"] = controls
                rows[key + "_errors"] = prepare_errors(ds, z, controls).mean(axis=0)
                result["interventions"][key] = [scores(ds, z, p) for p in controls]
    if intervention_predictor is not None:
        def forward(**kwargs):
            output = readout.with_endpoints(table, intervention_predictor.predict(**kwargs))
            return readout.predict(fits, "U_four", output)[0]
        natural = readout.align(intervention_predictor.predict(return_gamma=True), ids)
        for col in readout.FIELDS:
            if not np.allclose(natural[col], table[col], rtol=1e-6, atol=1e-7):
                raise ValueError("Replayed checkpoint differs from saved endpoints for " + col)
        gamma = natural["gamma"]
        if gamma.ndim != 4 or gamma.shape[:2] != (len(ids), 4) or gamma.shape[-1] != 2:
            raise ValueError("Expected a full four-block internal gate tensor per recipient")
        # Predictor accepts overrides in its canonical source ID order.
        if not np.array_equal(ids, intervention_predictor.source.ids):
            raise ValueError("Predictor and probe recipient ID orders differ")
        controls = {
            "internal_shuffle": np.stack([forward(gamma_override=gamma[donors]) for donors in plan]),
            "query_off": forward(query_off=True)[None, :]}
        for key, pred in controls.items():
            rows[key + "_predictions"] = pred
            rows[key + "_errors"] = prepare_errors(ds, z, pred).mean(axis=0)
            result["interventions"][key] = [scores(ds, z, p) for p in pred]
    if ds == "simsv2":
        result["polarity_bins"] = guard_bins(ds, rows)
    t, g = rows["T"], rows["G"]
    if scale_for(ds) == 1.:
        t, g = np.clip(t, -1., 1.), np.clip(g, -1., 1.)
    corr = np.corrcoef(t - z, g - z)[0, 1] if len(t) > 1 and np.ptp(t - z) and np.ptp(g - z) else None
    result["geometry"] = {"endpoint_oracle_normalized_mae": float(np.minimum(np.abs(t-z), np.abs(g-z)).mean()),
                          "segment_oracle_normalized_mae": float(np.abs(z - np.clip(z, np.minimum(t,g), np.maximum(t,g))).mean()),
                          "residual_correlation": float(corr) if corr is not None else None,
                          "mean_abs_disagreement": float(np.abs(t - g).mean())}
    return rows, result


def _save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **rows)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def evaluate(root, ds, backbone, variant, seed, split, *, unlock_test=False):
    from . import protocol
    from .data import open_part
    from .training import Predictor

    protocol.check_split(root, split, unlock_test=unlock_test)
    if split not in ("valid", "test") or seed not in protocol.SEEDS:
        raise ValueError("Deployment evaluation requires a registered seed and split")
    root = Path(root)
    cell = protocol.cell_dir(root, ds, backbone, variant)
    fits = protocol.read_json(cell / "readouts" / "fits.json")
    if (fits["dataset"], fits["backbone"], fits["variant"]) != (ds, backbone, variant):
        raise ValueError("Frozen readout origin differs from requested cell")
    probe = readout.load_npz(root / ds / "probe" / (split + ".npz"))
    part = open_part(root, ds, split, "T", unlock_test=unlock_test)
    if not np.array_equal(part.ids, probe["ids"]):
        raise ValueError("Official labels and probe IDs disagree")
    predictor = None
    directory = protocol.fit_dir(root, ds, backbone, variant, "deploy", seed)
    if split == "test" or variant == "Full":
        predictor = Predictor(root, ds, backbone, variant, seed, split, unlock_test=unlock_test)
    endpoints = predictor.predict() if split == "test" else readout.load_npz(directory / "valid.npz")
    table = readout.with_endpoints(probe, endpoints)
    table["z"] = np.asarray(part.labels, np.float64).reshape(-1) / scale_for(ds)
    rows, result = evaluate_table(table, fits, ds, split,
                                  intervention_predictor=predictor if variant == "Full" else None)
    out = cell / "evaluation" / split / str(seed)
    _save(out / "predictions.npz", rows)
    result.update(dataset=ds, backbone=backbone, variant=variant, seed=seed, split=split,
                  scale=scale_for(ds), predictions_units="normalized")
    protocol.atomic_json(out / "results.json", result)
    return [out / "predictions.npz", out / "results.json"]


def stage2_dir(ds, split, seed):
    if ds in ("mosi", "sims"):
        return STAGE2 / "four_dataset" / ds / split / str(seed)
    return STAGE2 / ds / "evaluation" / split / str(seed)
