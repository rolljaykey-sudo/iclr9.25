"""Paired primary comparisons, module attribution and four-corpus bottleneck analysis."""
import onepass_paths as paths
import csv
from pathlib import Path

import numpy as np

from ..evaluation import _corr
from ..runtime import PROJECT, file_hash
from . import protocol
from .evaluation import KINDS, METRIC_DATASETS, _intervals
from .readout import method_keys

PRIMARY = "dual_7b/plain/U_four"
CONTROLS = ("single_7b/plain/G_cal", "dual_7b/plain/S_static")
CONTRASTS = [
    (PRIMARY, c) for c in (*CONTROLS, "base/plain/T", "base/plain/G", "dual_7b/plain/U_noV")
] + [
    ("single_7b/plain/G_affine", "base/plain/G"),
    ("single_7b/plain/G_cal", "single_7b/plain/G_affine"),
    ("dual_7b/plain/U_noV", "dual_7b/plain/S_static"),
    ("dual_7b/plain/S_static", "dual_7b/plain/S_mae_archived"),
    ("dual_7b/plain/E_score", "dual_7b/plain/S_mae_archived"),
] + [(f"{family}/plain/C_pred", f"{family}/plain/{control}")
     for family in ("single_7b", "dual_7b") for control in ("E_score", "P_pred", "P_cap")]


def _native(ds, scores):
    return np.clip(scores, -1., 1.) if METRIC_DATASETS[ds] == "sims" else scores


def _interval_grid(ids, matrices):
    """Matrices contain three paired native error differences per clip."""
    intervals = _intervals(ids, [a.mean(axis=0) for a in matrices.values()])
    for (name, matrix), row in zip(matrices.items(), intervals, strict=True):
        per_seed = matrix.mean(axis=1)
        row.update(by_seed=dict(zip(map(str, protocol.SEEDS), per_seed.tolist())),
                   positive_seeds=int((per_seed > 0).sum()))
    return dict(zip(matrices, intervals, strict=True))


def _subgroup(ids, errors, mask):
    selected = np.flatnonzero(mask)
    if not len(selected):
        return {"n": 0, "videos": 0, "mae": None, "mae_by_method": {}, "paired": {}}
    contrasts = {c: (errors[c] - errors[PRIMARY])[:, selected] for c in CONTROLS}
    return {"n": len(selected), "videos": len({sid.split("$_$")[0] for sid in ids[selected]}),
            "mae": float(errors[PRIMARY][:, selected].mean()),
            "mae_by_method": {k: float(arr[:, selected].mean()) for k, arr in errors.items()},
            "paired": _interval_grid(ids[selected], contrasts)}


def cohort_report(ds, split, eval_directory, novelty=None):
    keys = method_keys(ds)
    records = []
    scores = {}
    for seed in protocol.SEEDS:
        path = Path(eval_directory) / str(seed)
        meta = protocol.read(path / "results.json")
        if (meta["dataset"], meta["split"], meta["seed"]) != (ds, split, seed) or set(meta["rows"]) != set(keys):
            raise ValueError(f"Incomplete {ds}/{split}/{seed} evaluation grid")
        with np.load(path / "predictions.npz", allow_pickle=False) as data:
            records.append({k: data[k] for k in data.files})
        scores[str(seed)] = {k: meta["rows"][k]["normal"] for k in keys}
    ids, y = records[0]["ids"], records[0]["labels"]
    if len(set(ids)) != len(ids) or any("$_$" not in i for i in ids):
        raise ValueError(f"Invalid paired IDs in {ds}/{split}")
    for r in records[1:]:
        for field in ("ids", "labels", "presence", "quality", "probabilities"):
            if not np.array_equal(records[0][field], r[field], equal_nan=field == "probabilities"):
                raise ValueError(f"Seed alignment failure in {ds}/{split}/{field}")
    errors = {k: np.stack([np.abs(_native(ds, r[k + "/prediction"]) - _native(ds, y)) for r in records])
              for k in keys}
    contrasts = list(CONTRASTS)
    if METRIC_DATASETS[ds] == "mosi":
        contrasts.extend((k, k.replace("/safe/", "/plain/")) for k in keys if "/safe/" in k)
    pairs = _interval_grid(ids, {f"{a} vs {b}": errors[b] - errors[a] for a, b in contrasts})
    intervention = _interval_grid(ids, {f"{k}/{name}": np.stack([r[f"{k}/{name}"] for r in records])
                                        for k in keys for name in KINDS})
    normal = {}
    for k in keys:
        mae = errors[k].mean(axis=1)
        official = [scores[str(seed)][k] for seed in protocol.SEEDS]
        normal[k] = {"mae": float(mae.mean()), "seed_sd": float(mae.std(ddof=1)),
                     "metrics_mean": {m: (None if any(row[m] is None for row in official)
                                          else float(np.mean([row[m] for row in official])))
                                      for m in official[0]}}
    geometry = {}
    for seed, r in zip(protocol.SEEDS, records, strict=True):
        scale = 3. if METRIC_DATASETS[ds] == "mosi" else 1.
        t, g = (_native(ds, r[k] * scale) for k in ("T", "G"))
        low, high = np.minimum(t, g), np.maximum(t, g)
        endpoint = np.minimum(np.abs(t - y), np.abs(g - y))
        segment = np.abs(y - np.clip(y, low, high))
        geometry[str(seed)] = {"endpoint_oracle_mae": float(endpoint.mean()),
                               "segment_oracle_mae": float(segment.mean()),
                               "mean_abs_T_minus_G": float(np.abs(t - g).mean()),
                               "residual_corr": _corr(t - y, g - y),
                               "opposite_polarity_fraction": float(np.mean((t > 0.) != (g > 0.))),
                               "text_lower_error_fraction": float(np.mean(np.abs(t-y) < np.abs(g-y)))}
    # Feature-defined slices are identical across seeds; no outcome-derived cut points.
    presence = np.asarray(records[0]["presence"], bool)
    quality = records[0]["quality"]
    probs = np.where(np.column_stack((np.ones(len(y), bool), presence))[:, :, None],
                     records[0]["probabilities"], 0.)
    mu = probs @ np.linspace(-1., 1., 7)
    conflict = presence & (mu[:, :1] * mu[:, 1:] < 0.)
    masks = {"both_present": presence.all(1), "missing_av_stream": ~presence.all(1),
             "both_oppose_text": conflict.all(1), "one_opposes_text": conflict.sum(1) == 1,
             "neither_opposes_text": ~conflict.any(1)}
    for j, m in enumerate(("audio", "vision")):
        masks[m + "_quality_below_0.5"] = presence[:, j] & (quality[:, j] < .5)
        masks[m + "_quality_at_least_0.5"] = presence[:, j] & (quality[:, j] >= .5)
    if novelty is not None:
        statuses = {row["id"]: row["status"] for row in novelty}
        if len(statuses) != len(novelty) or set(statuses) != set(ids):
            raise ValueError("Novelty slice is misaligned")
        for name in ("overlap", "novel", "unknown"):
            masks["v1_" + name] = np.array([statuses[i] == name for i in ids])
    passed = all(pairs[f"{PRIMARY} vs {c}"]["ci95"] is not None and
                 pairs[f"{PRIMARY} vs {c}"]["ci95"][0] > 0 and
                 pairs[f"{PRIMARY} vs {c}"]["positive_seeds"] >= 2 for c in CONTROLS)
    return dict(dataset=ds, split=split, n=len(ids), primary=PRIMARY, primary_pass=passed,
                metrics_by_seed=scores, methods=normal, contrasts=pairs, interventions=intervention,
                oracles_and_endpoints=geometry, slices={k: _subgroup(ids, errors, v) for k, v in masks.items()})


def _markdown(report):
    lines = [f"# Stage 2 {report['split']} results", "",
             "MAE is in native units. Seed SD uses three deployment seeds. Positive paired gains favor U_four.", ""]
    for ds, result in report["datasets"].items():
        if METRIC_DATASETS[ds] == "mosi":
            first, second = ("Has0", "Non0") if ds == "mosei" else ("Non0", "Has0")
            columns = ["Corr", first + "_acc_2", first + "_F1_score", second + "_acc_2",
                       second + "_F1_score", "Mult_acc_7"]
        else:
            columns = ["Corr", "Mult_acc_2", "F1_score", "Mult_acc_5"]
        lines.extend([f"## {ds}", "", "| Method | MAE | Seed SD | " + " | ".join(columns) + " |",
                      "|---|---:|---:|" + "---:|" * len(columns)])
        for k, r in result["methods"].items():
            values = [r["metrics_mean"].get(col) for col in columns]
            cells = " | ".join("—" if x is None else f"{x:.4f}" for x in values)
            lines.append(f"| {k} | {r['mae']:.6f} | {r['seed_sd']:.6f} | {cells} |")
        lines += ["", "| Primary comparator | Paired gain | Video bootstrap 95% CI | Positive seeds |",
                  "|---|---:|---|---:|"]
        for control in CONTROLS:
            r = result["contrasts"][f"{PRIMARY} vs {control}"]
            interval = "insufficient videos" if r["ci95"] is None else "[%.6f, %.6f]" % tuple(r["ci95"])
            lines.append(f"| {control} | {r['mean']:.6f} | {interval} | {r['positive_seeds']}/3 |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _cross_corpus(datasets):
    modules = {}
    for a, b in CONTRASTS:
        key = f"{a} vs {b}"
        by_corpus = {ds: report["contrasts"][key] for ds, report in datasets.items()}
        modules[key] = {"by_dataset": by_corpus, "positive_ci_datasets": [
            ds for ds, interval in by_corpus.items() if interval["ci95"] and interval["ci95"][0] > 0]}
    headroom = {}
    for ds, report in datasets.items():
        geometry = list(report["oracles_and_endpoints"].values())
        endpoint = float(np.mean([row["endpoint_oracle_mae"] for row in geometry]))
        segment = float(np.mean([row["segment_oracle_mae"] for row in geometry]))
        residual = [row["residual_corr"] for row in geometry if row["residual_corr"] is not None]
        headroom[ds] = {"endpoint_oracle_mae": endpoint, "segment_oracle_mae": segment,
                        "static_minus_segment_mae": report["methods"][CONTROLS[1]]["mae"] - segment,
                        "primary_minus_endpoint_mae": report["methods"][PRIMARY]["mae"] - endpoint,
                        "mean_residual_corr": float(np.mean(residual)) if residual else None}
    return dict(modules=modules, headroom=headroom)


def _comparative_markdown(report, split):
    data = report["datasets"][split]
    text = _markdown(dict(split=split, datasets=data))
    results = report["comparison"][split]
    lines = ["## Module attribution across datasets", "",
             "Each cell is a paired native MAE gain with a 95% video-bootstrap interval. "
             "MOSI and SIMS are retrospective. MOSEI and SIMSv2 are prospective.", "",
             "| Comparison | " + " | ".join(data) + " |", "|---|" + "---:|" * len(data)]
    for key, r in results["modules"].items():
        cells = []
        for ds in data:
            pair = r["by_dataset"][ds]
            ci = " [%.4f, %.4f]" % tuple(pair["ci95"]) if pair["ci95"] else ""
            cells.append(f"{pair['mean']:.4f}{ci}")
        lines.append("| " + " | ".join([key, *cells]) + " |")
    lines += ["", "## Endpoint headroom", "", "| Dataset | Endpoint oracle MAE | Segment oracle MAE | "
              "Static minus segment MAE | Mean residual correlation |", "|---|---:|---:|---:|---:|"]
    for ds, h in results["headroom"].items():
        corr = h["mean_residual_corr"]
        lines.append(f"| {ds} | {h['endpoint_oracle_mae']:.4f} | {h['segment_oracle_mae']:.4f} | "
                     f"{h['static_minus_segment_mae']:.4f} | " + ("—" if corr is None else f"{corr:.4f}") + " |")
    return text + "\n" + "\n".join(lines) + "\n"


def summary_task(root, split, out):
    reports = {}
    for ds in protocol.DATASETS:
        novelty = protocol.read(root / ds / "novelty" / (split + ".json")) if ds == "simsv2" else None
        reports[ds] = cohort_report(ds, split, root / ds / "evaluation" / split, novelty)
    payload = dict(protocol=root.name, split=split, complete=True, datasets=reports,
                   both_corpora_pass=all(r["primary_pass"] for r in reports.values()),
                   analysis_lock={"primary": PRIMARY, "comparators": CONTROLS, "bootstraps": 5000,
                                  "bootstrap_seed": 2026, "paired_unit": "source_video",
                                  "aggregation": "per-clip seed-mean differences, clip-weighted"})
    name = "summary" if split == "valid" else "summary_test"
    protocol.write_json(out / (name + ".json"), payload)
    (out / (name + ".md")).write_text(_markdown(payload), encoding="utf-8")


def _archived_table(directory, part, cache):
    with (directory / "base_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    if ids != part.ids or ids != list(cache["ids"]) or len(set(ids)) != len(ids):
        raise ValueError("Archived base/probe/raw IDs differ")
    labels = np.asarray([float(r["label"]) for r in rows])
    flags = np.asarray([[int(r["present_a"]), int(r["present_v"])] for r in rows])
    if not np.isin(flags, [0, 1]).all():
        raise ValueError("Invalid archived A/V presence flags")
    presence = flags.astype(bool)
    # Stage 1.6 wrote a normalized float64 label multiplied back to native
    # units. Compare at the precision of the original native M vector.
    if (not np.isfinite(labels).all() or not np.array_equal(labels.astype(np.float32), part.labels)
            or not np.array_equal(presence, cache["presence"])):
        raise ValueError("Archived presence or native labels changed")
    table = dict(ids=np.asarray(ids), presence=presence, probabilities=np.asarray(cache["probabilities"]),
                 quality=part.quality, T1=np.array([float(r["T1"]) for r in rows]),
                 G=np.array([float(r["G"]) for r in rows]))
    donors = np.full((5, len(ids)), -1, dtype=int)
    displaced = np.full_like(donors, np.nan, dtype=float)
    position = {sid: i for i, sid in enumerate(ids)}
    with (directory / "donor_g.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            k, i = int(r["replicate"]), position[r["id"]]
            if not 0 <= k < 5 or donors[k, i] != -1:
                raise ValueError("Invalid archived donor repeat")
            donors[k, i] = position[r["donor_id"]]
            displaced[k, i] = float(r["swapped_G_normalized"])
    if np.any(donors < 0) or not np.isfinite(displaced).all():
        raise ValueError("Missing or nonfinite archived donor G forward")
    return table, donors, displaced


def _retrospective(ds, archive, out):
    import torch
    from ..data import SPECS
    from ..stage16_context import _read_partition
    from .evaluation import evaluate_tables, donor_plans
    from .readout import fit_all
    spec = SPECS[ds]
    train_path = archive / "oof" / ds / "experts_train.pt"
    merge = protocol.read(train_path.parent / "merge.json")
    if (merge["dataset"] != ds or merge["scale"] != spec.scale
            or merge["table_sha256"] != file_hash(train_path)):
        raise ValueError("Archived OOF merge dataset, scale or digest mismatch")
    saved = torch.load(train_path, map_location="cpu", weights_only=True)
    if (saved["dataset"] != ds or saved["protocol"] != protocol.ARCHIVE_A
            or saved["scale"] != spec.scale or len(saved["ids"]) != merge["n"]):
        raise ValueError("Archived train expert identity mismatch")
    fits = fit_all({k: np.asarray(saved[k]) for k in
                    ("ids", "z", "G", "T1", "probabilities", "presence", "quality")}, ds)
    out.mkdir(parents=True, exist_ok=True)
    protocol.write_json(out / "fits.json", {"dataset": ds, "archive": saved["protocol"],
                                           "train_sha256": merge["table_sha256"], "fits": fits})
    cache_path = paths.OUTPUT / "outputs" / "cache" / f"oof_cache_{ds}.pt"
    if file_hash(cache_path) != protocol.read(archive / "protocol.json")["files"][str(cache_path.relative_to(PROJECT))]:
        raise ValueError("Changed historical probe")
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if (cache["config"]["dataset"] != ds or saved["upstream"]["probe_sha256"] != cache["payload_sha256"]
            or saved["upstream"]["input_sha256"] != cache["data_sha256"]
            or file_hash(spec.path) != cache["data_sha256"]):
        raise ValueError("Changed historical probe or dataset")
    reports = {}
    for split in ("valid", "test"):
        part = _read_partition(ds, split, spec.path)
        for seed in protocol.SEEDS:
            directory = archive / "evaluation" / ds / f"seed_{seed}" / split
            deployment = protocol.read(directory / "deployment.json")
            if (deployment["dataset"], deployment["split"], deployment["seed"], deployment["scale"],
                    deployment["av_replicates"], deployment["gate_replicates"]) != (
                    ds, split, seed, spec.scale, 5, 20):
                raise ValueError("Archived deployment manifest does not match the evaluation cell")
            table, donors, displaced = _archived_table(directory, part, cache["splits"][split])
            table["z"] = np.asarray(part.labels, dtype=np.float64) / spec.scale
            expected, permutations = donor_plans(table, ds, split)
            if not np.array_equal(donors, expected):
                raise ValueError("Archived donor plans differ from reconstructed assignments")
            evaluate_tables(table, fits, ds, seed, split, out / split / str(seed),
                            donors=donors, donor_scores=displaced, permutations=permutations)
        reports[split] = cohort_report(ds, split, out / split)
        del part
    return reports


def four_dataset_task(root, out):
    from .. import stage16_io
    from ..stage16b import io as io_b
    archive = paths.OUTPUT / "outputs_stage16" / protocol.ARCHIVE_A
    archive_b = paths.OUTPUT / "outputs_stage16b" / protocol.ARCHIVE_B
    for old, folder in ((stage16_io, archive), (io_b, archive_b)):
        if protocol.fingerprint(protocol.read(folder / "protocol.json")) != folder.name:
            raise ValueError("Historical protocol manifest hash mismatch")
        seen = set()
        for task in ("summary", "summary_test"):
            old.verify(folder, task, seen)
    historical = {ds: _retrospective(ds, archive, out / ds) for ds in ("mosi", "sims")}
    report = dict(protocol=root.name, archives={"A": archive.name, "B": archive_b.name}, datasets={},
                  evidence={"mosi": "retrospective", "sims": "retrospective",
                            "mosei": "prospective", "simsv2": "prospective"})
    report.update(comparison={}, costs={}, primary_fits={})
    for ds in report["evidence"]:
        if ds in historical:
            cost_path = archive / "costs" / f"{ds}.json"
            fit_path = out / ds / "fits.json"
        else:
            cost_path = root / ds / "costs" / "profile.json"
            fit_path = root / ds / "fits" / "fits.json"
        # Historical costs retain their original method names and timing scope.
        report["costs"][ds] = protocol.read(cost_path)
        report["primary_fits"][ds] = protocol.read(fit_path)["fits"][PRIMARY]
    for split, name in (("valid", "summary"), ("test", "summary_test")):
        new = protocol.read(root / "reports" / name / (name + ".json"))["datasets"]
        datasets = {**{ds: r[split] for ds, r in historical.items()}, **new}
        report["datasets"][split] = datasets
        report["comparison"][split] = _cross_corpus(datasets)
        (out / (split + ".md")).write_text(_comparative_markdown(report, split), encoding="utf-8")
    protocol.write_json(out / "analysis.json", report)
