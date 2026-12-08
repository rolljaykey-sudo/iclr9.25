"""Fit grouped OOF readouts and report paired comparisons on official validation."""
from pathlib import Path

import numpy as np

from ..stage2 import release
from ..stage3 import analysis, evaluation, protocol
from ..stage3 import readout as archive
from ..stage3.data import atomic_binary, save_npz
from . import (DATASETS, MID, ROOT, check_source, claim, grouped_plan, load_probe_rows,
               prepared, probe_v1)


def _endpoints(ds, directory, kind, index, expected_ids):
    filename = {"oof": "held.npz", "deploy": "valid.npz"}[kind]
    directory = directory / kind / str(index)
    note = protocol.read_json(directory / "fit.json")
    identity = note["identity"]
    expected = dict(dataset=ds, kind=kind, index=index, raw_sha256=protocol.DATASETS[ds]["sha256"],
                    inject_at=14)
    if any(identity.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Endpoint training identity differs: {directory}")
    path = directory / filename
    if protocol.file_hash(path) != note["sha256"][filename]:
        raise ValueError(f"Endpoint artifact differs from fit record: {path}")
    with np.load(path, allow_pickle=False) as source:
        return archive.align({k: source[k] for k in ("ids", *archive.FIELDS)}, expected_ids)


def tables(ds, directory, version):
    check_source(ds, "train")
    if version not in ("v1", "v2"):
        raise ValueError("Unknown probe version")

    def load(split):
        if version == "v1":
            probe = probe_v1(ds, split)
        else:
            directory = ROOT / "probes_v2" / ds
            name = f"{split}.npz"
            manifest = protocol.read_json(directory / "manifest.json")
            if manifest["dataset"] != ds or protocol.file_hash(directory / name) != manifest["files"][name]:
                raise ValueError(f"V2 probe artifact differs from the manifest: {directory / name}")
            probe = load_probe_rows(directory, split)
        source = prepared(ds, split, "T")
        ids = np.asarray(source.ids, dtype=str)
        probe = archive.align(probe, ids)
        return dict(probe, z=np.asarray(source.labels, np.float64) / evaluation.scale_for(ds))

    train = load("train")
    for k, plan in enumerate(grouped_plan(train["ids"])):
        ix = plan["outer_held"]
        if not np.array_equal(ix, np.flatnonzero(train["fold"] == k)):
            raise ValueError("Probe and backbone outer folds differ")
        held = _endpoints(ds, directory, "oof", k, train["ids"][ix])
        for key in archive.FIELDS:
            if k == 0:
                train[key] = np.empty((len(train["ids"]), *held[key].shape[1:]), np.float64)
            train[key][ix] = held[key]
    probe = load("valid")
    valid = []
    for seed in protocol.SEEDS:
        rows = _endpoints(ds, directory, "deploy", seed, probe["ids"])
        valid.append(dict(probe, **{k: rows[k] for k in archive.FIELDS}))
    return train, valid


def sims_valid_conflict(ids, z):
    """Index the trusted archive symbolically and materialize only three valid vectors."""
    source = Path(protocol.DATASETS["sims"]["path"])
    with source.open("rb", buffering=0) as stream:
        valid = release._field(stream, release._Index(stream).load(), "valid")

        def vector(name, strings=False):
            return release._vector(stream, release._field(stream, valid, name), len(ids),
                                   ids=strings, id_width=max(len(s.encode()) for s in ids))
        rows = archive.align(dict(ids=np.asarray(vector("id", True)), m=vector("regression_labels"),
                                  t=vector("regression_labels_T")), ids)
    if not np.array_equal(rows["m"].astype(np.float32), np.asarray(z, np.float32)):
        raise ValueError("SIMS validation diagnostic labels disagree")
    return (rows["t"] * z < 0) | (abs(rows["t"] - z) >= .4)


def historical_errors(ds, ids, z):
    errors = {k: [] for k in ("S_static", "U_four", "R_anchor")}
    for seed in protocol.SEEDS:
        path = MID / ds / "evaluation" / "valid" / str(seed) / "predictions.npz"
        with np.load(path, allow_pickle=False) as data:
            rows = archive.align({k: data[k] for k in ("ids", "z", *errors)}, ids)
        if not np.array_equal(rows["z"], z):
            raise ValueError("Mid14 validation labels disagree")
        for k in errors:
            errors[k].append(evaluation.prepare_errors(ds, z, rows[k]))
    result = {"Mid14_" + k: np.stack(v) for k, v in errors.items()}
    result["Dual7B_U_four"] = analysis._archive(ds, "valid", ids, z)
    return result


def fit_and_evaluate(ds, endpoints, version, output):
    from .readout import evaluate_pure_valid, fit_readout
    train, valid = tables(ds, endpoints, version)
    fits = fit_readout(train, ds)
    ids, z = valid[0]["ids"], valid[0]["z"]
    conflict = sims_valid_conflict(ids, z) if ds == "sims" else None
    rows, report = evaluate_pure_valid(fits, valid, ds, conflict=conflict)
    baselines = historical_errors(ds, ids, z)
    candidate_errors = {}
    for method in report["methods"]:
        candidate_errors[method] = np.stack([
            evaluation.prepare_errors(ds, z, np.atleast_2d(rows[str(seed)][method])).mean(axis=0)
            for seed in protocol.SEEDS])
    comparisons = {f"{ref} minus {name}": e - candidate_errors[name] for ref, e in baselines.items()
                   for name in ("S_R_CU", "U4_R_CU", "DG_R_CU")}
    report.update(historical_native_mae={k: float(np.mean(v) * evaluation.scale_for(ds))
                                         for k, v in baselines.items()},
                  historical_paired_normalized=analysis.paired(ids, comparisons))
    output.mkdir(parents=True, exist_ok=True)
    protocol.atomic_json(output / "fits.json", fits)
    for seed in protocol.SEEDS:
        save_npz(output / f"valid_{seed}.npz", **rows[str(seed)])
    protocol.atomic_json(output / "valid.json", report)
    return report, candidate_errors, ids


def _report_lines(ds, entry, combo):
    from .readout import METHODS, ROUTERS
    lines = [f"## {ds.upper()}", ""]
    scale = evaluation.scale_for(ds)
    versions = entry["routers"] if combo == 1 else {"v2": entry["validation"]}

    def interval(result):
        value = result["mean"] * scale
        ci = result["ci95"]
        if ci is None:
            return f"{value:+.4f}"
        return f"{value:+.4f} [{ci[0] * scale:+.4f}, {ci[1] * scale:+.4f}]"

    for version, report in versions.items():
        lines.extend([f"### Probe {version}", "",
                      "| Method | Native MAE | Gain over S_static | Gain over U_four | Gain over mean gate | Gain over shuffled gate |",
                      "|---|---:|---:|---:|---:|---:|"])
        for method in METHODS:
            controls = ("S_static", "U_four", method + "_mean", method + "_shuffle")
            cells = ([interval(report["comparisons"][f"{method} over {ctrl}"]) for ctrl in controls]
                     if method in ROUTERS else ["—"] * 4)
            mae = report["methods"][method]["native_mae"]
            lines.append(" | ".join([f"| {method}", f"{mae:.5f}", *cells]) + " |")
        lines.append("")
    lines.extend(["| Archived validation model | Native MAE |", "|---|---:|"])
    for name, value in report["historical_native_mae"].items():
        lines.append(f"| {name} | {value:.5f} |")
    lines.append("")
    if "probe_diagnostics" in entry:
        lines.extend(["| Split | Probe | Modality | Native MAE | Corr | Ordinal CE |", "|---|---|---|---:|---:|---:|"])
        for split, methods in entry["probe_diagnostics"].items():
            for version, modalities in methods.items():
                for modality, metrics in modalities.items():
                    values = ["—" if metrics[k] is None else f"{metrics[k]:.5f}"
                              for k in ("mae_native", "corr", "ordinal_ce")]
                    lines.append(" | ".join([f"| {split}", version, modality, *values]) + " |")
        lines.append("")
    if "latency" in entry:
        ratios = entry["latency"]["median_ratio"]
        lines.extend([f"RTX 3090 median latency relative to Dual-7B, B1 {ratios['1']:.4f}× and B4 {ratios['4']:.4f}×.", ""])
    return lines


def publish_summary(combo):
    """Merge completed datasets under a single writer, including subset worker runs."""
    if combo not in (1, 2):
        raise ValueError("Unknown combination")
    base = ROOT / ("combo1" if combo == 1 else "onepass_v2")
    stem = (ROOT / "combo1_valid_summary") if combo == 1 else base / "summary_valid"
    with claim(base / ".summary.lock", blocking=True):
        data, lines = {}, [f"# CoMoR pure combo {combo} official validation", "",
                           "MAE is averaged over three deployment seeds. Positive gains indicate lower native MAE. "
                           "Brackets give 95% paired source-video bootstrap intervals from 5,000 draws.", ""]
        for ds in DATASETS:
            path = base / ds / "report.json"
            if not path.is_file():
                continue
            entry = protocol.read_json(path)
            if combo == 2 and (base / ds / "profile.json").is_file():
                entry["latency"] = protocol.read_json(base / ds / "profile.json")
            data[ds] = entry
            lines.extend(_report_lines(ds, entry, combo))
        report = dict(combo=combo, split="valid", datasets=data,
                      complete=all(ds in data for ds in DATASETS))
        if combo == 2:
            report["profile_complete"] = all("latency" in data.get(ds, {}) for ds in DATASETS)
        with atomic_binary(stem.with_suffix(".md")) as stream:
            stream.write(("\n".join(lines) + "\n").encode())
        protocol.atomic_json(stem.with_suffix(".json"), report)
    return report


def run_combo1(datasets, device):
    from .probe import train_probe
    for ds in datasets:
        check_source(ds, "valid")
        output = ROOT / "combo1" / ds
        with claim(output / ".lock", blocking=True):
            manifest = train_probe(ds, device)
            if not (output / "report.json").exists():
                reports, errors, maes = {}, {}, {}
                for version in ("v1", "v2"):
                    report, errors[version], ids = fit_and_evaluate(ds, MID / ds, version, output / version)
                    reports[version] = report
                    maes.update({version + "/" + k: v["native_mae"] for k, v in report["methods"].items()})
                maes.update(report["historical_native_mae"])
                gains = analysis.paired(ids, {k: v - errors["v2"][k] for k, v in errors["v1"].items()})
                protocol.atomic_json(output / "report.json", dict(
                    native_mae=maes, routers=reports, v1_minus_v2_normalized=gains,
                    probe_manifest=str(ROOT / "probes_v2" / ds / "manifest.json"),
                    probe_diagnostics=manifest["diagnostics"]))
        publish_summary(1)
