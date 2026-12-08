"""Paired, source-video-level inference for the locked Stage 1.6 matrix."""
import csv
from pathlib import Path

import numpy as np

from . import stage16_io as io
from .data import SPECS
from .evaluation import metrics, paired_video_interval
from .runtime import atomic_target, file_hash, fingerprint, write_json

THRESHOLDS = {"mosi": (.010, .005), "sims": (.005, .003)}
DELTA = {"shuffle": "shuffle_error_delta", "mean_gate": "mean_gate_error_delta",
         "av_frozen": "av_frozen_gate_error_delta", "av_recomputed": "av_recomputed_gate_error_delta"}


def _csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = sorted(csv.DictReader(source), key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(not all(i.partition("$_$")) for i in ids):
        raise ValueError(f"Empty, duplicate or invalid video/clip IDs in {path}")
    return ids, rows


def _column(rows, key):
    x = np.array([float(r[key]) for r in rows], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite column {key}")
    return x


def _errors(dataset, y, pred):
    if dataset == "sims":
        y, pred = y.clip(-1, 1), pred.clip(-1, 1)
    return np.abs(pred - y)


def _sealed(root, key):
    """The orchestrator verifies ancestors. Check consumed files against their task receipt here."""
    path = io.receipt(root, key)
    if not path.is_file():
        return None
    obj = io.read(path)
    checksum = obj.pop("checksum")
    if checksum != fingerprint(obj) or obj["protocol"] != root.name or obj["key"] != key:
        raise ValueError(f"Invalid completion receipt for {key}")
    return obj["files"]


def _member(root, files, path):
    path = io.checked(path)
    if files.get(str(path.relative_to(root))) != file_hash(path):
        raise ValueError(f"Summary input differs from sealed output: {path}")
    return path


def _align(first, second):
    if first["ids"] != second["ids"] or not np.array_equal(first["labels"], second["labels"]):
        raise ValueError("Paired comparisons require identical IDs and labels across seeds and models")


def paired(records, control=None, intervention=None):
    """Average seed differences at each clip before whole-video resampling."""
    if (control is None) == (intervention is None):
        raise ValueError("Specify one model comparison or intervention")
    if set(records) != set(io.SEEDS) or (control is not None and set(control) != set(io.SEEDS)):
        raise ValueError("Three complete, paired deployment seeds are required")
    reference = records[io.SEEDS[0]]
    all_changes = []
    for seed in io.SEEDS:
        rec = records[seed]
        _align(reference, rec)
        if control is not None:
            _align(rec, control[seed])
            differences = control[seed]["errors"] - rec["errors"]
        else:
            differences = rec[intervention]
        if np.shape(differences) != (len(reference["ids"]),) or not np.isfinite(differences).all():
            raise ValueError("Nonfinite or unaligned paired deltas")
        all_changes.append(differences)
    matrix = np.stack(all_changes)
    result = paired_video_interval(reference["ids"], matrix.mean(0), seed=2026)
    seed_means = matrix.mean(1)
    result.update(by_seed=dict(zip(map(str, io.SEEDS), seed_means.tolist())),
                  positive_seeds=int(np.sum(seed_means > 0)))
    return result


def _pass(diff, minimum=0.):
    return (diff["mean"] > 0 and diff["mean"] >= minimum and diff["positive_seeds"] >= 2
            and diff["ci95"] is not None and diff["ci95"][0] > 0)


def _scores(records):
    all_keys = set().union(*(r["normal"] for r in records.values()))
    result = {}
    for key in sorted(all_keys):
        values = [r["normal"][key] for r in records.values() if r["normal"].get(key) is not None]
        if values:
            result[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values)>1 else None}
    return {"seeds": sorted(records), "scores": result,
            "per_seed": {str(s):r["normal"] for s,r in records.items()}}


def _base_controls(root, dataset, directory, assets):
    ids, rows = _csv(_member(root, assets, directory/"base_predictions.csv"))
    labels = _column(rows, "label")
    base = {}
    for variant in ("T1", "T2"):
        # The deployment exporter stores expert columns normalized, alongside native labels.
        pred = _column(rows, variant)*SPECS[dataset].scale
        base[variant] = {"ids": ids, "labels": labels, "errors": _errors(dataset, labels, pred),
                         "normal": metrics(dataset, labels, pred)}
    return base


def _cell(root, dataset, split, seed, key, directory, assets, reference):
    family, track, variant = key
    base = directory/family/track/variant
    report = io.read(_member(root, assets, base/"interventions.json"))
    if (report["dataset"], report["split"], report["seed"], report["family"], report["track"],
            report["variant"]) != (dataset, split, seed, *key):
        raise ValueError(f"Mismatched evaluation identity in {base}")
    ids, rows = _csv(_member(root, assets, base/"predictions.csv"))
    y, pred = _column(rows, "label"), _column(rows, "prediction")
    values = dict(ids=ids, labels=y, errors=_errors(dataset, y, pred), normal=report["normal"])
    _align(reference, values)
    _column(rows, "gate")
    if (not np.isfinite(values["normal"]["selection_mae"])
            or abs(values["errors"].mean() - values["normal"]["selection_mae"]) > 1e-6):
        raise ValueError(f"Prediction MAE does not match report in {base}")
    values.update({name: _column(rows, col) for name,col in DELTA.items()})
    return values


def _group(dataset, family, track, data, frozen_static=None):
    prefix = family+"/"+track+"/"
    dynamic = data[prefix+"C_pred"]
    controls = {"dual_7b": ["S_static","T","G"], "single_7b": ["S_static","G","G_affine","G_plus_V_round6","G_plus_AV"],
                "text_pair": ["S_static","T1","T2"]}[family]
    comparators = {}
    for name in controls + ["P_pred", "P_cap", "E_score"] + (["Text_only"] if family=="text_pair" else []):
        if family == "text_pair" and name in ("T1","T2"):
            path = "base/"+name
        elif name in ("T","G") and prefix+name not in data:
            path = family+"/plain/"+name
        else:
            path = prefix+name
        comparators[name] = data[path]
    if frozen_static is None:
        winner = min(controls, key=lambda name: np.mean([
            v["errors"].mean() for v in comparators[name].values()]))
    elif frozen_static in controls:
        winner = frozen_static
    else:
        raise ValueError(f"Unknown validation static comparator {frozen_static}")
    differences = {name: paired(dynamic, control=other) for name, other in comparators.items()}
    perturb = {name: paired(dynamic, intervention=name) for name in DELTA}
    abs_min, shuffle_min = THRESHOLDS[dataset]
    checks = {"strongest_static":(differences[winner], abs_min), "shuffle":(perturb["shuffle"], shuffle_min),
              **{name:(differences[name], 0.) for name in ("P_pred", "P_cap", "E_score")}}
    gates = {key:_pass(row, minimum) for key,(row,minimum) in checks.items()}
    directional = all(row["mean"] >= minimum and row["mean"] > 0 and row["positive_seeds"] >= 2
                      for row,minimum in checks.values())
    return {"static":winner, "comparison":differences, "interventions":perturb,
            "thresholds":{"static":abs_min, "shuffle":shuffle_min}, "criteria": gates,
            "direction_and_magnitude_met": directional, "go": all(gates.values())}


def _cross(data):
    dual = data["dual_7b/plain/C_pred"]
    out = {}
    for family in ("text_pair", "single_7b"):
        for ref, records in data.items():
            if ref.startswith(family+"/plain/"):
                out["dual_7b/plain/C_pred vs "+ref] = paired(dual, control=records)
    for name in ("T","G"):
        out["dual_7b/plain/C_pred vs dual_7b/plain/"+name] = paired(dual, control=data["dual_7b/plain/"+name])
    if "dual_7b/safe/C_pred" in data:
        out["dual_7b/safe/C_pred vs dual_7b/plain/C_pred"] = paired(data["dual_7b/safe/C_pred"], control=dual)
    return out


def _dataset(root, dataset, split, matrix, valid=None):
    data, missing = {}, []
    for seed in io.SEEDS:
        key = f"{dataset}/{split}/{seed}"
        assets = _sealed(root, key)
        if assets is None:
            missing.append(key)
            continue
        directory = root/"evaluation"/dataset/f"seed_{seed}"/split
        base = _base_controls(root, dataset, directory, assets)
        for name, values in base.items():
            data.setdefault("base/"+name, {})[seed] = values
        for cell in matrix:
            values = _cell(root, dataset, split, seed, cell, directory, assets, base["T1"])
            data.setdefault("/".join(cell), {})[seed] = values
    profile_key = dataset+"/profile"
    assets = _sealed(root, profile_key)
    cost = None
    if assets is None:
        missing.append(profile_key)
    else:
        cost = io.read(_member(root, assets, root/"costs"/(dataset+".json")))
    out = {"runs": {name:_scores(records) for name,records in data.items()}, "missing_tasks":missing,
           "complete":not missing, "costs":cost, "groups":{}, "cross_budget":{}}
    if len(data.get("base/T1", {})) != len(io.SEEDS):
        return out
    for name, records in data.items():
        if not name.startswith("base/"):
            out["runs"][name]["interventions"] = {x:paired(records, intervention=x) for x in DELTA}
    for family, track in sorted({(f,t) for f,t,v in matrix if v=="C_pred"}):
        name = family+"/"+track
        fixed = valid["groups"][name]["static"] if valid is not None else None
        out["groups"][name] = _group(dataset, family, track, data, fixed)
    out["cross_budget"] = _cross(data)
    return out


def _interval(row):
    ci = row["ci95"]
    bounds = "NA" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
    return f"{row['mean']:+.4f} {bounds} ({row['positive_seeds']}/3)"


def _markdown(report):
    lines = [f"# Stage 1.6 {report['split']} results", "", report["method"], ""]
    for dataset, data in report["datasets"].items():
        lines += [f"## {dataset.upper()}", ""]
        if data["missing_tasks"]:
            lines += ["Pending tasks: " + ", ".join(data["missing_tasks"]), ""]
        f1 = "Non0_F1_score" if dataset=="mosi" else "F1_score"
        lines += [f"| Family / track / variant | Seeds | MAE | Corr | {f1} |", "|---|---:|---:|---:|---:|"]
        for name, values in data["runs"].items():
            scores = values["scores"]
            def display(key):
                if key not in scores:
                    return "NA"
                r = scores[key]
                return f"{r['mean']:.4f}" if r["sd"] is None else f"{r['mean']:.4f} ± {r['sd']:.4f}"
            lines.append(f"| {name} | {len(values['seeds'])} | {display('selection_mae')} | {display('Corr')} | {display(f1)} |")
        lines.append("")
        for name, group in data["groups"].items():
            lines += [f"### {name}", "", f"Static comparator: {group['static']}. Decision: {group['status']}.",
                      "", "| Control minus C | MAE gain [95% CI] (positive seeds) |", "|---|---|"]
            for ref, value in {**group["comparison"],**group["interventions"]}.items():
                lines.append(f"| {ref} | {_interval(value)} |")
            lines.append("")
        if data["cross_budget"]:
            lines += ["| Expert-budget comparison (right minus left MAE) | Gain [95% CI] (positive seeds) |","|---|---|"]
            lines.extend(f"| {key} | {_interval(value)} |" for key,value in data["cross_budget"].items())
            lines.append("")
        if data["costs"] is not None:
            cost = data["costs"]
            lines.extend(["### Cost measurements", "", f"{cost['device']}. {cost['scope']}.",
                          "", "| Family / method | Batch | 7B forwards | LoRA sets | Attended / padded tokens "
                          "| Median / p95 (ms) | Examples/s | Peak GiB | Standalone probe median (ms) |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for method, batches in cost["methods"].items():
                for size, row in batches.items():
                    tokens = " + ".join(f"{x['attended']}/{x['padded']}" for x in row["tokens_per_stream"])
                    probe = row["standalone_probe"]
                    probe_ms = f"{probe['median_ms']:.2f}" if probe else "—"
                    peak = row["peak_allocated_bytes"] / 2**30
                    lines.append(f"| {method} | {size} | {row['forwards_per_batch']} | {row['lora_sets']} | {tokens} "
                                 f"| {row['median_ms']:.2f} / {row['p95_ms']:.2f} | {row['examples_per_second']:.2f} "
                                 f"| {peak:.2f} | {probe_ms} |")
            online = cost["online_text_features"]
            if online["measured"]:
                lines += ["", "Online text-feature encoding, timed separately.", "",
                          "| Batch | Median / p95 (ms) |", "|---|---:|"]
                for size, row in online["timings"].items():
                    lines.append(f"| {size} | {row['median_ms']:.2f} / {row['p95_ms']:.2f} |")
            else:
                lines += ["", "Online text-feature encoder timing unavailable. " + online["reason"] + "."]
            lines.append("")
    return "\n".join(lines)


def summarize(root, split="valid", *, unlock_test=False):
    from .stage16_pipeline import cells
    root = io.checked(root)
    if split not in ("valid", "test"):
        raise ValueError("Choose valid or test for Stage 1.6 summaries")
    validation = None
    if split == "test":
        # Comparators for all test contrasts are frozen on the completed validation matrix.
        io.require_release(root, io.DATASETS[0], unlock_test)
        validation = io.read(io.checked(root/"summary.json"))
        if (validation["split"]!="valid" or validation["protocol"]!=root.name or not validation["complete"]):
            raise ValueError("Test confirmation requires the completed, matching validation summary")
    report = {"protocol":root.name, "split":split, "replicates":5000, "datasets":{},
              "method":"MAE differences are paired by clip and deployment seed. Seed means per clip "
                       "enter a 5,000-draw source-video bootstrap with clip-weighted means. Positive "
                       "differences favor the candidate. Numeric performance, intervention and seed-direction "
                       "criteria require a positive lower 95% confidence bound for strict evidence."}
    for dataset in io.DATASETS:
        report["datasets"][dataset] = _dataset(root,dataset,split,list(cells(dataset)),
                                               validation["datasets"][dataset] if validation else None)
    complete = all(v["complete"] for v in report["datasets"].values())
    report["complete"] = complete
    for dataset in report["datasets"].values():
        for group in dataset["groups"].values():
            group["go"] = complete and group["go"]
            if not complete:
                group["status"] = "incomplete"
            elif group["go"]:
                group["status"] = "go" if split == "valid" else "confirmed"
            elif group["direction_and_magnitude_met"]:
                group["status"] = "exploratory"
            else:
                group["status"] = "no-go"
    stem = "summary" if split=="valid" else "summary_test"
    json_path, md_path = [io.checked(root/(stem+ext)) for ext in (".json",".md")]
    write_json(json_path,report)
    with atomic_target(md_path) as tmp:
        tmp.write_text(_markdown(report),encoding="utf-8")
    return [json_path, md_path]
