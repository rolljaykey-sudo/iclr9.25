#!/usr/bin/env python3
"""Summarize completed Stage 1 runs and apply the preregistered validation-only gates."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    from scripts._environment import local_runtime
    local_runtime()

import numpy as np
from comor_v2.evaluation import attach_reference
from comor_v2.runtime import atomic_target, project_output, write_json


SEEDS = (1111, 2222, 3333)
THRESHOLDS = {
    "mosi": dict(mae=.505, f1=.90, baseline_gain=.010, shuffle_gain=.005, spearman=.10),
    "sims": dict(mae=.350, f1=.80, baseline_gain=.005, shuffle_gain=.003, spearman=.10),
}


def _thresholds(data, dataset, seeds, mode):
    by_variant = {v: {s: data[(dataset, mode, v, s)] for s in seeds if (dataset, mode, v, s) in data}
                  for v in ("T", "G", "P", "C")}
    missing = [f"{v}/{s}" for v, runs in by_variant.items() for s in seeds if s not in runs]
    report = {"status": "pending", "missing": missing, "thresholds": THRESHOLDS[dataset], "by_seed": []}
    if missing:
        return report
    protocols = {run["protocol_key"] for members in by_variant.values() for run in members.values()}
    if len(protocols) != 1 or None in protocols:
        raise ValueError(f"Across-seed comparisons require a single matched protocol for {dataset}/{mode}")
    for s in seeds:
        members = {v: runs[s] for v, runs in by_variant.items()}
        if len({r["comparison_key"] for r in members.values()}) != 1:
            raise ValueError(f"Incompatible training/input protocols for {dataset}/{mode}/seed_{s}")
        if members["C"]["shuffles"] != 20:
            report["missing"].append(f"C/{s}/20 shuffles")
            return report
        if "valid" not in members["C"]["correlation"]:
            report["missing"].append(f"C/{s}/G correlation")
            return report
        mae = {v: info["valid"]["normal"]["selection_mae"] for v, info in members.items()}
        f1 = "Non0_F1_score" if dataset == "mosi" else "F1_score"
        report["by_seed"].append({
            "seed": s, "MAE": mae, "F1": members["C"]["valid"]["normal"][f1],
            "gain_vs_best_T_G": min(mae["T"], mae["G"])-mae["C"],
            "gain_vs_P": mae["P"]-mae["C"], "shuffle_gain": members["C"]["valid"]["shuffle_delta_mae"],
            "spearman": members["C"]["correlation"]["valid"]["mean_spearman"],
        })
    rows = report["by_seed"]
    avg = {v: float(np.mean([r["MAE"][v] for r in rows])) for v in by_variant}
    numbers = {"mae": avg["C"], "f1": None if any(r["F1"] is None for r in rows) else float(np.mean([r["F1"] for r in rows])),
               "baseline_gain": min(avg["T"], avg["G"])-avg["C"],
               "shuffle_gain": float(np.mean([r["shuffle_gain"] for r in rows])),
               "spearman": None if any(r["spearman"] is None for r in rows) else float(np.mean([r["spearman"] for r in rows])),
               "gain_vs_P": avg["P"]-avg["C"],
               "positive_baseline_seeds": sum(r["gain_vs_best_T_G"] > 0 for r in rows),
               "positive_shuffle_seeds": sum(r["shuffle_gain"] > 0 for r in rows)}
    th = THRESHOLDS[dataset]
    checks = {k: (numbers[k] is not None and numbers[k] >= th[k]) for k in ("f1", "baseline_gain", "shuffle_gain", "spearman")}
    checks.update(mae=numbers["mae"] <= th["mae"], baseline_direction=numbers["positive_baseline_seeds"] >= 2,
                  shuffle_direction=numbers["positive_shuffle_seeds"] >= 2, coalition_improvement=numbers["gain_vs_P"] > 0)
    report.update(status="go" if all(checks.values()) else "no-go", checks=checks, values=numbers)
    return report


def summarize(output_dir, mode="lora"):
    root = project_output(output_dir)
    runs = {}
    for path in sorted(root.glob("*/*/*/seed_*/evaluation.json")):
        dataset, backbone_mode, variant, seed_dir, _ = path.relative_to(root).parts
        j = json.loads(path.read_text())
        if j["dataset"] != dataset or j["variant"] != variant or seed_dir != f"seed_{j['seed']}":
            raise ValueError(f"Archive path and manifest disagree at {path}")
        entry = {k: j[k] for k in ("seed", "dataset", "variant", "comparison_key", "protocol_key", "checkpoint_sha256", "shuffles")}
        entry["backbone_mode"] = backbone_mode
        for split in ("valid", "test"):
            entry[split] = {k: j[split][k] for k in
                            ("normal", "mean_gate", "shuffle_delta_mae", "shuffle_paired_by_video")}
        entry["correlation"] = attach_reference(path.parent) if variant in {"C", "P", "C_post"} else {}
        runs[dataset, backbone_mode, variant, j["seed"]] = entry
    decision = {dataset: _thresholds(runs, dataset, SEEDS, mode) for dataset in THRESHOLDS}
    states = {d["status"] for d in decision.values()}
    output = {"decision_split": "valid", "decision_backbone_mode": mode, "seeds": list(SEEDS),
              "decision_utility": "Raw unrounded |z-f| Shapley; SIMS clipped-MAE correlations are also exported per run.",
              "completed_runs": len(runs), "datasets": decision, "runs": list(runs.values()),
              "order_controls_missing": [d for d in THRESHOLDS if (d, mode, "C_post", 1111) not in runs],
              "status": "pending" if "pending" in states else "no-go" if "no-go" in states else "go"}
    output["planned_runs"] = 26
    output["matrix_complete"] = not output["order_controls_missing"] and all(not v["missing"] for v in decision.values())
    write_json(root/"stage1_summary.json", output)
    lines = ["# CoMoR 2.0 Stage 1", "", f"Validation-only decision **{output['status']}** ({mode}).",
             "", "The paired decision uses seeds 1111, 2222 and 3333. F1 in the tables is a percentage. Gate–utility Spearman uses raw absolute-error Shapley gains. The run JSON also includes correlations with gains computed after official SIMS clipping.",
             "", "| Dataset | Decision | Mean C MAE | Mean C F1 | Gain over stronger T/G | Shuffle minus normal | Gate–utility Spearman | P minus C |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for d, val in decision.items():
        values = val.get("values", {})
        fields = [values.get(k) for k in ("mae", "f1", "baseline_gain", "shuffle_gain", "spearman", "gain_vs_P")]
        if fields[1] is not None:
            fields[1] *= 100
        lines.append("| " + " | ".join([d, val["status"], *["—" if v is None else f"{v:.4f}" for v in fields]])+" |")
    lines += ["", "## Paired criteria", ""]
    for d, val in decision.items():
        if val["missing"]:
            lines.append(f"- {d} awaits {', '.join(val['missing'])}.")
        else:
            failed = [k for k, ok in val["checks"].items() if not ok]
            lines.append(f"- {d} failed {', '.join(failed)}." if failed else f"- {d} passed all paired criteria.")
    if output["order_controls_missing"]:
        lines.append("- Input-order controls still pending for " + ", ".join(output["order_controls_missing"]) + ".")
    lines += ["", "## Completed runs", "", "| Data | Mode | Variant | Seed | Valid MAE | Valid F1 | Test MAE | Test F1 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in runs.values():
        f1_key = "Non0_F1_score" if r["dataset"] == "mosi" else "F1_score"
        cells = []
        for s in ("valid", "test"):
            m = r[s]["normal"]
            cells.extend([f"{m['MAE']:.4f}", "—" if m[f1_key] is None else f"{100*m[f1_key]:.2f}"])
        lines.append("| " + " | ".join(map(str, [r["dataset"], r["backbone_mode"], r["variant"], r["seed"], *cells]))+" |")
    with atomic_target(root/"stage1_summary.md") as dest:
        dest.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", "--outputs", type=Path, default=ROOT/"outputs")
    p.add_argument("--backbone-mode", choices=["lora", "frozen"], default="lora")
    args = p.parse_args()
    summary = summarize(args.output_dir, args.backbone_mode)
    print(f"{summary['status']} ({summary['completed_runs']} completed runs)")


if __name__ == "__main__":
    main()
