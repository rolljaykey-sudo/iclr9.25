"""Aggregate committed, matched Stage 1.5 runs. Only validation drives the decision."""
from statistics import mean, stdev

from . import stage15_io as io
from . import stage15_router as routing
from .runtime import atomic_target, write_json

GOALS = {
    "mosi": dict(valid_mae=.49, test_mae=.54, f1=.90, gain=.010, shuffle=.005),
    "sims": dict(valid_mae=.34, test_mae=.33, f1=.80, gain=.005, shuffle=.003),
}


def metrics_row(report, dataset, router=False):
    natural = report["normal" if router else "natural"]
    row = {"mae": natural["selection_mae"], "f1": natural["Non0_F1_score" if dataset == "mosi" else "F1_score"],
           "corr": natural["Corr"]}
    if router:
        row.update(shuffle=report["shuffle_delta_mae"], spearman=report["utility_correlation"]["mean_spearman"],
                   paired=report["paired_control_minus_normal"], gates=report["observed_gate_statistics"])
    if "oracle_mae" in report:
        row.update(oracle=report["oracle_mae"], identity_override_max_diff=report["identity_override_max_diff"])
    return row


def decision(dataset, valid):
    goals = GOALS[dataset]
    cells = ("G", "T", "G_cal", "P", "C")
    if not all(len(valid.get(name, {})) == len(io.SEEDS) for name in cells):
        return {"status": "pending"}
    rows = [[valid[name][str(seed)] for name in cells] for seed in io.SEEDS]
    gains = [min(g["mae"], t["mae"]) - c["mae"] for g,t,_,_,c in rows]
    checks = {
        "base_mae": mean(r[0]["mae"] for r in rows) <= goals["valid_mae"],
        "base_f1": all(r[0]["f1"] is not None for r in rows) and mean(r[0]["f1"] for r in rows) >= goals["f1"],
        "c_f1": all(r[-1]["f1"] is not None for r in rows) and mean(r[-1]["f1"] for r in rows) >= goals["f1"],
        "c_beats_stronger_g_t": mean(gains) >= goals["gain"] and sum(x > 0 for x in gains) >= 2,
        "c_beats_static_calibration": mean(r[2]["mae"] - r[4]["mae"] for r in rows) > 0,
        "c_beats_pairwise": mean(r[3]["mae"] - r[4]["mae"] for r in rows) > 0,
        "c_beats_shuffle": (mean(r[4]["shuffle"] for r in rows) >= goals["shuffle"]
                            and sum(r[4]["shuffle"] > 0 for r in rows) >= 2),
        "utility_rank": all(r[4]["spearman"] is not None for r in rows)
                        and mean(r[4]["spearman"] for r in rows) >= .10,
    }
    return {"status": "go" if all(checks.values()) else "no-go", "checks": checks,
            "paired_gain_vs_stronger_g_t": gains}


def collect(dataset, joint=0.):
    rows = {"valid": {}, "test": {}}
    result = {"pilots": [], "goals": GOALS[dataset], "locked": None, "scores": rows, "decision": {"status":"pending"}}
    for mode in io.MODES:
        for head in io.HEADS:
            directory = io.base_dir(dataset, {"mode":mode, "head":head}, 1111)
            marker = directory/"complete.json"
            if marker.is_file():
                recipe = io.read(marker)["recipe"]
                info = io.check_base(dataset, recipe, 1111)
                if (recipe["mode"], recipe["head"]) != (mode, head):
                    raise ValueError(f"Pilot identity mismatch at {directory}")
                score = metrics_row(io.read(directory/"valid"/"report.json"), dataset)
                result["pilots"].append(dict(mode=mode, head=head, best_valid_mae=info["best_valid_mae"], **score))
    if not io.lock_path(dataset).is_file():
        return result
    lock = io.locked_recipe(dataset)
    result["locked"] = lock["recipe"]
    for seed in io.SEEDS:
        for variant in ("G", "T"):
            directory = io.base_dir(dataset, lock["recipe"], seed, variant)
            if not (directory/"complete.json").is_file():
                continue
            record = io.check_base(dataset, lock["recipe"], seed, variant)
            if record["recipe_key"] != lock["recipe_key"]:
                raise ValueError("Base summary mixes recipes")
            for split in rows:
                if split == "test":
                    marker = directory/"test"/"complete.json"
                    if not marker.is_file():
                        continue
                    if io.read(marker)["checkpoint_sha256"] != record["checkpoint_sha256"]:
                        raise ValueError("Test summary mixes base checkpoints")
                score = metrics_row(io.read(directory/split/"report.json"), dataset)
                rows[split].setdefault(variant, {})[str(seed)] = score
    # Include paired router scores only after verifying the complete validation grid.
    ready = all((routing.run_dir(dataset, v, s, joint)/"valid"/"report.json").is_file()
                for v in routing.VARIANTS for s in io.SEEDS)
    if ready:
        identities = routing.require_router_grid(dataset, lock, joint)
        for (seed, variant), identity in identities.items():
            directory = routing.run_dir(dataset, variant, seed, joint)
            for split in rows:
                if (directory/split/"report.json").is_file():
                    report = routing._validate_completion(directory, split, identity)
                    rows[split].setdefault(variant, {})[str(seed)] = metrics_row(report, dataset, router=True)
    result["decision"] = decision(dataset, rows["valid"])
    return result


def write_summary(joint=0.):
    result = {d: collect(d,joint) for d in io.DATASETS}
    lines = ["# CoMoR Stage 1.5", "", "Decisions use the three paired validation seeds. "
             "Test metrics appear only after explicit release.", ""]
    for dataset, info in result.items():
        lines.extend([f"## {dataset.upper()} · {info['decision']['status']}", "",
                      "| Screening candidate | Valid MAE | Four-corner oracle MAE |",
                      "|---|---:|---:|"])
        for p in info["pilots"]:
            lines.append(f"| {p['mode']} / {p['head']} | {p['best_valid_mae']:.5f} | {p['oracle']:.5f} |")
        if info["locked"]:
            lines.extend(["", f"Locked recipe: {info['locked']['mode']} / {info['locked']['head']}."])
        lines.extend(["", "| Split | Model | Seeds | MAE (mean ± sample SD) | F1 | Corr | Shuffle ΔMAE | Gate–utility ρ |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for split, variants in info["scores"].items():
            for variant, table in variants.items():
                records = list(table.values())
                def average(key):
                    values = [r.get(key) for r in records]
                    return f"{mean(values):.4f}" if all(v is not None for v in values) else "—"
                sd = f" ± {stdev(r['mae'] for r in records):.4f}" if len(records)>1 else ""
                lines.append(f"| {split} | {variant} | {len(records)} | {average('mae')}{sd} | "
                             f"{average('f1')} | {average('corr')} | {average('shuffle')} | {average('spearman')} |")
        for name, passed in info["decision"].get("checks", {}).items():
            lines.append(f"\n- {name}: {'pass' if passed else 'fail'}")
        lines.append("")
    stem = "stage15_summary" if joint == 0 else f"stage15_summary_joint_{joint!r}"
    write_json(io.checked(io.ROOT/f"{stem}.json"), result)
    with atomic_target(io.checked(io.ROOT/f"{stem}.md")) as path:
        path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result
