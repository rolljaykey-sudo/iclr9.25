"""Human unimodal labels are opened only by this test-set analysis, after selection."""
import json
import pickle
from pathlib import Path

import numpy as np

from .evaluation import _index, _read_csv, _score_rows, native_errors, paired_video_interval, write_json


def _groups(t, a, v):
    if 0 in (t, a, v):
        return ("neutral_present",)
    if t == a == v:
        return ("unanimous",)
    if a == v:
        return ("av_against_text",)
    return ("single_source_deviation", "audio_only_deviates" if a != t else "vision_only_deviates")


def _ids(raw_ids):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v)
            for v in np.asarray(raw_ids).reshape(-1)]


def report_sims(data_path, test_dir, shuffles=20):
    test_dir = Path(test_dir)
    if test_dir.name != "test":
        raise ValueError("Manual unimodal labels are reserved for post-selection test analysis")
    normal = _index(_read_csv(test_dir/"normal_predictions.csv"))
    with Path(data_path).open("rb") as f:
        batch = pickle.load(f)["test"]
    annotation_ids = _ids(batch["id"])
    labels = np.asarray(batch["regression_labels"]).reshape(-1)
    labels_avt = np.stack([np.asarray(batch[f"regression_labels_{m}"]).reshape(-1) for m in "TAV"], axis=1)
    if set(annotation_ids) != set(normal) or len(annotation_ids) != len(normal):
        raise ValueError("CH-SIMS post-hoc IDs do not match the full test split")
    if labels_avt.shape != (len(normal), 3) or not np.isfinite(labels_avt).all():
        raise ValueError("Invalid manual sentiment labels")
    names = ("av_against_text", "single_source_deviation", "audio_only_deviates", "vision_only_deviates",
             "unanimous", "neutral_present")
    groups = {k: [] for k in names}
    for i, label, signs in zip(annotation_ids, labels, np.sign(labels_avt)):
        if not np.isclose(label, float(normal[i]["label"]), atol=1e-6, rtol=0):
            raise ValueError(f"CH-SIMS label mismatch for {i}")
        for k in _groups(*signs):
            groups[k].append(i)
    del batch
    mean = _index(_read_csv(test_dir/"mean_gate_predictions.csv"))
    shuffled = [_index(_read_csv(test_dir/f"shuffle_{n:02d}.csv")) for n in range(shuffles)]
    if any(set(s) != set(normal) for s in [mean, *shuffled]):
        raise ValueError("Incomplete post-hoc inference conditions")
    report = {"split": "test", "source": "manual regression_labels_T/A/V; strict native nonzero polarity",
              "groups": {}}
    for name, ids in groups.items():
        result = {"n": len(ids), "videos": len({i.split("$_$")[0] for i in ids}), "test_ids": ids}
        if ids:
            normal_metrics = _score_rows([normal[i] for i in ids], "sims")
            result["normal"] = normal_metrics
            fixed_metrics = _score_rows([mean[i] for i in ids], "sims")
            result["mean_gate"] = fixed_metrics
            # Use the original whole-split donor assignments, retaining clip pairing.
            measures = [native_errors([s[i] for i in ids], "sims") for s in shuffled]
            changes = np.mean(measures, axis=0) - native_errors([normal[i] for i in ids], "sims")
            paired = paired_video_interval(ids, changes)
            result["shuffle_delta_mae"] = paired["mean"]
            result["shuffle_paired_by_video"] = paired
        report["groups"][name] = result
    write_json(test_dir/"posthoc_sims.json", report)
    return report


def compare_sims_groups(test_dir, g_test_dir, reference_checkpoint):
    """Once matched G exists, compare both checkpoints on identical annotated clips."""
    annotations = json.loads((test_dir/"posthoc_sims.json").read_text())
    estimates = {}
    dynamic = _index(_read_csv(test_dir/"normal_predictions.csv"))
    fixed = _index(_read_csv(g_test_dir/"normal_predictions.csv"))
    for name, details in annotations["groups"].items():
        ids = details["test_ids"]
        if not ids:
            estimates[name] = {"n": 0, "videos": 0, "mean": None, "ci95": None}
            continue
        changes = native_errors([fixed[i] for i in ids], "sims") - native_errors([dynamic[i] for i in ids], "sims")
        estimates[name] = paired_video_interval(ids, changes)
    write_json(test_dir/"posthoc_sims_paired.json",
               {"split":"test", "contrast":"G MAE minus dynamic MAE",
                "reference_checkpoint_sha256": reference_checkpoint, "groups":estimates})
