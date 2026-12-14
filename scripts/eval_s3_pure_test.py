#!/usr/bin/env python3
"""Held-out 4-dataset test evaluation across Stage 2, Stage 3_mid, Combo 1, and Combo 2.

Evaluates locked validation-selected checkpoints and out-of-fold readout fits:
- No training or parameter refitting is performed on the test split.
- Scores every version with the shared MMSA metric implementation (`comor_v2.stage3.evaluation.scores`).
- Writes test caches and reports under `outputs_stage3_pure/test_eval/` and
  `outputs_stage3_pure/test_summary.{md,json}`.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import fcntl
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comor_v2.stage3 import analysis, data as s3data, evaluation, protocol, readout as legacy, training as s3training
from comor_v2.stage3.backends import load_tokenizer
from comor_v2.stage3_pure import DATASETS, MID, ROOT, datasets_arg
from comor_v2.stage3_pure.model import build_model as build_pure_model
from comor_v2.stage3_pure.probe import _predict as predict_probe_v2, load_probe_v2
from comor_v2.stage3_pure import readout as pure_readout
from comor_v2.stage3_pure.training import MICROBATCH, predict_rows as predict_pure_rows
from scripts.eval_s3_mid_test import ensure_test_probe, open_test_view

BACKBONE = "qwen25_7b"
TEST_OUT = ROOT / "test_eval"


@contextmanager
def cluster_claim(path: Path, *, blocking: bool = False):
    """POSIX F_SETLK byte-range lock propagated cluster-wide across GPFS nodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.lockf(lock.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except OSError as exc:
            if not blocking and exc.errno in (errno.EACCES, errno.EAGAIN):
                yield False
                return
            raise
        try:
            yield True
        finally:
            fcntl.lockf(lock.fileno(), fcntl.LOCK_UN)


def load_test_probe_npz(path: Path, expected_ids: np.ndarray) -> dict[str, np.ndarray]:
    keys = ("ids", "probabilities", "presence", "quality")
    with np.load(path, allow_pickle=False) as raw:
        data = {k: raw[k] for k in keys}
    return legacy.align(data, expected_ids)


def ensure_probe_v2_test(ds: str, device: torch.device) -> Path:
    out_path = TEST_OUT / "probes_v2" / ds / "test.npz"
    if out_path.is_file():
        return out_path
    part = open_test_view(ds, "probe")
    model, stats = load_probe_v2(ds, device)
    preds = predict_probe_v2(model, part, range(len(part.ids)), stats, device)
    s3data.save_npz(out_path, ids=np.asarray(part.ids, dtype=str), **preds)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


def infer_combo2_seed_test(ds: str, seed: int, device: torch.device) -> Path:
    out_path = TEST_OUT / "onepass_v2" / ds / "deploy" / str(seed) / "test.npz"
    if out_path.is_file():
        return out_path
    ckpt_dir = ROOT / "onepass_v2" / ds / "deploy" / str(seed)
    note = protocol.read_json(ckpt_dir / "fit.json")
    ckpt_path = ckpt_dir / "checkpoint.pt"
    if protocol.file_hash(ckpt_path) != note["sha256"]["checkpoint.pt"]:
        raise ValueError(f"Combo 2 checkpoint digest mismatch: {ckpt_path}")
    test_g = open_test_view(ds, "G")
    tokenizer = load_tokenizer(BACKBONE)
    bundle = s3training._load(ckpt_path)
    model = build_pure_model(ds, device).eval()
    s3training._restore(model, bundle["weights"])
    loader = s3data.make_loader(
        test_g, bundle["statistics"], None, tokenizer, BACKBONE,
        protocol.DATASETS[ds]["profile"], seed=seed, batch_size=MICROBATCH,
    )
    rows = predict_pure_rows(model, loader)
    if list(rows["ids"]) != list(test_g.ids):
        raise ValueError(f"Combo 2 test ID order mismatch for {ds}/{seed}")
    s3data.save_npz(out_path, **rows)
    del model, bundle
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


def _test_rows(fits: dict, table: dict, ds: str) -> dict[str, np.ndarray]:
    ids = legacy.checked_ids(table["ids"])
    table = pure_readout._prepare(table)
    z = pure_readout.column(table, "z")
    if z.shape != ids.shape or len(table["G"]) != len(ids) or (np.abs(z) > 1.000001).any():
        raise ValueError("Misaligned test rows or labels outside normalized range")
    rows = {"ids": ids, "z": z, "presence": np.asarray(table["presence"])}
    plan = evaluation.gate_permutations(ids, rows["presence"], ds, "test")
    rows["gate_donors"] = plan
    for name in pure_readout.METHODS:
        if name not in pure_readout.ROUTERS:
            rows[name] = pure_readout.predict(fits, name, table)[0]
    x = pure_readout._standardize(table, fits["preprocessing"])
    for name in pure_readout.ROUTERS:
        data = pure_readout._inputs(name, table, x, fits["models"])
        model = fits["models"][name]
        rows[name], gates = pure_readout._route(model, data)
        rows[name + "_gate"] = gates
        rows[name + "_mean"] = pure_readout._apply(data, np.asarray(model["train_mean_gate"]))
        rows[name + "_shuffle"] = pure_readout._apply(data, gates[plan])
    w = fits["models"]["U_four"]["w"]
    shift = rows["U_four"] - (rows["G"] + w * (rows["T"] - rows["G"]))
    for tag, offset in (("raw", 0.0), ("translated", shift)):
        t, g = rows["T"] + offset, rows["G"] + offset
        et, eg = evaluation.prepare_errors(ds, z, t), evaluation.prepare_errors(ds, z, g)
        rows[f"{tag}_endpoint_oracle"] = np.where(et < eg, t, g)
        rows[f"{tag}_segment_oracle"] = np.clip(z, np.minimum(t, g), np.maximum(t, g))
    return rows


def evaluate_pure_test(fits: dict, test_tables: list[dict], ds: str, *, conflict: np.ndarray | None = None):
    rows = {}
    for seed, table in zip(protocol.SEEDS, test_tables, strict=True):
        output = _test_rows(fits, table, ds)
        if rows and any(not np.array_equal(rows[str(protocol.SEEDS[0])][k], output[k])
                        for k in ("ids", "presence", "z")):
            raise ValueError("Seeds disagree on test IDs, labels, or presence")
        rows[str(seed)] = output
    n = len(rows[str(protocol.SEEDS[0])]["ids"])
    report = pure_readout._summary(fits, ds, rows, np.ones(n, dtype=bool))
    report["conflict"] = None
    if conflict is not None:
        report["conflict"] = pure_readout._summary(fits, ds, rows, np.asarray(conflict, dtype=bool))
    report.update(
        dataset=ds, split="test", prediction_units="normalized",
        seeds=list(protocol.SEEDS), bootstrap_draws=5000, shuffle_repetitions=evaluation.REPEATS,
    )
    return rows, report


def sims_test_conflict(ids: np.ndarray, z: np.ndarray) -> np.ndarray:
    with open(protocol.DATASETS["sims"]["path"], "rb") as stream:
        raw = pickle.load(stream)["test"]
    aligned = legacy.align(
        dict(ids=np.asarray(raw["id"], dtype=str),
             m=np.asarray(raw["regression_labels"], dtype=np.float64),
             t=np.asarray(raw["regression_labels_T"], dtype=np.float64)),
        ids,
    )
    if not np.allclose(aligned["m"], z, atol=1e-5):
        raise ValueError("SIMS test labels disagree with raw archive")
    return (aligned["t"] * z < 0) | (np.abs(aligned["t"] - z) >= 0.4)


def score_three_seeds(ds: str, z: np.ndarray, per_seed_preds: list[np.ndarray]) -> tuple[dict, np.ndarray]:
    per_seed = [evaluation.scores(ds, z, p) for p in per_seed_preds]
    errors = np.stack([evaluation.prepare_errors(ds, z, p) for p in per_seed_preds])
    agg = dict(
        native_mae=float(np.mean([m["native_mae"] for m in per_seed])),
        normalized_mae=float(np.mean([m["normalized_mae"] for m in per_seed])),
        seed_sd_native_mae=float(np.std([m["native_mae"] for m in per_seed], ddof=1)),
        native_metrics=analysis._mean([m["native_metrics"] for m in per_seed]),
    )
    return agg, errors


def load_dual7b_test(ds: str, ids: np.ndarray, z: np.ndarray) -> tuple[dict, np.ndarray]:
    scale = evaluation.scale_for(ds)
    preds = []
    for seed in protocol.SEEDS:
        if ds in ("mosi", "sims"):
            path = analysis._stage2_file("four_dataset", f"{ds}/test/{seed}/predictions.npz")
        else:
            path = analysis._stage2_file(f"{ds}/evaluation/test/{seed}", "predictions.npz")
        with np.load(path, allow_pickle=False) as raw:
            rec = legacy.align(
                {"ids": raw["ids"], "labels": raw["labels"],
                 "p": raw[evaluation.ARCHIVED_U + "/prediction"]},
                ids,
            )
        if not np.allclose(rec["labels"], z * scale, atol=1e-4):
            raise ValueError(f"Stage 2 Dual-7B test labels disagree on {ds}/{seed}")
        preds.append(rec["p"] / scale)
    return score_three_seeds(ds, z, preds)


def load_mid14_test(ds: str, ids: np.ndarray, z: np.ndarray) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    names = ("T", "G", "G_cal", "S_static", "U_four", "R_anchor")
    by_name = {k: [] for k in names}
    for seed in protocol.SEEDS:
        path = MID / ds / "evaluation" / "test" / str(seed) / "predictions.npz"
        with np.load(path, allow_pickle=False) as raw:
            rec = legacy.align({k: raw[k] for k in ("ids", "z", *names)}, ids)
        if not np.allclose(rec["z"], z, atol=1e-6):
            raise ValueError(f"Mid14 test labels disagree on {ds}/{seed}")
        for k in names:
            by_name[k].append(rec[k])
    metrics, errors = {}, {}
    for k in names:
        metrics[k], errors[k] = score_three_seeds(ds, z, by_name[k])
    return metrics, errors


def evaluate_dataset_all_versions(ds: str, device: torch.device) -> Path:
    report_path = TEST_OUT / "reports" / f"{ds}.json"
    if report_path.is_file():
        return report_path

    test_t = open_test_view(ds, "T")
    ids = np.asarray(test_t.ids, dtype=str)
    scale = evaluation.scale_for(ds)
    z = np.asarray(test_t.labels, dtype=np.float64).reshape(-1) / scale
    conflict = sims_test_conflict(ids, z) if ds == "sims" else None

    probe_v1_path = ensure_test_probe(ds, device)
    probe_v2_path = ensure_probe_v2_test(ds, device)
    probe_v1 = dict(load_test_probe_npz(probe_v1_path, ids), z=z)
    probe_v2 = dict(load_test_probe_npz(probe_v2_path, ids), z=z)

    # 1. Historical baselines (canonical MMSA scoring)
    dual7b_metrics, dual7b_err = load_dual7b_test(ds, ids, z)
    mid14_metrics, mid14_err = load_mid14_test(ds, ids, z)

    # 2. Combo 1 (archived Mid14+Split4 endpoints + Probe v1/v2 + Pure C+U routers)
    mid_tables_v1, mid_tables_v2 = [], []
    for seed in protocol.SEEDS:
        ep_path = MID / ds / "deploy" / str(seed) / "test.npz"
        with np.load(ep_path, allow_pickle=False) as ep_raw:
            ep = legacy.align({k: ep_raw[k] for k in ("ids", *legacy.FIELDS)}, ids)
        mid_tables_v1.append(dict(probe_v1, **{k: ep[k] for k in legacy.FIELDS}))
        mid_tables_v2.append(dict(probe_v2, **{k: ep[k] for k in legacy.FIELDS}))

    fits_c1_v1 = protocol.read_json(ROOT / "combo1" / ds / "v1" / "fits.json")
    fits_c1_v2 = protocol.read_json(ROOT / "combo1" / ds / "v2" / "fits.json")
    rows_c1_v1, rep_c1_v1 = evaluate_pure_test(fits_c1_v1, mid_tables_v1, ds, conflict=conflict)
    rows_c1_v2, rep_c1_v2 = evaluate_pure_test(fits_c1_v2, mid_tables_v2, ds, conflict=conflict)

    # 3. Combo 2 (locked PureOnePassModel endpoints + Probe v2 + Pure C+U routers)
    c2_tables = []
    for seed in protocol.SEEDS:
        ep_path = infer_combo2_seed_test(ds, seed, device)
        with np.load(ep_path, allow_pickle=False) as ep_raw:
            ep = legacy.align({k: ep_raw[k] for k in ("ids", *legacy.FIELDS)}, ids)
        c2_tables.append(dict(probe_v2, **{k: ep[k] for k in legacy.FIELDS}))

    fits_c2_v2 = protocol.read_json(ROOT / "onepass_v2" / ds / "readouts" / "fits.json")
    rows_c2_v2, rep_c2_v2 = evaluate_pure_test(fits_c2_v2, c2_tables, ds, conflict=conflict)

    # Save per-seed test prediction npz files
    for tag, rows_bundle in (("combo1_v1", rows_c1_v1), ("combo1_v2", rows_c1_v2), ("combo2_v2", rows_c2_v2)):
        out_dir = TEST_OUT / tag / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for seed in protocol.SEEDS:
            s3data.save_npz(out_dir / f"test_{seed}.npz", **rows_bundle[str(seed)])

    # Cross-version paired bootstrap comparisons (positive = candidate improves over baseline)
    def err_matrix(rows_bundle, method):
        return np.stack([
            evaluation.prepare_errors(ds, z, rows_bundle[str(seed)][method])
            for seed in protocol.SEEDS
        ])

    c1_u4_err = err_matrix(rows_c1_v2, "U4_R_CU")
    c1_sr_err = err_matrix(rows_c1_v2, "S_R_U" if ds == "mosi" else "S_R_CU")
    c2_u4_err = err_matrix(rows_c2_v2, "U4_R_CU")
    c2_dg_err = err_matrix(rows_c2_v2, "DG_R_CU")

    cross_diffs = {
        "Combo1_U4_R_CU over Mid14_R_anchor": mid14_err["R_anchor"] - c1_u4_err,
        "Combo1_U4_R_CU over Mid14_U_four": mid14_err["U_four"] - c1_u4_err,
        "Combo1_U4_R_CU over Mid14_S_static": mid14_err["S_static"] - c1_u4_err,
        "Combo1_U4_R_CU over Dual7B_U_four": dual7b_err - c1_u4_err,
        "Combo2_U4_R_CU over Mid14_R_anchor": mid14_err["R_anchor"] - c2_u4_err,
        "Combo2_U4_R_CU over Mid14_U_four": mid14_err["U_four"] - c2_u4_err,
        "Combo2_U4_R_CU over Mid14_S_static": mid14_err["S_static"] - c2_u4_err,
        "Combo2_U4_R_CU over Dual7B_U_four": dual7b_err - c2_u4_err,
        "Combo2_U4_R_CU over Combo1_U4_R_CU": c1_u4_err - c2_u4_err,
        "Combo1_SR over Mid14_S_static": mid14_err["S_static"] - c1_sr_err,
        "Combo2_DG_R_CU over Mid14_R_anchor": mid14_err["R_anchor"] - c2_dg_err,
    }

    payload = {
        "dataset": ds,
        "split": "test",
        "n": int(len(ids)),
        "scale": float(scale),
        "baselines": {
            "Dual7B_U_four": dual7b_metrics,
            **{"Mid14_" + k: v for k, v in mid14_metrics.items()},
        },
        "combo1_v1": rep_c1_v1,
        "combo1_v2": rep_c1_v2,
        "combo2_v2": rep_c2_v2,
        "cross_version_paired_normalized": analysis.paired(ids, cross_diffs),
        "latency_combo2": protocol.read_json(ROOT / "onepass_v2" / ds / "profile.json")["median_ratio"],
        "latency_mid14": protocol.read_json(MID / ds / "costs" / "profile.json")["median_ratio"],
    }
    protocol.atomic_json(report_path, payload)
    return report_path


def _fmt_metric_row(label: str, entry: dict, english: bool) -> str:
    mae = entry["native_mae"]
    sd = entry["seed_sd_native_mae"]
    nm = entry["native_metrics"]
    if english:
        return (f"| {label} | {mae:.5f} ± {sd:.4f} | {nm['Corr']:.4f} | "
                f"{100*nm['Non0_acc_2']:.2f} | {100*nm['Non0_F1_score']:.2f} | "
                f"{100*nm['Has0_acc_2']:.2f} | {100*nm['Has0_F1_score']:.2f} | "
                f"{100*nm['Mult_acc_7']:.2f} |")
    return (f"| {label} | {mae:.5f} ± {sd:.4f} | {nm['Corr']:.4f} | "
            f"{100*nm['Mult_acc_2']:.2f} | {100*nm['F1_score']:.2f} | "
            f"{100*nm['Mult_acc_3']:.2f} | {100*nm['Mult_acc_5']:.2f} |")


def publish_test_summary() -> None:
    with cluster_claim(TEST_OUT / ".summary.lock", blocking=True):
        reports = {}
        for ds in DATASETS:
            p = TEST_OUT / "reports" / f"{ds}.json"
            if p.is_file():
                reports[ds] = protocol.read_json(p)
        lines = [
            "# Held-Out Test Summary Across Earlier Prototypes",
            "",
            "- Checkpoints and readout parameters are locked from training/validation splits without test-set refitting.",
            "- All models are scored with `comor_v2.stage3.evaluation.scores` (including `[-1, 1]` clipping and standard thresholds on CH-SIMS / CH-SIMS v2).",
            "- Three deployment seeds (`1111, 2222, 3333`), 5,000-draw paired source-video bootstrap 95% confidence intervals.",
            "",
            "## Test MAE Overview (Native Scale ↓)",
            "",
            "| Dataset | Dual-7B (`2×7B`) | Stage 3_mid Static (`S_static` / `U_four`) | Stage 3_mid Best (`R_anchor`) | Combo 1 Main (`U4_R_CU`) | Combo 2 Main (`U4_R_CU`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for ds in DATASETS:
            if ds not in reports:
                continue
            r = reports[ds]
            b = r["baselines"]
            st_best = min(b["Mid14_S_static"]["native_mae"], b["Mid14_U_four"]["native_mae"])
            c1 = r["combo1_v2"]["methods"]["U4_R_CU"]["native_mae"]
            c2 = r["combo2_v2"]["methods"]["U4_R_CU"]["native_mae"]
            lines.append(
                f"| {ds.upper()} (n={r['n']}) | {b['Dual7B_U_four']['native_mae']:.5f} | "
                f"{st_best:.5f} | {b['Mid14_R_anchor']['native_mae']:.5f} | "
                f"{c1:.5f} | {c2:.5f} |"
            )
        lines.append("")

        for ds in DATASETS:
            if ds not in reports:
                continue
            r = reports[ds]
            scale = r["scale"]
            english = ds in ("mosi", "mosei")
            lines.extend([
                f"## {ds.upper()} Official Test (n={r['n']})",
                "",
                f"- RTX 3090 Latency vs Dual-7B: Mid14 B1 `{r['latency_mid14']['1']:.4f}×` -> Combo 2 B1 `{r['latency_combo2']['1']:.4f}×` (B4 `{r['latency_combo2']['4']:.4f}×`)",
                "",
            ])
            if english:
                lines.extend([
                    "| Version / Method | MAE ± SD ↓ | Corr ↑ | Non0 Acc2 (%) ↑ | Non0 F1 (%) ↑ | Has0 Acc2 (%) ↑ | Has0 F1 (%) ↑ | Acc7 (%) ↑ |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ])
            else:
                lines.extend([
                    "| Version / Method | MAE ± SD ↓ | Corr ↑ | Acc2 (%) ↑ | F1 (%) ↑ | Acc3 (%) ↑ | Acc5 (%) ↑ |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ])
            b = r["baselines"]
            lines.append(_fmt_metric_row("Stage 2 Dual-7B (`U_four`)", b["Dual7B_U_four"], english))
            for k in ("T", "G", "S_static", "U_four", "R_anchor"):
                lines.append(_fmt_metric_row(f"Stage 3_mid `{k}`", b["Mid14_" + k], english))
            for k in ("S_R_C", "S_R_U", "S_R_CU", "U4_R_C", "U4_R_U", "U4_R_CU", "DG_R_CU"):
                lines.append(_fmt_metric_row(f"Combo 1 `{k}`", r["combo1_v2"]["methods"][k], english))
            for k in ("T", "G", "S_static", "U_four", "S_R_C", "S_R_U", "S_R_CU", "U4_R_C", "U4_R_U", "U4_R_CU", "DG_R_CU"):
                lines.append(_fmt_metric_row(f"Combo 2 `{k}`", r["combo2_v2"]["methods"][k], english))
            lines.extend([
                "",
                "| Cross-Version Paired Gain on Official Test (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |",
                "|---|---:|---:|",
            ])
            for cname, cval in r["cross_version_paired_normalized"].items():
                mean_nat = cval["mean"] * scale
                ci = cval["ci95"]
                ci_str = f"[{ci[0]*scale:+.5f}, {ci[1]*scale:+.5f}]" if ci else "—"
                lines.append(f"| {cname} | {mean_nat:+.5f} {ci_str} | {cval['positive_seeds']}/3 |")
            lines.append("")

        summary_payload = {
            "split": "test",
            "complete": all(ds in reports for ds in DATASETS),
            "datasets": reports,
        }
        protocol.atomic_json(ROOT / "test_summary.json", summary_payload)
        with s3data.atomic_binary(ROOT / "test_summary.md") as stream:
            stream.write(("\n".join(lines) + "\n").encode("utf-8"))


def plan_test_tasks(datasets: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    tasks: dict[str, tuple[str, ...]] = {}
    for ds in datasets:
        p_key = f"{ds}/probe_v2"
        dep_keys = tuple(f"{ds}/combo2_deploy/{s}" for s in protocol.SEEDS)
        tasks[p_key] = ()
        for dk in dep_keys:
            tasks[dk] = ()
        tasks[f"{ds}/evaluate"] = (p_key, *dep_keys)
    return tasks


def marker_for(key: str) -> Path:
    parts = key.split("/")
    ds, kind = parts[0], parts[1]
    if kind == "probe_v2":
        return TEST_OUT / "probes_v2" / ds / "test.npz"
    if kind == "combo2_deploy":
        return TEST_OUT / "onepass_v2" / ds / "deploy" / parts[2] / "test.npz"
    return TEST_OUT / "reports" / f"{ds}.json"


def run_test_worker(datasets: tuple[str, ...], device: torch.device) -> None:
    tasks = plan_test_tasks(datasets)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    while True:
        pending = [k for k in tasks if not marker_for(k).is_file()]
        if not pending:
            break
        for key in pending:
            if not all(marker_for(parent).is_file() for parent in tasks[key]):
                continue
            lock_path = TEST_OUT / "claims" / (key.replace("/", "-") + ".lock")
            with cluster_claim(lock_path) as owned:
                if not owned or marker_for(key).is_file():
                    continue
                print(f"[{gpu_name}] starting test:{key}", flush=True)
                parts = key.split("/")
                ds, kind = parts[0], parts[1]
                if kind == "probe_v2":
                    ensure_probe_v2_test(ds, device)
                elif kind == "combo2_deploy":
                    infer_combo2_seed_test(ds, int(parts[2]), device)
                else:
                    evaluate_dataset_all_versions(ds, device)
                    publish_test_summary()
                print(f"[{gpu_name}] committed test:{key}", flush=True)
                break
        else:
            time.sleep(2)
    publish_test_summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=datasets_arg, default="mosi,sims,simsv2,mosei")
    args = parser.parse_args()
    run_test_worker(args.datasets, s3training._device())


if __name__ == "__main__":
    main()
