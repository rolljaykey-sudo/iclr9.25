#!/usr/bin/env python3
"""Held-out 4-dataset test evaluation for CoMoR-OnePass against internal baselines.

Evaluates locked validation-selected checkpoints and out-of-fold readout fits without
retraining or refitting on the test split:
- Requires completed `valid` and `profile` receipts for all four datasets in `outputs_stage3_v3/onepass_v3/`.
- Scores all model variants with the shared MMSA metric implementation (`comor_v2.stage3.evaluation.scores`).
- Writes test predictions and summaries under `outputs_stage3_v3/test_eval/` and
  `outputs_stage3_v3/test_summary.{md,json}`.
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys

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
from comor_v2.stage3_pure import ROOT as PURE_ROOT
from comor_v2.stage3_v3 import DATASETS, ROLES, datasets_arg
from comor_v2.stage3_v3.model import build_model as build_v3_model, make_collator as make_v3_collator
from comor_v2.stage3_v3 import readout as v3_readout
from comor_v2.stage3_v3.runner import BACKBONE, OUT as V3_OUT
from comor_v2.stage3_v3.training import MICROBATCH, predict_rows as predict_v3_rows
from scripts.eval_s3_mid_test import open_test_view
from scripts.eval_s3_pure_test import load_dual7b_test, load_mid14_test, sims_test_conflict

V3_TEST_ROOT = protocol.PROJECT / "outputs_stage3_v3"
TEST_OUT = V3_TEST_ROOT / "test_eval"


def verify_v3_valid_sealed() -> None:
    if not (V3_OUT / "protocol.json").is_file():
        raise RuntimeError("Missing sealed v3 protocol.json")
    for ds in DATASETS:
        for req in ("report.json", "profile.json", "readouts/fits.json"):
            if not (V3_OUT / ds / req).is_file():
                raise RuntimeError(f"Refusing Test evaluation before {ds}/{req} is sealed")
        for seed in protocol.SEEDS:
            cdir = V3_OUT / ds / "deploy" / str(seed)
            note = protocol.read_json(cdir / "fit.json")
            ckpt = cdir / "checkpoint.pt"
            if not ckpt.is_file() or protocol.file_hash(ckpt) != note["sha256"]["checkpoint.pt"]:
                raise RuntimeError(f"Unverified v3 deployment checkpoint: {ckpt}")


def infer_v3_seed_test(ds: str, seed: int, device: torch.device) -> Path:
    out_path = TEST_OUT / "onepass_v3" / ds / "deploy" / str(seed) / "test.npz"
    if out_path.is_file():
        return out_path
    ckpt_dir = V3_OUT / ds / "deploy" / str(seed)
    note = protocol.read_json(ckpt_dir / "fit.json")
    ckpt_path = ckpt_dir / "checkpoint.pt"
    if protocol.file_hash(ckpt_path) != note["sha256"]["checkpoint.pt"]:
        raise ValueError(f"OnePass v3 checkpoint digest mismatch: {ckpt_path}")
    test_g = open_test_view(ds, "G")
    tokenizer = load_tokenizer(BACKBONE)
    profile_name = protocol.DATASETS[ds]["profile"]
    collate = make_v3_collator(tokenizer, profile_name)
    bundle = s3training._load(ckpt_path)
    model = build_v3_model(ds, device).eval()
    try:
        s3training._restore(model, bundle["weights"])
        loader = s3data.make_loader(
            test_g, bundle["statistics"], None, tokenizer, BACKBONE,
            profile_name, seed=seed, batch_size=MICROBATCH, collator=collate,
        )
        rows = predict_v3_rows(model, loader)
    finally:
        del model, bundle
        gc.collect()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
    if list(rows["ids"]) != list(test_g.ids):
        raise ValueError(f"OnePass v3 test ID order mismatch for {ds}/{seed}")
    s3data.save_npz(out_path, **rows)
    return out_path


def _v3_test_rows(fit: dict, table: dict, ds: str) -> dict[str, np.ndarray]:
    pred, weights = v3_readout.predict_readout(fit, table)
    ids = legacy.checked_ids(table["ids"])
    z = v3_readout._labels(table, len(ids))
    presence = np.asarray(table["presence"], dtype=bool)
    if len(pred["T"]) != len(ids):
        raise ValueError("Test IDs and endpoint rows differ")
    scores = np.column_stack([pred[r] for r in ROLES])
    donors = evaluation.gate_permutations(ids, presence, ds, "test")
    pred[v3_readout.SHUFFLE] = (weights["R_CU"][donors] * scores[None, :, :]).sum(axis=2)
    for size, candidates in ((2, scores[:, [0, 3]]), (4, scores)):
        closest = np.argmin(np.abs(candidates - z[:, None]), axis=1)
        pred[f"Oracle_{size}_hard"] = candidates[np.arange(len(z)), closest]
        pred[f"Oracle_{size}_segment"] = np.clip(z, candidates.min(axis=1), candidates.max(axis=1))
    return dict(
        ids=ids, z=z, presence=presence, gate_donors=donors, **pred,
        **{k + "_weights": weights[k] for k in (v3_readout.STATIC, *v3_readout.ROUTERS, v3_readout.MEAN)},
    )


def _score_v3_subset(ds: str, rows: dict[str, dict], mask: np.ndarray) -> tuple[dict, dict]:
    seeds = protocol.SEEDS
    scale = evaluation.scale_for(ds)
    names = (*v3_readout.LIVE, v3_readout.SHUFFLE, *v3_readout.ORACLES)
    errors, methods = {}, {}
    first = rows[str(seeds[0])]
    sub_ids = first["ids"][mask]
    for k in names:
        seed_errs, seed_metrics = [], []
        for r in rows.values():
            z_sub = r["z"][mask]
            reps = np.atleast_2d(r[k])[:, mask]
            seed_errs.append(scale * evaluation.prepare_errors(ds, z_sub, reps).mean(axis=0))
            scored = [evaluation.scores(ds, z_sub, p) for p in reps]
            seed_metrics.append(analysis._mean([m["native_metrics"] for m in scored]))
        e = np.stack(seed_errs)
        errors[k] = e
        by_seed = [float(row.mean()) for row in e]
        methods[k] = dict(
            native_mae=float(e.mean()),
            normalized_mae=float(e.mean() / scale),
            seed_sd_native_mae=float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0.0,
            native_metrics=analysis._mean(seed_metrics),
            by_seed_native_mae={str(s): v for s, v in zip(seeds, by_seed)},
        )
    contrasts = {f"{name} over {control}": errors[control] - errors[name]
                 for name in v3_readout.ROUTERS for control in (v3_readout.STATIC, *ROLES)}
    contrasts.update({f"R_CU over {k}": errors[k] - errors["R_CU"]
                      for k in ("R_C", "R_U", v3_readout.MEAN, v3_readout.SHUFFLE)})
    contrasts["Oracle_4_hard over Oracle_2_hard"] = errors["Oracle_2_hard"] - errors["Oracle_4_hard"]
    summary = dict(
        n=int(mask.sum()),
        videos=int(v3_readout._groups(sub_ids).max()) + 1,
        methods=methods,
        comparisons=analysis.paired(sub_ids, contrasts),
    )
    return summary, errors


def evaluate_dataset(ds: str, device: torch.device) -> dict:
    report_path = TEST_OUT / "reports" / f"{ds}.json"
    if report_path.is_file():
        return protocol.read_json(report_path)

    test_t = open_test_view(ds, "T")
    ids = np.asarray(test_t.ids, dtype=str)
    scale = evaluation.scale_for(ds)
    z = np.asarray(test_t.labels, dtype=np.float64).reshape(-1) / scale
    conflict = sims_test_conflict(ids, z) if ds == "sims" else None

    fit = protocol.read_json(V3_OUT / ds / "readouts" / "fits.json")
    rows = {}
    for seed in protocol.SEEDS:
        ep_path = infer_v3_seed_test(ds, seed, device)
        with np.load(ep_path, allow_pickle=False) as raw:
            table = {k: raw[k] for k in raw.files}
        if not np.array_equal(table["ids"], ids):
            raise ValueError(f"Misaligned v3 test IDs for {ds}/{seed}")
        table["z"] = z
        rows[str(seed)] = _v3_test_rows(fit, table, ds)
        out_dir = TEST_OUT / "onepass_v3" / ds / "readouts"
        out_dir.mkdir(parents=True, exist_ok=True)
        s3data.save_npz(out_dir / f"test_{seed}.npz", **rows[str(seed)])

    full_mask = np.ones(len(ids), dtype=bool)
    v3_summary, v3_native_err = _score_v3_subset(ds, rows, full_mask)
    v3_conflict = _score_v3_subset(ds, rows, conflict)[0] if conflict is not None else None

    # Load sealed historical & Combo 1/2 Test predictions for exact paired bootstrap contrasts
    dual7b_metrics, dual7b_norm_err = load_dual7b_test(ds, ids, z)
    mid14_metrics, mid14_norm_err = load_mid14_test(ds, ids, z)
    pure_test_rep = protocol.read_json(PURE_ROOT / "test_eval" / "reports" / f"{ds}.json")

    def load_pure_err_native(tag: str, method: str) -> np.ndarray:
        errs = []
        for seed in protocol.SEEDS:
            p = PURE_ROOT / "test_eval" / tag / ds / f"test_{seed}.npz"
            with np.load(p, allow_pickle=False) as d:
                rec = legacy.align({"ids": d["ids"], "p": d[method]}, ids)
            errs.append(scale * evaluation.prepare_errors(ds, z, rec["p"]))
        return np.stack(errs)

    c1_u4_err = load_pure_err_native("combo1_v2", "U4_R_CU")
    c2_u4_err = load_pure_err_native("combo2_v2", "U4_R_CU")
    c2_s_err = load_pure_err_native("combo2_v2", "S_R_CU")
    v3_rcu_err = v3_native_err["R_CU"]

    cross_native = {
        "V3_R_CU over Mid14_R_anchor": scale * mid14_norm_err["R_anchor"] - v3_rcu_err,
        "V3_R_CU over Mid14_S_static": scale * mid14_norm_err["S_static"] - v3_rcu_err,
        "V3_R_CU over Dual7B_U_four": scale * dual7b_norm_err - v3_rcu_err,
        "V3_R_CU over Combo1_U4_R_CU": c1_u4_err - v3_rcu_err,
        "V3_R_CU over Combo2_U4_R_CU": c2_u4_err - v3_rcu_err,
        "V3_R_CU over Combo2_Pure7B_S_R_CU": c2_s_err - v3_rcu_err,
    }

    payload = dict(
        dataset=ds,
        split="test",
        n=int(len(ids)),
        scale=float(scale),
        seeds=list(protocol.SEEDS),
        bootstrap_draws=5000,
        v3=v3_summary,
        v3_conflict=v3_conflict,
        baselines=dict(
            Dual7B_U_four=dual7b_metrics,
            **{"Mid14_" + k: v for k, v in mid14_metrics.items()},
            Combo1_U4_R_CU=pure_test_rep["combo1_v2"]["methods"]["U4_R_CU"],
            Combo2_U4_R_CU=pure_test_rep["combo2_v2"]["methods"]["U4_R_CU"],
            Combo2_Pure7B_S_R_CU=pure_test_rep["combo2_v2"]["methods"]["S_R_CU"],
        ),
        cross_version_paired_native=analysis.paired(ids, cross_native),
        latency_v3=protocol.read_json(V3_OUT / ds / "profile.json")["median_ratio"],
        latency_combo2=protocol.read_json(PURE_ROOT / "onepass_v2" / ds / "profile.json")["median_ratio"],
        latency_mid14=protocol.read_json(protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_split4_mid14" / ds / "costs" / "profile.json")["median_ratio"],
    )
    protocol.atomic_json(report_path, payload)
    return payload


def _fmt_row(label: str, entry: dict, english: bool) -> str:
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


def publish_summary(reports: dict[str, dict]) -> None:
    display = {"mosi": "CMU-MOSI", "mosei": "CMU-MOSEI", "sims": "CH-SIMS", "simsv2": "CH-SIMS v2"}
    lines = [
        "# CoMoR-OnePass Held-Out Test Summary Across Four Datasets",
        "",
        "All models below are evaluated on the unaligned held-out test splits using validation-selected checkpoints and 5-fold source-video-grouped out-of-fold readout fits across deployment seeds `1111`, `2222`, and `3333`. Confidence intervals use 5,000 paired bootstrap draws over source videos.",
        "",
        "Internal baseline labels refer to earlier project milestones: `Stage 2 Dual-7B` uses two separate 7B models (text and multimodal) with a lightweight auxiliary probe; `Stage 3_mid` injects audio-visual tokens at blocks 14..17 of a single 7B decoder; and `Combo 1` / `Combo 2` represent intermediate two-coalition single-pass prototypes.",
        "",
        "## Test MAE Overview (Native Scale ↓)",
        "",
        "| Dataset | Dual-7B (`2×7B`) | Stage 3_mid Pure-7B (`S_static`) | Stage 3_mid + Probe (`R_anchor`) | Combo 1 (`U4_R_CU`) | Combo 2 (`U4_R_CU`) | CoMoR-OnePass (`R_CU`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        r = reports[ds]
        b = r["baselines"]
        v3 = r["v3"]["methods"]["R_CU"]["native_mae"]
        lines.append(
            f"| {display[ds]} (n={r['n']}) | {b['Dual7B_U_four']['native_mae']:.5f} | "
            f"{b['Mid14_S_static']['native_mae']:.5f} | {b['Mid14_R_anchor']['native_mae']:.5f} | "
            f"{b['Combo1_U4_R_CU']['native_mae']:.5f} | {b['Combo2_U4_R_CU']['native_mae']:.5f} | "
            f"**{v3:.5f}** |"
        )
    lines.append("")

    for ds in DATASETS:
        r = reports[ds]
        english = ds in ("mosi", "mosei")
        lines.extend([
            f"## {display[ds]} Test Split (n={r['n']})",
            "",
            f"Median RTX 3090 latency relative to Stage 2 Dual-7B: Stage 3_mid B1 `{r['latency_mid14']['1']:.4f}x` · Combo 2 B1 `{r['latency_combo2']['1']:.4f}x` · CoMoR-OnePass B1 `{r['latency_v3']['1']:.4f}x` (B4 `{r['latency_v3']['4']:.4f}x`).",
            "",
        ])
        if english:
            lines.extend([
                "| Method / Readout | MAE ± SD ↓ | Corr ↑ | Non0 Acc2 (%) ↑ | Non0 F1 (%) ↑ | Has0 Acc2 (%) ↑ | Has0 F1 (%) ↑ | Acc7 (%) ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
        else:
            lines.extend([
                "| Method / Readout | MAE ± SD ↓ | Corr ↑ | Acc2 (%) ↑ | F1 (%) ↑ | Acc3 (%) ↑ | Acc5 (%) ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
        b = r["baselines"]
        lines.append(_fmt_row("Stage 2 Dual-7B (`U_four`)", b["Dual7B_U_four"], english))
        lines.append(_fmt_row("Stage 3_mid Pure-7B (`S_static`)", b["Mid14_S_static"], english))
        lines.append(_fmt_row("Stage 3_mid + Probe (`R_anchor`)", b["Mid14_R_anchor"], english))
        lines.append(_fmt_row("Combo 1 (`U4_R_CU`)", b["Combo1_U4_R_CU"], english))
        lines.append(_fmt_row("Combo 2 Pure-7B (`S_R_CU`)", b["Combo2_Pure7B_S_R_CU"], english))
        lines.append(_fmt_row("Combo 2 + Probe (`U4_R_CU`)", b["Combo2_U4_R_CU"], english))
        for k in ("T", "TA", "TV", "TAV", "Static_Simplex", "R_C", "R_U", "R_CU", "Oracle_2_hard", "Oracle_4_hard"):
            label = f"**CoMoR-OnePass `{k}`**" if k == "R_CU" else f"CoMoR-OnePass `{k}`"
            lines.append(_fmt_row(label, r["v3"]["methods"][k], english))
        lines.extend([
            "",
            "| Paired Contrast on Test Split (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |",
            "|---|---:|---:|",
        ])
        contrast_order = (
            "V3_R_CU over Mid14_R_anchor",
            "V3_R_CU over Mid14_S_static",
            "V3_R_CU over Dual7B_U_four",
            "V3_R_CU over Combo1_U4_R_CU",
            "V3_R_CU over Combo2_U4_R_CU",
            "V3_R_CU over Combo2_Pure7B_S_R_CU",
        )
        paired_map = r["cross_version_paired_native"]
        ordered_keys = [k for k in contrast_order if k in paired_map] + [k for k in paired_map if k not in contrast_order]
        for cname in ordered_keys:
            cval = paired_map[cname]
            ci = cval["ci95"]
            ci_s = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "—"
            display_name = cname.replace("V3_R_CU over ", "CoMoR-OnePass (`R_CU`) over ")
            lines.append(f"| {display_name} | {cval['mean']:+.5f} {ci_s} | {cval['positive_seeds']}/3 |")
        lines.append("")

    protocol.atomic_json(V3_TEST_ROOT / "test_summary.json", dict(split="test", complete=True, datasets=reports))
    with s3data.atomic_binary(V3_TEST_ROOT / "test_summary.md") as stream:
        stream.write(("\n".join(lines) + "\n").encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=datasets_arg, default="mosi,mosei,sims,simsv2")
    args = parser.parse_args()
    verify_v3_valid_sealed()
    device = s3training._device()
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    reports = {}
    for ds in DATASETS:
        if ds in args.datasets:
            print(f"[{gpu_name}] evaluating Official Test for {ds}...", flush=True)
            reports[ds] = evaluate_dataset(ds, device)
            print(f"[{gpu_name}] completed {ds}: V3 R_CU Test MAE = {reports[ds]['v3']['methods']['R_CU']['native_mae']:.5f}", flush=True)
    if all(ds in reports for ds in DATASETS):
        publish_summary(reports)
        print("Published outputs_stage3_v3/test_summary.{md,json}", flush=True)


if __name__ == "__main__":
    main()
