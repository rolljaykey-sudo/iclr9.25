#!/usr/bin/env python3
"""One-shot official 4-dataset Test evaluation for locked Path A (Mid14 + Split4, Qwen2.5-7B).

Zero training, zero tuning, zero refitting:
- Uses sealed deploy checkpoints in outputs_stage3_mid/qwen25_7b_split4_mid14/{ds}/deploy/{seed}/checkpoint.pt
- Uses sealed OOF readout routers in outputs_stage3_mid/qwen25_7b_split4_mid14/{ds}/readouts/fits.json
- Uses sealed deploy probes from Stage 3A (mosi, sims) and Stage 2 (mosei, simsv2)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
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

from comor_v2.data import _native_labels
from comor_v2.stage2.prepare import CACHE_SCHEMA, _split
from comor_v2.stage3 import analysis, data as s3data, evaluation, probe as s3probe, protocol, readout, training
from comor_v2.stage3.backends import load_tokenizer
from comor_v2.stage3_mid.model import build_mid_model

PROJECT = protocol.PROJECT
STAGE3A_ROOT = protocol.OUTPUT / "cbf669060c7cab0592e35ce60f49b9dcd8690181c1e8fdcc1f451882b33a09b8"
STAGE2_ROOT = PROJECT / "outputs_stage2" / "c234d6e887186fe1f10021521f169903e9b9baa64c1a5bbf8a0db7270c1f1779"
PREP_ROOT = PROJECT / "outputs_stage3_mid" / "prepared_4ds"
OUT_ROOT = PROJECT / "outputs_stage3_mid" / "qwen25_7b_split4_mid14"
BACKBONE = "qwen25_7b"
VARIANT = "Split"
INJECT_AT = 14
SPLIT_FROM = None
DATASETS = ("mosi", "mosei", "sims", "simsv2")


def prepare_test_split(ds: str) -> s3data._ReleasedPart:
    spec = protocol.DATASETS[ds]
    raw = Path(spec["path"]).resolve()
    if protocol.file_hash(raw) != spec["sha256"]:
        raise ValueError(f"Raw archive SHA256 mismatch for {ds}: {raw}")
    identity = {
        "dataset": ds,
        "split": "test",
        "raw_path": str(raw),
        "registered_sha256": spec["sha256"],
        "raw_stat": s3data._stat(raw),
        "schema": CACHE_SCHEMA,
    }
    dest = PREP_ROOT / ds / "prepare" / "test"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            staging = Path(td) / "bundle"
            staging.mkdir()
            with raw.open("rb", buffering=0) as stream:
                part = s3data._selected(stream, "test")
                labels = _native_labels(part, len(part["id"]), spec["scale"], "test")
                info = _split(staging / "test", part, "test", spec)
                np.save(staging / "test" / "M.npy", labels)
            meta = {
                "schema": CACHE_SCHEMA,
                "splits": {"test": info},
                "raw_path": str(raw),
                "audio_dim": spec["audio_dim"],
                "vision_dim": spec["vision_dim"],
                "scale": spec["scale"],
                "registered_sha256": spec["sha256"],
            }
            protocol.atomic_json(staging / "manifest.json", meta)
            note = {"identity": identity, "archive": None, "rows": info["rows"]}
            protocol.atomic_json(staging / "source.json", note)
            os.replace(staging, dest)
    return s3data._ReleasedPart(dest, "test", "G")


def open_test_view(ds: str, view: str) -> s3data._ReleasedPart:
    prepare_test_split(ds)
    return s3data._ReleasedPart(PREP_ROOT / ds / "prepare" / "test", "test", view)


def ensure_test_probe(ds: str, device: torch.device) -> Path:
    s2_probe = STAGE2_ROOT / ds / "probe" / "test.npz"
    if s2_probe.exists():
        return s2_probe
    out_probe = PREP_ROOT / ds / "probe" / "test.npz"
    if out_probe.exists():
        return out_probe
    prepared = open_test_view(ds, "probe")
    probe_root = STAGE3A_ROOT if (STAGE3A_ROOT / ds / "probe" / "deploy.pt").exists() else STAGE2_ROOT
    model, stats = s3probe.load_probe(probe_root, ds, device)
    raw = s3probe._predict(model, s3probe._stream(prepared, stats, None), device, prepared.ids)
    s3probe.save_npz(out_probe, **s3probe._validated(raw, prepared.ids))
    del model
    torch.cuda.empty_cache()
    return out_probe


def eng_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(y_pred - y_true)))
    corr = float(np.corrcoef(y_pred, y_true)[0, 1])
    t_h0, p_h0 = (y_true >= 0), (y_pred >= 0)
    acc2_h0 = float(accuracy_score(t_h0, p_h0)) * 100.0
    f1_h0 = float(f1_score(t_h0, p_h0, average="weighted")) * 100.0
    nz = y_true != 0
    t_n0, p_n0 = (y_true[nz] > 0), (y_pred[nz] > 0)
    acc2_n0 = float(accuracy_score(t_n0, p_n0)) * 100.0
    f1_n0 = float(f1_score(t_n0, p_n0, average="weighted")) * 100.0
    t7 = np.clip(np.round(y_true), -3, 3).astype(int)
    p7 = np.clip(np.round(y_pred), -3, 3).astype(int)
    acc7 = float(accuracy_score(t7, p7)) * 100.0
    return dict(
        MAE=mae, Corr=corr,
        Acc2_Has0=acc2_h0, F1_Has0=f1_h0,
        Acc2_Non0=acc2_n0, F1_Non0=f1_n0,
        Acc7=acc7,
    )


def zh_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(y_pred - y_true)))
    corr = float(np.corrcoef(y_pred, y_true)[0, 1])
    t2, p2 = (y_true > 0), (y_pred > 0)
    acc2 = float(accuracy_score(t2, p2)) * 100.0
    f1 = float(f1_score(t2, p2, average="weighted")) * 100.0
    bin3 = lambda a: np.where(a < -0.1, 0, np.where(a <= 0.1, 1, 2))
    bin5 = lambda a: np.digitize(a, [-0.6, -0.2, 0.2, 0.6])
    acc3 = float(accuracy_score(bin3(y_true), bin3(y_pred))) * 100.0
    acc5 = float(accuracy_score(bin5(y_true), bin5(y_pred))) * 100.0
    return dict(MAE=mae, Corr=corr, Acc2=acc2, F1=f1, Acc3=acc3, Acc5=acc5)


def main() -> None:
    device = training._device()
    tokenizer = load_tokenizer(BACKBONE)

    for ds in DATASETS:
        print(f"[OneShot-Test] Preparing test split & probe for {ds}...", flush=True)
        test_g = open_test_view(ds, "G")
        test_t = open_test_view(ds, "T")
        probe_npz_path = ensure_test_probe(ds, device)
        probe_table = readout.load_npz(probe_npz_path)
        fits = protocol.read_json(OUT_ROOT / ds / "readouts" / "fits.json")
        profile = protocol.DATASETS[ds]["profile"]
        scale = evaluation.scale_for(ds)

        for seed in protocol.SEEDS:
            dep_dir = OUT_ROOT / ds / "deploy" / str(seed)
            pred_path = dep_dir / "test.npz"
            if not pred_path.exists():
                print(f"[OneShot-Test] Inferring {ds} deploy/{seed} on official test ({len(test_g.ids)} rows)...", flush=True)
                ckpt = training._load(dep_dir / "checkpoint.pt")
                model = build_mid_model(BACKBONE, ds, device, inject_at=INJECT_AT, variant=VARIANT, split_from=SPLIT_FROM)
                training._restore(model, ckpt["weights"])
                model.eval()
                loader = s3data.make_loader(
                    test_g, ckpt["statistics"], None, tokenizer, BACKBONE, profile,
                    seed=seed, batch_size=training.MICROBATCH,
                )
                rows = training.predict_rows(model, test_g, loader)
                if rows["ids"].tolist() != list(test_g.ids):
                    raise ValueError(f"Test ID order mismatch on {ds}/{seed}")
                s3data.save_npz(pred_path, **rows)
                del model
                torch.cuda.empty_cache()

            eval_dir = OUT_ROOT / ds / "evaluation" / "test" / str(seed)
            res_path = eval_dir / "results.json"
            if not res_path.exists():
                endpoints = readout.load_npz(pred_path)
                table = readout.with_endpoints(probe_table, endpoints)
                table["z"] = np.asarray(test_t.labels, np.float64).reshape(-1) / scale
                rows_eval, result = evaluation.evaluate_table(table, fits, ds, "test", intervention_predictor=None)
                evaluation._save(eval_dir / "predictions.npz", rows_eval)
                result.update(
                    dataset=ds, backbone=BACKBONE, variant=f"{VARIANT}_mid{INJECT_AT}",
                    seed=seed, split="test", scale=scale, predictions_units="normalized",
                )
                protocol.atomic_json(res_path, result)
                print(f"[OneShot-Test] Published {ds}/evaluation/test/{seed}/results.json", flush=True)

    # Build comprehensive Test report
    lines = ["# Official One-Shot Test Summary — CoMoR-OnePass (Mid14 + Split4, Qwen2.5-7B)", ""]
    payload = {"backbone": BACKBONE, "variant": VARIANT, "inject_at": INJECT_AT, "split_from": 24, "split": "test", "datasets": {}}

    for ds in DATASETS:
        scale = evaluation.scale_for(ds)
        metric_fn = eng_metrics if ds in ("mosi", "mosei") else zh_metrics
        errors_mid, per_method_metrics = {}, {}
        ids = z = None
        for seed in protocol.SEEDS:
            ev = OUT_ROOT / ds / "evaluation" / "test" / str(seed)
            meta = protocol.read_json(ev / "results.json")
            with np.load(ev / "predictions.npz", allow_pickle=False) as d:
                if ids is None:
                    ids, z = readout.checked_ids(d["ids"]), d["z"]
                for k in ("T", "G", "G_cal", "S_static", "U_four", "R_anchor", "R_post"):
                    errors_mid.setdefault(k, []).append(evaluation.prepare_errors(ds, z, d[k]))
                    per_method_metrics.setdefault(k, []).append(metric_fn(z * scale, d[k] * scale))
        errors_mid = {k: np.stack(v) for k, v in errors_mid.items()}
        dual_u4 = analysis._archive(ds, "test", ids, z)
        contrasts = analysis.paired(ids, {
            "Mid14_Ranchor minus Dual7B_U4": errors_mid["R_anchor"] - dual_u4,
            "Mid14_U4 minus Mid14_Ranchor": errors_mid["U_four"] - errors_mid["R_anchor"],
            "Mid14_Ranchor minus Mid14_Sstatic": errors_mid["R_anchor"] - errors_mid["S_static"],
            "Mid14_Ranchor minus Mid14_Gcal": errors_mid["R_anchor"] - errors_mid["G_cal"],
            "Mid14_Ranchor minus Mid14_T": errors_mid["R_anchor"] - errors_mid["T"],
            "Mid14_Ranchor minus Mid14_G": errors_mid["R_anchor"] - errors_mid["G"],
        })
        prof = protocol.read_json(OUT_ROOT / ds / "costs" / "profile.json")

        agg_metrics = {}
        for k, mlist in per_method_metrics.items():
            agg_metrics[k] = {
                mk: {
                    "mean": float(np.mean([r[mk] for r in mlist])),
                    "sd": float(np.std([r[mk] for r in mlist], ddof=1)),
                }
                for mk in mlist[0]
            }

        conflict_slice = None
        if ds == "sims":
            with open(protocol.DATASETS["sims"]["path"], "rb") as f:
                raw_sims = pickle.load(f)["test"]
            id_to_yt = dict(zip(raw_sims["id"], raw_sims["regression_labels_T"]))
            yt = np.array([id_to_yt[str(i)] for i in ids], float)
            ym = z
            cmask = (np.sign(yt) * np.sign(ym) < 0) | (np.abs(yt - ym) >= 0.4)
            c_rows = []
            for s_idx, seed in enumerate(protocol.SEEDS):
                e_t = errors_mid["T"][s_idx][cmask]
                e_g = errors_mid["G"][s_idx][cmask]
                e_s = errors_mid["S_static"][s_idx][cmask]
                e_r = errors_mid["R_anchor"][s_idx][cmask]
                c_rows.append({
                    "seed": int(seed),
                    "mae_T": float(e_t.mean()),
                    "mae_G": float(e_g.mean()),
                    "mae_S_static": float(e_s.mean()),
                    "mae_R_anchor": float(e_r.mean()),
                    "better_vs_T": int((e_r < e_t).sum()),
                    "worse_vs_T": int((e_r > e_t).sum()),
                    "better_vs_S_static": int((e_r < e_s).sum()),
                    "worse_vs_S_static": int((e_r > e_s).sum()),
                })
            conflict_slice = {
                "n_test": int(len(ids)),
                "n_conflict": int(cmask.sum()),
                "conflict_fraction": float(cmask.mean()),
                "per_seed": c_rows,
            }

        payload["datasets"][ds] = {
            "metrics": agg_metrics,
            "dual7b_test_mae": float(dual_u4.mean() * scale),
            "contrasts_normalized": contrasts,
            "latency_b1_ratio": prof["median_ratio"]["1"],
            "latency_b1_ms": prof["candidate"]["1"]["median_ms"],
            "reference_b1_ms": prof["reference"]["1"]["median_ms"],
            "conflict_slice": conflict_slice,
        }

        lines.append(f"## {ds.upper()} (Official Test, n={len(ids)})")
        lines.append("")
        lines.append(f"- Live B1 latency: **{prof['candidate']['1']['median_ms']:.2f} ms** vs Dual-7B **{prof['reference']['1']['median_ms']:.2f} ms** (**{prof['median_ratio']['1']:.4f}x**)")
        lines.append(f"- Stage 2 Dual-7B Official Test MAE: **{float(dual_u4.mean() * scale):.5f}**")
        lines.append("")
        if ds in ("mosi", "mosei"):
            lines.append("| Method | MAE ± SD | Corr | Acc2 (Has0) | F1 (Has0) | Acc2 (Non0) | F1 (Non0) | Acc7 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for k in ("T", "G", "G_cal", "S_static", "U_four", "R_anchor", "R_post"):
                m = agg_metrics[k]
                lines.append(
                    f"| {k} | {m['MAE']['mean']:.5f} ± {m['MAE']['sd']:.4f} | {m['Corr']['mean']:.4f} | "
                    f"{m['Acc2_Has0']['mean']:.2f} | {m['F1_Has0']['mean']:.2f} | "
                    f"{m['Acc2_Non0']['mean']:.2f} | {m['F1_Non0']['mean']:.2f} | {m['Acc7']['mean']:.2f} |"
                )
        else:
            lines.append("| Method | MAE ± SD | Corr | Acc2 | F1 | Acc3 | Acc5 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for k in ("T", "G", "G_cal", "S_static", "U_four", "R_anchor", "R_post"):
                m = agg_metrics[k]
                lines.append(
                    f"| {k} | {m['MAE']['mean']:.5f} ± {m['MAE']['sd']:.4f} | {m['Corr']['mean']:.4f} | "
                    f"{m['Acc2']['mean']:.2f} | {m['F1']['mean']:.2f} | "
                    f"{m['Acc3']['mean']:.2f} | {m['Acc5']['mean']:.2f} |"
                )
        lines.extend(["", "| Paired Contrast (normalized) | Mean | 95% CI | Positive seeds |", "|---|---:|---|---:|"])
        for cname, cval in contrasts.items():
            ci = f"[{cval['ci95'][0]:.5f}, {cval['ci95'][1]:.5f}]" if cval["ci95"] else "—"
            lines.append(f"| {cname} | {cval['mean']:.5f} | {ci} | {cval['positive_seeds']}/3 |")
        if conflict_slice is not None:
            lines.append("")
            lines.append(
                f"- **CH-SIMS Test Conflict Slice ({conflict_slice['n_conflict']}/{conflict_slice['n_test']} = {100*conflict_slice['conflict_fraction']:.1f}%)**: "
                f"mean MAE `T={np.mean([r['mae_T'] for r in c_rows]):.4f}`, "
                f"`G={np.mean([r['mae_G'] for r in c_rows]):.4f}`, "
                f"`S_static={np.mean([r['mae_S_static'] for r in c_rows]):.4f}`, "
                f"**`R_anchor={np.mean([r['mae_R_anchor'] for r in c_rows]):.4f}`** "
                f"(vs T: +{np.mean([r['better_vs_T'] for r in c_rows]):.1f}/-{np.mean([r['worse_vs_T'] for r in c_rows]):.1f}; "
                f"vs S_static: +{np.mean([r['better_vs_S_static'] for r in c_rows]):.1f}/-{np.mean([r['worse_vs_S_static'] for r in c_rows]):.1f})"
            )
        lines.append("")

    protocol.atomic_json(OUT_ROOT / "summary_test.json", payload)
    (OUT_ROOT / "summary_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OneShot-Test] Published {OUT_ROOT / 'summary_test.md'}", flush=True)


if __name__ == "__main__":
    main()
