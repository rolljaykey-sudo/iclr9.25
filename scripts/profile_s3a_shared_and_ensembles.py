#!/usr/bin/env python3
"""1) Live RTX 3090 latency profile of Stage 3A `qwen25_7b/Shared/R_anchor` vs Stage 2 `dual_7b/U_four`.
2) Zero-retrain equal-compute 2xT and 2xG ensemble controls on Stage 2 across all 4 datasets.
Read-only on Stage 2 & Stage 3A; writes outputs solely under `outputs_stage3_mid/diagnostics/`.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from comor_v2.stage2.data import PreparedDataset, collate_batch
from comor_v2.stage3 import analysis, evaluation, protocol, readout, training
from comor_v2.stage3.backends import load_tokenizer
from comor_v2.stage3.data import make_collator, open_part
from comor_v2.stage3.model import build_model
from comor_v2.stage3.probe import load_probe

STAGE3A_ROOT = protocol.OUTPUT / "cbf669060c7cab0592e35ce60f49b9dcd8690181c1e8fdcc1f451882b33a09b8"
OUT_DIR = protocol.PROJECT / "outputs_stage3_mid" / "diagnostics"


def profile_s3a_shared() -> dict:
    device = training._device()
    results = {}
    for ds in ("mosi", "sims"):
        seed = protocol.SEEDS[0]
        ckpt_dir = STAGE3A_ROOT / ds / "qwen25_7b" / "Shared" / "deploy" / str(seed)
        ckpt = training._load(ckpt_dir / "checkpoint.pt")
        source = open_part(STAGE3A_ROOT, ds, "valid", "G")
        probe_data = open_part(STAGE3A_ROOT, ds, "valid", "probe")
        probe, pstats = load_probe(STAGE3A_ROOT, ds, device)
        del probe.fusion, probe.conditions
        probe_rows = PreparedDataset(probe_data, pstats, labels=False)
        model = build_model("qwen25_7b", "Shared", ds, device)
        training._restore(model, ckpt["weights"])
        model.eval()
        tokenizer = load_tokenizer("qwen25_7b")
        collate = make_collator(tokenizer, "qwen25_7b", protocol.DATASETS[ds]["profile"])
        raw_rows = PreparedDataset(source, ckpt["statistics"], labels=False)
        fits = protocol.read_json(STAGE3A_ROOT / ds / "qwen25_7b" / "Shared" / "readouts" / "fits.json")

        costs = {}
        for size in (1, 4):
            def deployment():
                batch = training._on_device(collate([raw_rows[i] for i in range(size)]), device)
                endpoint = model(batch)
                table = {k: endpoint[k]["score"].float().cpu().numpy() for k in ("T", "G")}
                raw = collate_batch([probe_rows[i] for i in range(size)])
                batch_probe = training._on_device(raw, device)
                states = [probe.text_pool(probe.text_projection(batch_probe["text"]), batch_probe["text_mask"])]
                for m in ("audio", "vision"):
                    states.append(getattr(probe, m)(batch_probe[m], batch_probe[m + "_lengths"]))
                probs = torch.stack([head(h).softmax(-1) for head, h in zip(probe.heads, states, strict=True)], dim=1)
                table.update(presence=raw["presence"].numpy(), quality=raw["quality"].numpy(),
                             probabilities=probs.float().cpu().numpy())
                return readout.predict(fits, "R_anchor", table)[0]

            batch = collate([raw_rows[i] for i in range(size)])
            torch.cuda.empty_cache()
            cost = analysis._time_live(deployment, device)
            cost.update(ids=list(batch["id"]), forwards_per_batch=1)
            costs[str(size)] = cost

        del model, probe
        gc.collect()
        torch.cuda.empty_cache()
        ref = analysis._reference(STAGE3A_ROOT, ds, device)
        results[ds] = {
            "device": torch.cuda.get_device_name(device),
            "node": socket.gethostname(),
            "shared_b1_ms": costs["1"]["median_ms"],
            "shared_b4_ms": costs["4"]["median_ms"],
            "dual_b1_ms": ref["1"]["median_ms"],
            "dual_b4_ms": ref["4"]["median_ms"],
            "b1_ratio": costs["1"]["median_ms"] / ref["1"]["median_ms"],
            "b4_ratio": costs["4"]["median_ms"] / ref["4"]["median_ms"],
            "shared_peak_gib": costs["1"]["peak_allocated_bytes"] / (2**30),
            "dual_peak_gib": ref["1"]["peak_allocated_bytes"] / (2**30),
        }
    return results


def eval_stage2_equal_compute_ensembles() -> dict:
    """Average distinct seed pairs of Stage 2 T (2xT) and G (2xG) vs dual_7b/S_static and U_four."""
    out = {}
    pairs = ((0, 1), (0, 2), (1, 2))
    for ds in ("mosi", "sims", "mosei", "simsv2"):
        out[ds] = {}
        scale = evaluation.scale_for(ds)
        for split in ("valid", "test"):
            recs = []
            for seed in protocol.SEEDS:
                ev = evaluation.stage2_dir(ds, split, seed)
                with np.load(ev / "predictions.npz", allow_pickle=False) as d:
                    recs.append({
                        "y": d["labels"].astype(np.float64),
                        "T": d["T"].astype(np.float64) * scale,
                        "G": d["G"].astype(np.float64) * scale,
                        "G_cal": d["single_7b/plain/G_cal/prediction"].astype(np.float64),
                        "S_static": d["dual_7b/plain/S_static/prediction"].astype(np.float64),
                        "U_four": d["dual_7b/plain/U_four/prediction"].astype(np.float64),
                    })
            y = recs[0]["y"]
            def mae(p):
                if scale == 1.0:
                    return float(np.abs(np.clip(p, -1., 1.) - np.clip(y, -1., 1.)).mean())
                return float(np.abs(p - y).mean())
            ens_2T = float(np.mean([mae(0.5 * (recs[i]["T"] + recs[j]["T"])) for i, j in pairs]))
            ens_2G = float(np.mean([mae(0.5 * (recs[i]["G"] + recs[j]["G"])) for i, j in pairs]))
            ens_2Gcal = float(np.mean([mae(0.5 * (recs[i]["G_cal"] + recs[j]["G_cal"])) for i, j in pairs]))
            single_T = float(np.mean([mae(r["T"]) for r in recs]))
            single_G = float(np.mean([mae(r["G"]) for r in recs]))
            dual_S = float(np.mean([mae(r["S_static"]) for r in recs]))
            dual_U4 = float(np.mean([mae(r["U_four"]) for r in recs]))
            out[ds][split] = {
                "1xT": single_T,
                "2xT_ens": ens_2T,
                "1xG": single_G,
                "2xG_ens": ens_2G,
                "2xGcal_ens": ens_2Gcal,
                "dual_S_static": dual_S,
                "dual_U_four": dual_U4,
            }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensembles = eval_stage2_equal_compute_ensembles()
    protocol.atomic_json(OUT_DIR / "stage2_equal_compute_ensembles.json", ensembles)
    print("=== EQUAL-COMPUTE 2xT / 2xG ENSEMBLES ===", flush=True)
    print(json.dumps(ensembles, indent=2), flush=True)
    latency = profile_s3a_shared()
    protocol.atomic_json(OUT_DIR / "stage3a_shared_latency.json", latency)
    print("=== STAGE 3A 7B SHARED LIVE LATENCY ===", flush=True)
    print(json.dumps(latency, indent=2), flush=True)


if __name__ == "__main__":
    main()
