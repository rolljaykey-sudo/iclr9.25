#!/usr/bin/env python3
"""Evaluate sealed OnePass checkpoints on the four official tests."""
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
import onepass_paths as paths

from comor_v2.stage3 import analysis, data as s3data, evaluation, protocol, readout as legacy, training as s3training
from comor_v2.stage3.backends import load_tokenizer
from comor_v2.stage3_pure import ROOT as PURE_ROOT
from comor_v2.stage3_v3 import DATASETS, ROLES, datasets_arg
from comor_v2.stage3_v3.model import build_model as build_v3_model, make_collator as make_v3_collator
from comor_v2.stage3_v3 import readout as v3_readout
from comor_v2.stage3_v3.runner import BACKBONE, OUT as V3_OUT
from comor_v2.stage3_v3.training import MICROBATCH, predict_rows as predict_v3_rows
from scripts.eval_s3_mid_test import open_test_view
V3_TEST_ROOT = paths.OUTPUT / "outputs_stage3_v3"
TEST_OUT = V3_TEST_ROOT / "test_eval"


def verify_v3_valid_sealed() -> None:
    if not (V3_OUT / "protocol.json").is_file():
        raise RuntimeError("Missing sealed v3 protocol.json")
    for ds in DATASETS:
        for req in ("report.json", "readouts/fits.json"):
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


def evaluate_dataset(ds: str, device: torch.device) -> dict:
    from scripts.eval_s3_mid_test import prepare_test_split
    prepare_test_split(ds)
    test_t = open_test_view(ds, "T")
    ids = np.asarray(test_t.ids, dtype=str)
    scale = evaluation.scale_for(ds)
    z = np.asarray(test_t.labels, dtype=np.float64).reshape(-1) / scale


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


if __name__ == '__main__':
    verify_v3_valid_sealed()
    for ds in DATASETS:
        evaluate_dataset(ds,s3training._device())
