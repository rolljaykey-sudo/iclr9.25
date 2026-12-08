"""Resumable multi-worker runner, evaluator, latency profiler, and report generator for Path A."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import gc
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import uuid

import numpy as np
import torch

from ..stage2.data import PreparedDataset, collate_batch
from ..stage3 import analysis, evaluation, protocol, readout, training
from ..stage3.backends import load_tokenizer
from ..stage3.data import fit_statistics, grouped_plan, make_collator, make_loader, open_part, save_npz, save_torch
from ..stage3.preflight import _check_forward, _rows, _step_checks
from ..stage3.probe import load_probe
from .model import build_mid_model

STAGE3A_ID = "cbf669060c7cab0592e35ce60f49b9dcd8690181c1e8fdcc1f451882b33a09b8"
STAGE3A_ROOT = protocol.OUTPUT / STAGE3A_ID
STAGE2_ROOT = protocol.PROJECT / "outputs_stage2" / "c234d6e887186fe1f10021521f169903e9b9baa64c1a5bbf8a0db7270c1f1779"
PREP_ROOT = protocol.PROJECT / "outputs_stage3_mid" / "prepared_4ds"
OUT_ROOT = protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_shared_mid14"
BACKBONE = "qwen25_7b"
VARIANT = "Shared"
INJECT_AT = 14
SPLIT_FROM = None
DATASETS = ("mosi", "sims")


def _data_root(ds: str) -> Path:
    return STAGE3A_ROOT if (STAGE3A_ROOT / ds / "prepare" / "train").exists() else PREP_ROOT


def _probe_root(ds: str) -> Path:
    return STAGE3A_ROOT if (STAGE3A_ROOT / ds / "probe" / "train.npz").exists() else STAGE2_ROOT


def configure_mode(mode: str, datasets: tuple[str, ...] | None = None) -> None:
    global OUT_ROOT, VARIANT, INJECT_AT, SPLIT_FROM, DATASETS
    if mode == "shared_mid14":
        OUT_ROOT = protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_shared_mid14"
        VARIANT, INJECT_AT, SPLIT_FROM = "Shared", 14, None
    elif mode == "split14_mid14":
        OUT_ROOT = protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_split14_mid14"
        VARIANT, INJECT_AT, SPLIT_FROM = "Split", 14, 14
    elif mode == "split4_mid14":
        OUT_ROOT = protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_split4_mid14"
        VARIANT, INJECT_AT, SPLIT_FROM = "Split", 14, None
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if datasets is not None:
        DATASETS = tuple(datasets)


def _is_stale(owner: dict) -> bool:
    if owner.get("host") == socket.gethostname():
        try:
            os.kill(int(owner["pid"]), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
    job = owner.get("job")
    if not job or not str(job).isdigit():
        return False
    try:
        proc = subprocess.run(["squeue", "-j", str(job), "-h"], capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return not proc.stdout.strip()
        return "invalid job id" in proc.stderr.lower()
    except Exception:
        return False


@contextmanager
def claim_task(key: str):
    cdir = OUT_ROOT / "claims"
    cdir.mkdir(parents=True, exist_ok=True)
    stem = key.replace("/", "--")
    marker = cdir / f"{stem}.claim"
    owner = {
        "job": os.getenv("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "token": uuid.uuid4().hex,
    }
    with (cdir / f"{stem}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            if marker.is_file():
                old = protocol.read_json(marker)
                if not (owner["job"] and old.get("job") == owner["job"]) and not _is_stale(old):
                    yield False
                    return
            protocol.atomic_json(marker, owner)
            yield True
        finally:
            if marker.exists() and protocol.read_json(marker).get("token") == owner["token"]:
                marker.unlink()


def run_preflight(ds: str) -> dict:
    device = training._device()
    torch.manual_seed(756)
    model = build_mid_model(BACKBONE, ds, device, inject_at=INJECT_AT, variant=VARIANT, split_from=SPLIT_FROM)
    with torch.no_grad():
        from ..stage3.lora import LowRank
        for mod in model.modules():
            if isinstance(mod, LowRank):
                torch.nn.init.normal_(mod.up.weight, std=0.001)
    collate = make_collator(load_tokenizer(BACKBONE), BACKBONE, protocol.DATASETS[ds]["profile"])
    rows = _rows(ds)
    fwd = _check_forward(model, BACKBONE, rows, collate, device)
    step = _step_checks(model, ds, collate(rows[:1]))
    res = {
        "backbone": BACKBONE,
        "variant": f"{VARIANT}_mid{INJECT_AT}",
        "dataset": ds,
        "inject_at": INJECT_AT,
        "gpu": torch.cuda.get_device_name(device),
        "forward": fwd,
        "step": step,
        "passed": True,
    }
    protocol.atomic_json(OUT_ROOT / ds / "preflight.json", res)
    return res


def _fit_dir(ds: str, kind: str, index: int) -> Path:
    return OUT_ROOT / ds / kind / str(index)


def run_fit(ds: str, kind: str, index: int) -> Path:
    directory = _fit_dir(ds, kind, index)
    directory.mkdir(parents=True, exist_ok=True)
    fit_json = directory / "fit.json"
    if fit_json.exists():
        return fit_json

    source = open_part(_data_root(ds), ds, "train", "G")
    plans = grouped_plan(source.ids)
    seed = 2026 + index if kind == "oof" else index
    fold_epochs = None
    if kind == "oof":
        plan = plans[index]
        fit, stop, held = (plan[k] for k in ("fit", "early_stop", "outer_held"))
        output_source, limit, output_name = source, training.EPOCHS, "held.npz"
    else:
        fold_epochs = [int(protocol.read_json(_fit_dir(ds, "oof", k) / "fit.json")["best_epoch"]) for k in range(5)]
        limit = int(np.median(fold_epochs))
        fit = np.arange(len(source.ids))
        plan, stop, held = {"fit": fit}, None, None
        output_source, output_name = open_part(_data_root(ds), ds, "valid", "G"), "valid.npz"

    roles = {k: [source.ids[i] for i in rows] for k, rows in plan.items()}
    identity = {
        "schema": "stage3_mid14_v1",
        "dataset": ds,
        "backbone": BACKBONE,
        "variant": VARIANT,
        "inject_at": INJECT_AT,
        "kind": kind,
        "index": int(index),
        "seed": int(seed),
        "raw_sha256": protocol.DATASETS[ds]["sha256"],
        "roles": {k: protocol.fingerprint(v) for k, v in roles.items()},
        "prediction_ids_sha256": protocol.fingerprint(
            roles["outer_held"] if kind == "oof" else list(output_source.ids)
        ),
        "fold_best_epochs": fold_epochs,
        "limit": limit,
        "horizon_epochs": training.EPOCHS,
        "patience": training.PATIENCE,
        "microbatch": training.MICROBATCH,
        "accumulation": training.ACCUMULATION,
    }
    resume_path = directory / "resume.pt"
    device = training._device()
    training._seed(seed)
    resumed = training._load(resume_path) if resume_path.exists() else None
    if resumed is not None and resumed["identity"] != identity:
        raise ValueError("Resume snapshot identity mismatch")
    stats = fit_statistics(source, fit) if resumed is None else resumed["statistics"]
    tokenizer = load_tokenizer(BACKBONE)
    profile = protocol.DATASETS[ds]["profile"]

    def loader(part, indices, **kwargs):
        return make_loader(part, stats, indices, tokenizer, BACKBONE, profile, seed=seed,
                           batch_size=training.MICROBATCH, **kwargs)

    loaders = {"fit": loader(source, fit, labels=True, shuffle=True)}
    if stop is not None:
        loaders["stop"] = loader(source, stop)

    model = build_mid_model(BACKBONE, ds, device, inject_at=INJECT_AT, variant=VARIANT, split_from=SPLIT_FROM)
    weights, report = training._run_epochs(
        model, source, loaders, stop, ds=ds, identity=identity, stats=stats,
        resume_path=resume_path, resumed=resumed, limit=limit,
    )
    rows = training.predict_rows(model, output_source, loader(output_source, held))
    if protocol.fingerprint(rows["ids"].tolist()) != identity["prediction_ids_sha256"]:
        raise ValueError("Output IDs mismatch")
    ckpt_path = directory / "checkpoint.pt"
    pred_path = directory / output_name
    save_torch(ckpt_path, {"identity": identity, "epoch": report["best_epoch"], "weights": weights, "statistics": stats})
    save_npz(pred_path, **rows)
    report.update(
        identity=identity,
        sample_roles=roles,
        sha256={p.name: protocol.file_hash(p) for p in (ckpt_path, pred_path)},
    )
    protocol.atomic_json(fit_json, report)
    resume_path.unlink(missing_ok=True)
    return fit_json


def run_readout(ds: str) -> Path:
    out_path = OUT_ROOT / ds / "readouts" / "fits.json"
    if out_path.exists():
        return out_path
    probe = readout.load_npz(_probe_root(ds) / ds / "probe" / "train.npz")
    ids = readout.checked_ids(probe["ids"])
    part = open_part(_data_root(ds), ds, "train", "T")
    folds = np.asarray(probe["fold"])
    endpoints = {}
    for k in range(5):
        held = readout.load_npz(_fit_dir(ds, "oof", k) / "held.npz")
        mask = folds == k
        held = readout.align(held, ids[mask])
        for key in readout.FIELDS:
            vals = np.asarray(held[key], np.float64)
            if key not in endpoints:
                endpoints[key] = np.empty((len(ids), *vals.shape[1:]), np.float64)
            endpoints[key][mask] = vals
    scale = float(protocol.DATASETS[ds]["scale"])
    table = dict(probe, **endpoints, z=np.asarray(part.labels, np.float64).reshape(-1) / scale)
    result = dict(readout.fit_all(table, ds), backbone=BACKBONE, variant=f"{VARIANT}_mid{INJECT_AT}",
                  source="grouped_train_oof")
    protocol.atomic_json(out_path, result)
    return out_path


def run_eval_valid(ds: str, seed: int) -> Path:
    out_dir = OUT_ROOT / ds / "evaluation" / "valid" / str(seed)
    res_path = out_dir / "results.json"
    if res_path.exists():
        return res_path
    fits = protocol.read_json(OUT_ROOT / ds / "readouts" / "fits.json")
    probe = readout.load_npz(_probe_root(ds) / ds / "probe" / "valid.npz")
    part = open_part(_data_root(ds), ds, "valid", "T")
    endpoints = readout.load_npz(_fit_dir(ds, "deploy", seed) / "valid.npz")
    table = readout.with_endpoints(probe, endpoints)
    table["z"] = np.asarray(part.labels, np.float64).reshape(-1) / evaluation.scale_for(ds)
    rows, result = evaluation.evaluate_table(table, fits, ds, "valid", intervention_predictor=None)
    evaluation._save(out_dir / "predictions.npz", rows)
    result.update(dataset=ds, backbone=BACKBONE, variant=f"{VARIANT}_mid{INJECT_AT}",
                  seed=seed, split="valid", scale=evaluation.scale_for(ds), predictions_units="normalized")
    protocol.atomic_json(res_path, result)
    return res_path


def run_profile(ds: str) -> Path:
    out_path = OUT_ROOT / ds / "costs" / "profile.json"
    if out_path.exists():
        return out_path
    device = training._device()
    seed = protocol.SEEDS[0]
    ckpt = training._load(_fit_dir(ds, "deploy", seed) / "checkpoint.pt")
    source = open_part(_data_root(ds), ds, "valid", "G")
    probe_data = open_part(_data_root(ds), ds, "valid", "probe")
    probe, pstats = load_probe(_probe_root(ds), ds, device)
    del probe.fusion, probe.conditions
    probe_rows = PreparedDataset(probe_data, pstats, labels=False)
    model = build_mid_model(BACKBONE, ds, device, inject_at=INJECT_AT, variant=VARIANT, split_from=SPLIT_FROM)
    training._restore(model, ckpt["weights"])
    model.eval()
    tokenizer = load_tokenizer(BACKBONE)
    collate = make_collator(tokenizer, BACKBONE, protocol.DATASETS[ds]["profile"])
    raw_rows = PreparedDataset(source, ckpt["statistics"], labels=False)
    fits = protocol.read_json(OUT_ROOT / ds / "readouts" / "fits.json")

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
    reference = analysis._reference(_data_root(ds), ds, device)
    report = {
        "dataset": ds,
        "backbone": BACKBONE,
        "variant": f"{VARIANT}_mid{INJECT_AT}",
        "device": torch.cuda.get_device_name(device),
        "node": socket.gethostname(),
        "candidate": costs,
        "reference": reference,
        "median_ratio": {s: costs[s]["median_ms"] / reference[s]["median_ms"] for s in costs},
    }
    protocol.atomic_json(out_path, report)
    return out_path


def write_summary() -> Path:
    split_tag = f"split_from={SPLIT_FROM if SPLIT_FROM is not None else 24}" if VARIANT != "Shared" else "Shared"
    lines = [f"# Path A (Mid-Stack Blocks {INJECT_AT}..{INJECT_AT+3}, 7B {VARIANT}, {split_tag}) Valid Summary", ""]
    payload = {"inject_at": INJECT_AT, "split_from": SPLIT_FROM, "backbone": BACKBONE, "variant": VARIANT, "datasets": {}}
    for ds in DATASETS:
        scale = evaluation.scale_for(ds)
        errors_mid, details = {}, {}
        ids = z = None
        for seed in protocol.SEEDS:
            ev = OUT_ROOT / ds / "evaluation" / "valid" / str(seed)
            meta = protocol.read_json(ev / "results.json")
            details[str(seed)] = meta["methods"]
            with np.load(ev / "predictions.npz", allow_pickle=False) as d:
                if ids is None:
                    ids, z = readout.checked_ids(d["ids"]), d["z"]
                for k in meta["methods"]:
                    errors_mid.setdefault(k, []).append(evaluation.prepare_errors(ds, z, d[k]))
        errors_mid = {k: np.stack(v) for k, v in errors_mid.items()}
        # Compare against Stage 3A Late (24..27) of the same variant (if available) and Stage 2 Independent Dual-7B U_four
        late_variant = None
        for cand in (VARIANT, "Shared"):
            if (STAGE3A_ROOT / ds / BACKBONE / cand / "evaluation" / "valid" / str(protocol.SEEDS[0]) / "predictions.npz").exists():
                late_variant = cand
                break
        errors_late = {}
        if late_variant is not None:
            for seed in protocol.SEEDS:
                ev = STAGE3A_ROOT / ds / BACKBONE / late_variant / "evaluation" / "valid" / str(seed)
                with np.load(ev / "predictions.npz", allow_pickle=False) as d:
                    for k in ("T", "G", "U_four", "R_anchor"):
                        errors_late.setdefault(k, []).append(evaluation.prepare_errors(ds, z, d[k]))
            errors_late = {k: np.stack(v) for k, v in errors_late.items()}
        dual_u4 = analysis._archive(ds, "valid", ids, z)
        contrast_pairs = {}
        if errors_late:
            contrast_pairs.update({
                "Mid14_G minus Late24_G": errors_mid["G"] - errors_late["G"],
                "Mid14_U4 minus Late24_U4": errors_mid["U_four"] - errors_late["U_four"],
                "Mid14_Ranchor minus Late24_Ranchor": errors_mid["R_anchor"] - errors_late["R_anchor"],
            })
        contrast_pairs.update({
            "Mid14_Ranchor minus Dual7B_U4": errors_mid["R_anchor"] - dual_u4,
            "Mid14_U4 minus Mid14_Ranchor": errors_mid["U_four"] - errors_mid["R_anchor"],
            "Mid14_Ranchor minus Mid14_Sstatic": errors_mid["R_anchor"] - errors_mid["S_static"],
            "Mid14_Ranchor minus Mid14_Gcal": errors_mid["R_anchor"] - errors_mid["G_cal"],
        })
        contrasts = analysis.paired(ids, contrast_pairs)
        prof = protocol.read_json(OUT_ROOT / ds / "costs" / "profile.json")
        payload["datasets"][ds] = {
            "native_mae": {k: float(np.mean([details[str(s)][k]["native_mae"] for s in protocol.SEEDS])) for k in errors_mid},
            "contrasts_normalized": contrasts,
            "latency_b1_ratio": prof["median_ratio"]["1"],
            "latency_b1_ms": prof["candidate"]["1"]["median_ms"],
            "reference_b1_ms": prof["reference"]["1"]["median_ms"],
        }
        lines.extend([
            f"## {ds.upper()}",
            "",
            f"B1 latency: **{prof['candidate']['1']['median_ms']:.2f} ms** vs Dual-7B **{prof['reference']['1']['median_ms']:.2f} ms** (ratio = **{prof['median_ratio']['1']:.4f}x**)",
            "",
            f"| Method | Mid14 Native MAE | Late24 {late_variant or 'N/A'} MAE | Dual-7B Stage 2 MAE |",
            "|---|---:|---:|---:|",
        ])
        for k in ("T", "G", "G_cal", "S_static", "U_four", "R_anchor", "R_post"):
            mid_v = payload["datasets"][ds]["native_mae"][k]
            late_v = f"{float(errors_late[k].mean() * scale):.5f}" if k in errors_late else "—"
            dual_v = f"{float(dual_u4.mean() * scale):.5f}" if k == "U_four" else "—"
            lines.append(f"| {k} | {mid_v:.5f} | {late_v} | {dual_v} |")
        lines.extend(["", "| Paired Contrast (normalized) | Mean | 95% CI | Positive seeds |", "|---|---:|---|---:|"])
        for cname, cval in contrasts.items():
            ci = f"[{cval['ci95'][0]:.5f}, {cval['ci95'][1]:.5f}]" if cval["ci95"] else "—"
            lines.append(f"| {cname} | {cval['mean']:.5f} | {ci} | {cval['positive_seeds']}/3 |")
        lines.append("")
    summary_json = OUT_ROOT / "summary_valid.json"
    summary_md = OUT_ROOT / "summary_valid.md"
    protocol.atomic_json(summary_json, payload)
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_md


def run_worker() -> None:
    def _term(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _term)

    tasks = []
    for ds in DATASETS:
        tasks.append((f"{ds}/preflight", lambda d=ds: run_preflight(d), lambda d=ds: (OUT_ROOT / d / "preflight.json").exists(), ()))
        for k in range(5):
            tasks.append((
                f"{ds}/oof/{k}",
                lambda d=ds, f=k: run_fit(d, "oof", f),
                lambda d=ds, f=k: (_fit_dir(d, "oof", f) / "fit.json").exists(),
                (f"{ds}/preflight",),
            ))
        tasks.append((
            f"{ds}/readout",
            lambda d=ds: run_readout(d),
            lambda d=ds: (OUT_ROOT / d / "readouts" / "fits.json").exists(),
            tuple(f"{ds}/oof/{k}" for k in range(5)),
        ))
        for seed in protocol.SEEDS:
            tasks.append((
                f"{ds}/deploy/{seed}",
                lambda d=ds, s=seed: run_fit(d, "deploy", s),
                lambda d=ds, s=seed: (_fit_dir(d, "deploy", s) / "fit.json").exists(),
                tuple(f"{ds}/oof/{k}" for k in range(5)),
            ))
            tasks.append((
                f"{ds}/eval/{seed}",
                lambda d=ds, s=seed: run_eval_valid(d, s),
                lambda d=ds, s=seed: (OUT_ROOT / d / "evaluation" / "valid" / str(s) / "results.json").exists(),
                (f"{ds}/deploy/{seed}", f"{ds}/readout"),
            ))
        tasks.append((
            f"{ds}/profile",
            lambda d=ds: run_profile(d),
            lambda d=ds: (OUT_ROOT / d / "costs" / "profile.json").exists(),
            (f"{ds}/deploy/1111", f"{ds}/readout"),
        ))
    all_done = {k: done for k, _, done, _ in tasks}
    while True:
        remaining = [t for t in tasks if not t[2]()]
        if not remaining:
            break
        progress = False
        busy = False
        for key, fn, done, parents in remaining:
            if not all(all_done[p]() for p in parents):
                continue
            with claim_task(key) as ok:
                if not ok:
                    busy = True
                    continue
                if not done():
                    print(f"[PathA-Mid14] Starting {key}", flush=True)
                    fn()
                    print(f"[PathA-Mid14] Published {key}", flush=True)
                progress = True
                break
        if not progress:
            if busy:
                time.sleep(5)
            else:
                break
    if all(t[2]() for t in tasks):
        with claim_task("summary_valid") as ok:
            if ok and not (OUT_ROOT / "summary_valid.md").exists():
                write_summary()
                print("[PathA-Mid14] Published summary_valid.md", flush=True)
