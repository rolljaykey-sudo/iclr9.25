"""Paired three-seed Stage 3 decision reports and live deployment cost."""
from __future__ import annotations
import onepass_paths as paths

import gc
import os
from pathlib import Path
import socket

import numpy as np

from . import evaluation, protocol, readout


def paired(ids, differences):
    """Bootstrap source videos after averaging the paired clip deltas across seeds."""
    ids = readout.checked_ids(ids)
    groups = list(readout._video_indices(ids))
    matrices = {k: np.asarray(m, np.float64) for k, m in differences.items()}
    if not matrices or any(m.shape != (len(protocol.SEEDS), len(ids)) or
                           not np.isfinite(m).all() for m in matrices.values()):
        raise ValueError("Paired differences require three finite rows in deployment-seed order")
    # Keep the Stage 2 draw order while avoiding its Qwen2-only import in the 1.8B runtime.
    order = sorted(groups, key=lambda g: ids[g[0]].partition("$_$")[0])
    n_videos = len(order)
    average = np.stack([m.mean(axis=0) for m in matrices.values()], axis=1)
    bounds = [{"mean": float(x), "n": len(ids), "videos": n_videos, "ci95": None}
              for x in average.mean(axis=0)]
    if n_videos >= 2:
        sizes = np.array([len(ix) for ix in order])
        sums = np.stack([average[ix].sum(axis=0) for ix in order])
        rng = np.random.default_rng(2026)
        intervals = []
        for _ in range(50):
            selection = rng.integers(0, n_videos, size=(100, n_videos))
            offsets = np.arange(100)[:, None] * n_videos
            counts = np.bincount((selection + offsets).ravel(), minlength=100*n_videos).reshape(100, n_videos)
            intervals.append((counts @ sums) / (counts @ sizes)[:, None])
        for row, ci in zip(bounds, np.quantile(np.concatenate(intervals), [.025, .975], axis=0).T, strict=True):
            row["ci95"] = ci.tolist()
    for row, m in zip(bounds, matrices.values(), strict=True):
        by_seed = m.mean(axis=1)
        row.update(by_seed=dict(zip(map(str, protocol.SEEDS), by_seed.tolist(), strict=True)),
                   positive_seeds=int((by_seed > 0).sum()))
    return dict(zip(matrices, bounds, strict=True))


def _mean(rows):
    return {key: (None if any(row[key] is None for row in rows) else
                  float(np.mean([row[key] for row in rows]))) for key in rows[0]}


def _cohort(root, ds, bb, variant, split):
    cell = protocol.cell_dir(root, ds, bb, variant)
    detail, errors, polarity = {}, {}, {}
    ids = z = presence = None
    for seed in protocol.SEEDS:
        directory = cell / "evaluation" / split / str(seed)
        meta = protocol.read_json(directory / "results.json")
        if tuple(meta[k] for k in ("dataset", "backbone", "variant", "split", "seed")) != (
                ds, bb, variant, split, seed) or meta["predictions_units"] != "normalized":
            raise ValueError(f"Wrong evaluation metadata at {directory}")
        with np.load(directory / "predictions.npz", allow_pickle=False) as rows:
            if ids is None:
                ids, z, presence = readout.checked_ids(rows["ids"]), rows["z"], rows["presence"]
            elif any(not np.array_equal(rows[k], v) for k, v in (("ids", ids), ("z", z), ("presence", presence))):
                raise ValueError(f"Unpaired deployment seeds at {directory}")
            for name, m in meta["methods"].items():
                e = evaluation.prepare_errors(ds, z, rows[name])
                if e.shape != ids.shape or not np.isclose(e.mean(), m["normalized_mae"], atol=1e-10, rtol=0):
                    raise ValueError(f"Scores and predictions disagree at {directory}/{name}")
                errors.setdefault(name, []).append(e)
            if ds == "simsv2":
                from sklearn.metrics import f1_score
                polarity[str(seed)] = {}
                for name in ("R_anchor", "R_anchor_guard", "C_G"):
                    prediction = rows[name]
                    polarity[str(seed)][name] = {
                        "native_mae": float(evaluation.prepare_errors(ds, z, prediction).mean()),
                        "acc2": float(np.mean((z > 0) == (prediction > 0))),
                        "weighted_f1": float(f1_score(z > 0, prediction > 0, average="weighted", zero_division=0))}
            for name in meta["interventions"]:
                errors.setdefault(name, []).append(rows[name + "_errors"])
        detail[str(seed)] = {k: meta[k] for k in
                             ("methods", "geometry", "interventions", "gate_summary", "polarity_bins") if k in meta}
    errors = {name: np.stack(rows) for name, rows in errors.items()}
    methods = {}
    names = detail[str(protocol.SEEDS[0])]["methods"]
    for name in names:
        rows = [r["methods"][name] for r in detail.values()]
        methods[name] = {"normalized_mae": float(errors[name].mean()),
                         "native_mae": float(np.mean([r["native_mae"] for r in rows])),
                         "seed_sd_native_mae": float(np.std([r["native_mae"] for r in rows], ddof=1)),
                         "native_metrics": _mean([r["native_metrics"] for r in rows])}
    controls = {f"{r} over {c}": errors[c] - errors[r] for r in readout.ROUTERS
                for c in ("U_four", r + "_shuffle", r + "_mean")}
    if variant == "Full":
        for c in ("internal_shuffle", "query_off"):
            controls["U_four over " + c] = errors[c] - errors["U_four"]
    if ds == "simsv2":
        for k in ("U_four", "R_anchor"):
            controls[k + "_guard over " + k] = errors[k] - errors[k + "_guard"]
    result = {"methods": methods, "per_seed": detail, "control_gains": paired(ids, controls)}
    if polarity:
        values = {name: _mean([r[name] for r in polarity.values()]) for name in ("R_anchor", "R_anchor_guard", "C_G")}
        raw, guard, donor = (values[name] for name in ("R_anchor", "R_anchor_guard", "C_G"))
        signs = ("acc2", "weighted_f1")
        recovered = (guard["native_mae"] <= raw["native_mae"]
                     and all(guard[k] >= max(raw[k], donor[k]) for k in signs)
                     and any(guard[k] > raw[k] for k in signs))
        result["secondary_guard_recovery"] = {"passed": recovered, "metrics": values, "per_seed": polarity}
    return (ids, z, errors), result


def _archive(ds, split, target_ids, target_z):
    errors = []
    for seed in protocol.SEEDS:
        directory = evaluation.stage2_dir(ds, split, seed)
        if ds in ("mosi", "sims"):
            path = _stage2_file("four_dataset", f"{ds}/{split}/{seed}/predictions.npz")
        else:
            path = _stage2_file(f"{ds}/evaluation/{split}/{seed}", "predictions.npz")
        if path.parent != directory:
            raise ValueError("Independent archive path differs from registered split")
        with np.load(path, allow_pickle=False) as raw:
            rec = readout.align({"ids": raw["ids"], "labels": raw["labels"],
                                 "p": raw[evaluation.ARCHIVED_U + "/prediction"]}, target_ids)
        scale = evaluation.scale_for(ds)
        if not np.array_equal(rec["labels"].astype(np.float32), (target_z * scale).astype(np.float32)):
            raise ValueError(f"Archive labels differ from Stage 3 at {path}")
        errors.append(evaluation.prepare_errors(ds, target_z, rec["p"] / scale))
    return np.stack(errors)


def _same_rows(a, b):
    if not all(np.array_equal(x, y) for x, y in zip(a[:2], b[:2], strict=True)):
        raise ValueError("Compared cells differ in clip order or labels")


def _decision(row, rule):
    ci = row["ci95"]
    if rule == "superior":
        passed = ci is not None and ci[0] > 0 and row["positive_seeds"] >= 2
    else:
        passed = ci is not None and ci[1] <= .002
    return dict(row, rule=rule, passed=bool(passed))


def _legacy_probe(ds):
    """Select train-derived probe weights and statistics from a Torch ZIP without reading split payloads."""
    import hashlib
    import math
    import pickle
    import struct
    import zipfile

    import torch
    from ..data import SPECS
    from ..oof_probe import CoalitionProbe
    from ..stage2 import release

    class StorageIndex(release._Index):
        # Leave the persistent storage tuple symbolic. Tensor reconstruction stays disabled.
        dispatch = dict(release._Index.dispatch)
        dispatch[pickle.BINPERSID[0]] = lambda self: None

    path = paths.OUTPUT / "outputs" / "cache" / f"oof_cache_{ds}.pt"
    model = CoalitionProbe(SPECS[ds])
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as raw, zipfile.ZipFile(raw) as archive:
        members = [m for m in archive.infolist() if m.filename.endswith("/data.pkl")]
        if len(members) != 1 or members[0].compress_type != zipfile.ZIP_STORED:
            raise ValueError("Expected a single uncompressed Torch ZIP metadata record")
        info, = members
        prefix = info.filename.removesuffix("data.pkl")
        index = StorageIndex(raw)
        raw.seek(info.header_offset)
        header = raw.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid Torch ZIP local header")
        name_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
        start = raw.seek(name_bytes + extra_bytes, 1)
        index.end = start + info.file_size
        tree = index.load()
        if raw.tell() != index.end:
            raise ValueError("Metadata extent mismatch")
        def field(obj, name):
            return release._field(raw, obj, name)
        def text(obj):
            return release._text(raw, obj)
        if text(field(tree, "data_sha256")) != protocol.DATASETS[ds]["sha256"]:
            raise ValueError("Legacy probe data identity mismatch")
        def tensor(obj, dtype, shape, name):
            if not release._is_call(obj, "_rebuild_tensor_v2", ("torch._utils",)):
                raise ValueError("Unexpected deployment tensor constructor")
            storage, offset, dims, strides = obj.args[:4]
            tag, symbol, key, location, count = storage
            expected_symbol = {"int64": "LongStorage", "float32": "FloatStorage"}[dtype.name]
            if (text(tag) != "storage" or symbol != release._Global("torch", expected_symbol) or
                    text(location) != "cpu" or release._number(raw, offset) != 0 or
                    tuple(release._number(raw, d) for d in dims) != shape or
                    tuple(release._number(raw, d) for d in strides) != tuple(
                        math.prod(shape[i+1:]) for i in range(len(shape))) or
                    release._number(raw, count) != math.prod(shape) or not text(key).isdecimal()):
                raise ValueError("Unexpected deployment tensor storage layout at " + name)
            storage_member = archive.getinfo(prefix + "data/" + text(key))
            if storage_member.file_size != math.prod(shape) * dtype.itemsize:
                raise ValueError("Incorrect deployment storage size")
            payload = archive.read(storage_member)
            digest.update((name + "/" + dtype.name + "/" + str(shape)).encode())
            digest.update(payload)
            return torch.from_numpy(np.frombuffer(payload, dtype=dtype).copy().reshape(shape))

        state = field(tree, "deploy_state")
        restored = {}
        for name, target in sorted(model.state_dict().items()):
            restored[name] = tensor(field(state, name), target.numpy().dtype, tuple(target.shape), name)
        model.load_state_dict(restored)
        stats = {}
        for m in ("audio", "vision"):
            data = field(field(tree, "statistics"), m)
            d = getattr(SPECS[ds], m + "_dim")
            stats[m] = {k: tensor(field(data, k), np.dtype("<f4"), (d,), m + "/" + k) for k in ("mean", "std")}
    expected = {"mosi": "e013d401d737e3b1f276a98803b78d67f066827b9a997fca641178854e28400f",
                "sims": "1991eb0991bf686258243812668866729a56b2dc307863ba6186f58963bddd7c"}
    if digest.hexdigest() != expected[ds]:
        raise ValueError("Pinned deployment weights or normalization statistics changed")
    return model.eval(), stats


def _pilot_reference(ds, source, device):
    """Restore the exact locked independent experts used to construct the pilot archive."""
    from types import SimpleNamespace

    from transformers import AutoTokenizer, Qwen2Config

    from .. import stage15_io
    from ..data import SPECS
    from ..stage15_model import Stage15Model, TokenBatch15
    from ..stage2.experts import stream_backbone
    from ..trainer import restore_checkpoint
    from ..stage16_profile import peer
    from ..runtime import fingerprint
    from ..stage2.protocol import ARCHIVE_A

    historical = paths.OUTPUT / "outputs_stage16" / ARCHIVE_A
    manifest = protocol.read_json(historical / "protocol.json")
    if fingerprint(manifest) != ARCHIVE_A:
        raise ValueError("Historical expert manifest hash mismatch")
    config = stage15_io.locked_recipe(ds)
    recipe = config["recipe"]
    seed = protocol.SEEDS[0]
    files = [stage15_io.lock_path(ds)] + [
        stage15_io.base_dir(ds, recipe, seed, role) / "best_valid_mae.pt" for role in ("G", "T")]
    for path in files:
        if protocol.file_hash(path) != manifest["files"][str(path.relative_to(protocol.PROJECT))]:
            raise ValueError(f"Changed pinned expert/probe input at {path}")
    ctx = SimpleNamespace(dataset=ds, spec=SPECS[ds], sources=config["sources"],
                          backbone=Path(protocol.BACKBONES["qwen25_7b"]["path"]), device=device)
    g = Stage15Model(stream_backbone(ctx.backbone, device), ctx.spec.audio_dim, ctx.spec.vision_dim,
                     variant="G", backbone_mode=recipe["mode"], head=recipe["head"], checkpointing=True,
                     fp32_qk=True)
    record = stage15_io.check_base(ds, recipe, seed)
    if record["recipe_key"] != config["recipe_key"]:
        raise ValueError("Independent G checkpoint differs from the historical recipe")
    checkpoint = stage15_io.base_dir(ds, recipe, seed) / "best_valid_mae.pt"
    restore_checkpoint(g, checkpoint, record["identity"])
    g.eval()
    t = peer(g, ctx, config, seed)
    tok = AutoTokenizer.from_pretrained(ctx.backbone, local_files_only=True, use_fast=True)
    bos = Qwen2Config.from_pretrained(ctx.backbone, local_files_only=True).bos_token_id
    # Fixed prompt encodings may be cached. The Stage 2 measurement retokenizes each transcript.
    tokenize = TokenBatch15(tok, bos, {}, ds, recipe["max_text_tokens"])
    inputs = SimpleNamespace(source=source, tokenizer=tok, tokenize=tokenize)
    probe, stats = _legacy_probe(ds)
    return [SimpleNamespace(model=m, device=device, inputs=inputs, stats=stats, ids=source.ids)
            for m in (g, t)], probe.eval(), stats


def _stage2_file(key, name):
    """Verify a single pinned Stage 2 artifact without traversing unrelated receipts."""
    root = evaluation.STAGE2
    receipt = protocol.read_json(root / "receipts" / (key + ".json"))
    path = root / key / name
    if (receipt["protocol"] != protocol.STAGE2_ID or receipt["key"] != key or
            protocol.file_hash(path) != receipt["files"][name]):
        raise ValueError(f"Changed Stage 2 artifact at {path}")
    return path


def _reference(root, ds, device):
    from types import SimpleNamespace

    import torch
    from ..stage2 import experts, probe as old_probe
    from ..trainer import restore_checkpoint
    from ..stage2.profile import _measure, text_peer
    from .data import open_part

    old_root = evaluation.STAGE2
    seed = protocol.SEEDS[0]
    source = open_part(root, ds, "valid", "G")
    probedata = open_part(root, ds, "valid", "probe")
    if ds in ("mosi", "sims"):
        experts_live, probe, stats = _pilot_reference(ds, source, device)
        fit_path = _stage2_file("four_dataset", ds + "/fits.json")
    else:
        for role in ("G", "T"):
            key = f"{ds}/deploy/{role}/{seed}"
            for filename in ("checkpoint.pt", "run.json"):
                _stage2_file(key, filename)
        _stage2_file(f"{ds}/deploy/G/{seed}", "statistics.pt")
        _stage2_file(ds + "/probe", "deploy.pt")
        fit_path = _stage2_file(ds + "/fits", "fits.json")
        inputs = experts.ExpertInput(old_root, ds, "G", "valid")
        if inputs.source.ids != source.ids:
            raise ValueError("Independent checkpoint corpus has different row ordering")
        experts_live = []
        for role in ("G", "T"):
            run_dir = old_root / ds / "deploy" / role / str(seed)
            run = protocol.read_json(run_dir / "run.json")
            identity = run["identity"]
            if tuple(identity[k] for k in ("dataset", "role", "seed", "purpose", "input_sha256")) != (
                    ds, role, seed, "deploy", protocol.DATASETS[ds]["sha256"]):
                raise ValueError("Wrong independent deployment identity")
            model = (experts.make_model(ds, role, seed, device) if role == "G" else
                     text_peer(experts_live[0].model))
            if restore_checkpoint(model, run_dir / "checkpoint.pt", identity) != (run["best_epoch"], None):
                raise ValueError("Wrong independent deployment epoch")
            stats = (torch.load(run_dir / "statistics.pt", weights_only=True, map_location="cpu")
                     if role == "G" else None)
            experts_live.append(SimpleNamespace(device=device, inputs=inputs, ids=source.ids,
                                                model=model.eval(), stats=stats))
        probe, stats, _ = old_probe.load_deploy(old_root / ds / "probe", protocol.DATASETS[ds], "cpu")
    fits = protocol.read_json(fit_path)["fits"]
    return _measure(experts_live, fits, [evaluation.ARCHIVED_U], probedata, probe, stats)[evaluation.ARCHIVED_U]


def _time_live(call, device):
    from time import perf_counter
    import torch

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(10):
            call()
        sync()
        resident = 0
        if device.type == "cuda":
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        samples = []
        for _ in range(50):
            start = perf_counter()
            call()
            sync()
            samples.append(1000 * (perf_counter() - start))
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return {"median_ms": float(np.median(samples)), "mean_ms": float(np.mean(samples)),
            "p95_ms": float(np.quantile(samples, .95)), "peak_allocated_bytes": peak,
            "resident_allocated_bytes": resident, "peak_incremental_bytes": peak - resident,
            "warmup": 10, "repeats": 50}


def _candidate(root, ds, bb, variant, device):
    import torch
    from ..stage2.data import PreparedDataset, collate_batch
    from .data import make_collator, open_part
    from .probe import load_probe
    from .training import Predictor, _on_device

    predictor = Predictor(root, ds, bb, variant, protocol.SEEDS[0], "valid")
    if predictor.device != device:
        raise ValueError("Profiler and restored model must use the same device")
    probe_data = open_part(root, ds, "valid", "probe")
    if probe_data.ids != predictor.source.ids:
        raise ValueError("Expert/probe input IDs differ")
    probe, stats = load_probe(root, ds, device)
    probe_rows = PreparedDataset(probe_data, stats, labels=False)
    modalities = ("text", "audio", "vision")
    del probe.fusion, probe.conditions
    fits = protocol.read_json(protocol.cell_dir(root, ds, bb, variant) / "readouts" / "fits.json")
    raw_rows = PreparedDataset(predictor.source, predictor.stats, labels=False)
    collate = make_collator(predictor.tokenizer, bb, predictor.profile)
    model = predictor.model
    groups = model.named_parameter_partitions()
    parameters = {k: {"parameters": sum(p.numel() for _, p in group),
                       "bytes": sum(p.numel() * p.element_size() for _, p in group)}
                  for k, group in groups.items()}
    costs = {}
    for size in (1, 4):
        def deployment():
            batch = _on_device(collate([raw_rows[i] for i in range(size)]), device)
            endpoint = model(batch)
            table = {k: endpoint[k]["score"].float().cpu().numpy() for k in ("T", "G")}
            raw = collate_batch([probe_rows[i] for i in range(size)])
            batch_probe = _on_device(raw, device)
            states = [probe.text_pool(probe.text_projection(batch_probe["text"]), batch_probe["text_mask"])]
            for m in ("audio", "vision"):
                states.append(getattr(probe, m)(batch_probe[m], batch_probe[m + "_lengths"]))
            probs = torch.stack([head(h).softmax(-1) for head, h in zip(probe.heads, states, strict=True)], dim=1)
            table.update(presence=raw["presence"].numpy(), quality=raw["quality"].numpy(),
                         probabilities=probs.float().cpu().numpy())
            return readout.predict(fits, "R_anchor", table)[0]

        counts = [0] * len(model.layers)
        def record(i):
            def hook(module, args):
                counts[i] += 1
            return hook

        handles = [layer.register_forward_pre_hook(record(i)) for i, layer in enumerate(model.layers)]
        try:
            with torch.inference_mode():
                values = deployment()
            if counts != [1] * len(counts) or values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError("Candidate must make a single pass through every decoder block")
        finally:
            for hook in handles:
                hook.remove()
        batch = collate([raw_rows[i] for i in range(size)])
        torch.cuda.empty_cache()
        cost = _time_live(deployment, device)
        cost.update(ids=list(batch["id"]), forwards_per_batch=1, block_calls=counts,
                    tokens_per_stream=[{"batch_size": size, "padded_tokens": batch["input_ids"].numel(),
                                        "attended_tokens": int(batch["attention_mask"].sum())}],
                    live_probe_modalities=list(modalities), examples_per_second=1000*size/cost["mean_ms"],
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                    parameter_partitions=parameters,
                    probe_parameter_bytes=sum(p.numel()*p.element_size() for p in probe.parameters()))
        costs[str(size)] = cost
    return costs


def profile(root, ds, bb, variant):
    """Time raw prepared input through the host scalar on one allocation and one device."""
    import torch

    root = Path(root)
    cell = protocol.cell_dir(root, ds, bb, variant)
    if variant != "Full" or not torch.cuda.is_available():
        raise ValueError("A Full deployment and CUDA device are required for live profiling")
    device = torch.device("cuda", torch.cuda.current_device())
    cost = _candidate(root, ds, bb, variant, device)
    training = {kind: {str(i): protocol.read_json(protocol.fit_dir(root, ds, bb, variant, kind, i)
                                                  / "fit.json")["training_gpu_hours"] for i in indices}
                for kind, indices in (("oof", range(5)), ("deploy", protocol.SEEDS))}
    report = {"dataset": ds, "backbone": bb, "variant": variant, "split": "valid", "seed": protocol.SEEDS[0],
              "device": torch.cuda.get_device_name(device), "device_index": device.index,
              "node": socket.gethostname(), "job": os.environ.get('SLURM_JOB_ID', 'local'), "torch": str(torch.__version__),
              "device_bytes": torch.cuda.get_device_properties(device).total_memory, "training_gpu_hours": training,
              "scope": "Prepared transcripts, A/V and supplied text features through live tokenization, "
                       "per-fit normalization, encoders, probe heads and host readout",
              "candidate": cost}
    if bb == "qwen25_7b":
        gc.collect()
        torch.cuda.empty_cache()
        reference = _reference(root, ds, device)
        if any(cost[size]["ids"] != reference[size]["ids"] for size in cost):
            raise ValueError("Latency comparison must use the same clips")
        report.update(reference=reference, reference_method=evaluation.ARCHIVED_U,
                      reference_protocol=protocol.STAGE2_ID,
                      reference_probe="Original full-train visual probe and its training normalization statistics",
                      median_ratio={s: cost[s]["median_ms"]/reference[s]["median_ms"] for s in cost})
    path = cell / "costs" / "profile.json"
    protocol.atomic_json(path, report)
    return path


def _latency_gate(profile):
    if (profile["split"] != "valid" or profile["reference_protocol"] != protocol.STAGE2_ID or
            profile["reference_method"] != evaluation.ARCHIVED_U or profile["seed"] != protocol.SEEDS[0]):
        raise ValueError("Latency comparison uses an unregistered reference")
    ratios = {}
    for size in ("1", "4"):
        candidate, baseline = (profile[key][size] for key in ("candidate", "reference"))
        if (len(candidate["ids"]) != int(size) or candidate["ids"] != baseline["ids"] or
                candidate["forwards_per_batch"] != 1 or baseline["forwards_per_batch"] != 2):
            raise ValueError("Mismatched decoder streams or input IDs in latency profile")
        for cost in (candidate, baseline):
            if (cost["repeats"] != 50 or cost["warmup"] != 10 or
                    not all(np.isfinite(cost[k]) and cost[k] > 0 for k in ("median_ms", "p95_ms"))):
                raise ValueError("Invalid live latency protocol")
        ratios[size] = candidate["median_ms"] / baseline["median_ms"]
    return {"ratio": ratios["1"], "b4_ratio": ratios["4"], "threshold": .8,
            "passed": bool(ratios["1"] <= .8)}


def summary(root, phase, split, *, unlock_test=False):
    root = Path(root)
    phase = {"a": "3a", "b": "3b"}.get(phase.lower(), phase.lower())
    if phase not in ("3a", "3b") or split not in ("valid", "test") or (split == "test" and phase != "3b"):
        raise ValueError("Expected a registered phase/split")
    protocol.check_split(root, split, unlock_test=unlock_test)
    cells = (protocol.PHASE_A if phase == "3a" else
             tuple(c for c in protocol.CELLS if c[2] == "Full"))
    report = {"phase": phase, "split": split, "protocol": root.name, "primary": "R_anchor",
              "bootstrap_draws": 5000, "bootstrap_seed": 2026, "deployment_seeds": list(protocol.SEEDS),
              "datasets": {}, "passed": True}
    for ds in dict.fromkeys(c[0] for c in cells):
        cohorts, records, gates = {}, {}, {}
        costs = {}
        for dataset, bb, variant in cells:
            if ds != dataset:
                continue
            key = bb + "/" + variant
            records[key], cohorts[key] = _cohort(root, ds, bb, variant, split)
            if variant == "Full":
                path = protocol.cell_dir(root, ds, bb, variant) / "costs" / "profile.json"
                costs[bb] = protocol.read_json(path)
                if tuple(costs[bb][k] for k in ("dataset", "backbone", "variant")) != (ds, bb, variant):
                    raise ValueError(f"Wrong latency profile at {path}")
        first = next(iter(records.values()))
        for record in records.values():
            _same_rows(first, record)
        ids, z, _ = first
        comparisons, rules = {}, {}

        def decision(name, delta, rule):
            comparisons[name] = delta
            rules[name] = rule

        for bb in protocol.BACKBONES:
            errors = records[bb + "/Full"][2]
            if ds in ("sims", "simsv2"):
                for control in ("U_four", "R_anchor_shuffle"):
                    decision(f"{bb} {control} minus R_anchor", errors[control] - errors["R_anchor"], "superior")
            else:
                decision(f"{bb} R_anchor minus U_four", errors["R_anchor"] - errors["U_four"], "noninferior")
        errors = records["qwen25_7b/Full"][2]
        if phase == "3a":
            shared = records["qwen25_7b/Shared"][2]
            decision("7B Full/U_four minus Shared/U_four", errors["U_four"] - shared["U_four"], "noninferior")
        else:
            independent = _archive(ds, split, ids, z)
            decision("7B Full/R_anchor minus independent Stage 2/U_four",
                     errors["R_anchor"] - independent, "noninferior")
        for name, result in paired(ids, comparisons).items():
            gates[name] = _decision(result, rules[name])
        gates["7B Full/R_anchor B1 latency ratio"] = _latency_gate(costs["qwen25_7b"])
        dataset_passed = all(g["passed"] for g in gates.values())
        report["datasets"][ds] = {"cohorts": cohorts, "decisions": gates, "profiles": costs,
                                  "passed": dataset_passed, "clips": len(ids),
                                  "source_videos": len(readout._video_indices(ids))}
        report["passed"] &= dataset_passed
    directory = root / "reports" / phase / split
    directory.mkdir(parents=True, exist_ok=True)
    from .data import atomic_binary
    with atomic_binary(directory / (split + ".md")) as out:
        out.write(_markdown(report).encode("utf-8"))
    protocol.atomic_json(directory / "summary.json", report)
    return report


def _fmt(value):
    return "—" if value is None else f"{value:.5f}"


def _markdown(report):
    verdict = "PASS" if report["passed"] else "FAIL"
    rows = [f"# Stage {report['phase'].upper()} {report['split']} results", "", f"**{verdict}**", "",
            "MAE decision differences use normalized scores. Each of the 5,000 draws resamples source "
            "videos with replacement after averaging paired clip errors across deployment seeds. "
            "Superiority requires a positive lower 95% bound and gains in at least two seeds. "
            "Non-inferiority requires an upper 95% bound of at most 0.002.", ""]
    for ds, result in report["datasets"].items():
        rows += [f"## {ds.upper()}", "", f"{result['clips']} clips from {result['source_videos']} source videos.", "",
                 "| Decision | Estimate | Paired 95% CI | 1111 | 2222 | 3333 | Result |",
                 "|---|---:|---|---:|---:|---:|---|"]
        for name, g in result["decisions"].items():
            status = "PASS" if g["passed"] else "FAIL"
            if "ratio" in g:
                rows.append(f"| {name} | {_fmt(g['ratio'])} | — | — | — | — | {status} |")
            else:
                ci = ", ".join(map(_fmt, g["ci95"])) if g["ci95"] else "—"
                seeds = " | ".join(_fmt(g["by_seed"][str(s)]) for s in protocol.SEEDS)
                rows.append(f"| {name} | {_fmt(g['mean'])} | {ci} | {seeds} | {status} |")
        rows += ["", "### Live validation latency", "",
                 "| Backbone | Deployment | Device | Batch | Median ms | P95 ms | Peak GiB | Forwards |",
                 "|---|---|---|---:|---:|---:|---:|---:|"]
        notes = []
        for bb, p in result["profiles"].items():
            for method, label in (("candidate", "Full/R_anchor"), ("reference", "Independent U_four")):
                for size, c in p.get(method, {}).items():
                    rows.append(f"| {bb} | {label} | {p['device']} | {size} | {_fmt(c['median_ms'])} | "
                                f"{_fmt(c['p95_ms'])} | {_fmt(c['peak_allocated_bytes']/2**30)} | "
                                f"{c['forwards_per_batch']} |")
            if "reference_probe" in p:
                notes.append("Independent probe weights and workload — " + p["reference_probe"] + ".")
        rows.extend(["", *notes])
        for key, cohort in result["cohorts"].items():
            methods = cohort["methods"]
            columns = (["Corr", "Has0_acc_2", "Has0_F1_score", "Non0_acc_2", "Non0_F1_score", "Mult_acc_7"]
                       if ds in ("mosi", "mosei") else ["Corr", "Mult_acc_2", "F1_score", "Mult_acc_5"])
            rows += ["", f"### {key}", "",
                     "| Method | Native MAE | 1111 MAE | 2222 MAE | 3333 MAE | Seed SD | Normalized MAE | "
                     + " | ".join(columns) + " |", "|---|" + "---:|"*(6+len(columns))]
            for name, m in methods.items():
                values = [m["native_mae"], *(cohort["per_seed"][str(seed)]["methods"][name]["native_mae"]
                                             for seed in protocol.SEEDS), m["seed_sd_native_mae"], m["normalized_mae"],
                          *(m["native_metrics"].get(c) for c in columns)]
                rows.append(f"| {name} | " + " | ".join(map(_fmt, values)) + " |")
            rows += ["", "| Paired control gain (control MAE minus method MAE) | Normalized gain | 95% CI | Positive seeds |",
                     "|---|---:|---|---:|"]
            for name, m in cohort["control_gains"].items():
                ci = ", ".join(map(_fmt, m["ci95"])) if m["ci95"] else "—"
                rows.append(f"| {name} | {_fmt(m['mean'])} | {ci} | {m['positive_seeds']} |")
            if ds == "simsv2":
                recovery = cohort["secondary_guard_recovery"]
                verdict = "PASS" if recovery["passed"] else "FAIL"
                rows += ["", f"Secondary polarity recovery **{verdict}**. Recovery requires guard MAE no higher "
                         "than raw, both guard Acc-2 and weighted F1 at least as high as raw and C_G, and at "
                         "least one strict gain over raw. Values are whole-split means over the three seeds.", "",
                         "#### Polarity guard by absolute calibrated G score", "",
                         "| Seed | Bin | Clips | Readout | MAE | Acc-2 | Weighted F1 | Gained vs U_four | "
                         "Lost vs U_four | Guard gained | Guard lost |", "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
                for seed, seed_result in cohort["per_seed"].items():
                    for label, bin_result in seed_result["polarity_bins"].items():
                        for name, m in bin_result["methods"].items():
                            values = ([m[k] for k in ("mae", "acc2", "weighted_f1", "gained_vs_U_four", "lost_vs_U_four",
                                                       "guard_gained", "guard_lost")] if m else [None]*7)
                            rows.append(f"| {seed} | {label} | {bin_result['n']} | {name} | " +
                                        " | ".join(_fmt(x) if i < 3 or x is None else str(x)
                                                   for i, x in enumerate(values)) + " |")
    return "\n".join(rows) + "\n"
