"""Independent Round 11 text and multimodal experts, trained on the official train split."""
from collections import defaultdict
from dataclasses import asdict
from itertools import islice
import json
import math
from pathlib import Path
import resource
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

from ..evaluation import metrics
from ..runtime import atomic_target, fingerprint, write_json
from ..stage15_model import Stage15Model, TokenBatch15, sample_actions, task_loss15
from ..trainer import TrainConfig, parameter_groups, restore_checkpoint, save_checkpoint, seed_all
from .protocol import SEEDS

STREAM_BLOCK_BYTES = 16 * 1024**2
CONFIG = TrainConfig(epochs=8, patience=2, microbatch=4, accumulation=8)
# Native unaligned archive dimensions; exercise both maxima together on all four rows.
AV_CAPACITY = {"mosei": (500, 500), "simsv2": (925, 232)}


def require_device():
    if not torch.cuda.is_available():
        raise RuntimeError("A single allocated RTX 3090 is required")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if "3090" not in props.name or not 23 * 2**30 <= props.total_memory <= 25 * 2**30:
        raise RuntimeError(f"Pre-registered deployment device is a 24 GiB RTX 3090, received {props.name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU must support BF16")
    return device


def stream_backbone(directory, device):
    """Materialize only decoder parameters, one tensor at a time, directly on the target device."""
    directory = Path(directory)
    cfg = Qwen2Config.from_pretrained(directory, local_files_only=True)
    cfg._attn_implementation = "eager"
    # Transformers 4.44 preallocates per-layer rotary caches for ALL 131072 positions.
    # The identical RoPE frequencies grow on demand. The full backbone config stays intact.
    positions = cfg.max_position_embeddings
    cfg.max_position_embeddings = min(positions, 256)
    with torch.device("meta"):
        model = Qwen2Model(cfg)
    cfg.max_position_embeddings = positions
    weights = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = defaultdict(list)
    for name, param in model.named_parameters():
        key = "model." + name
        by_shard[weights[key]].append((key, name, param.shape))
    if sys.byteorder != "little":
        raise RuntimeError("Safetensors streaming requires a little-endian host")
    # Synchronous copies make this one host buffer reusable even for the vocabulary matrix.
    # Reading the file directly keeps a multi-GB mmap from remaining resident across parameters.
    block = bytearray(STREAM_BLOCK_BYTES)
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
    for shard, entries in sorted(by_shard.items()):
        path = directory / shard
        if path.parent != directory:
            raise ValueError("Expected local safetensors shard basename")
        size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            header_bytes = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 0 < header_bytes <= min(100_000_000, size - 8):
                raise ValueError(f"Invalid safetensors header size in {shard}")
            header = json.loads(stream.read(header_bytes))
            payload_start = 8 + header_bytes
            for key, name, shape in entries:
                info = header[key]
                dtype = dtypes.get(info["dtype"])
                if tuple(info["shape"]) != tuple(shape) or dtype is None:
                    raise ValueError(f"Incompatible decoder weight {key}")
                itemsize = torch.empty((), dtype=dtype).element_size()
                start, end = info["data_offsets"]
                if (not 0 <= start <= end <= size - payload_start
                        or end - start != shape.numel() * itemsize):
                    raise ValueError(f"Invalid safetensors payload offsets for {key}")
                dst = torch.empty(shape, dtype=torch.bfloat16, device=device)
                flat = dst.view(-1)
                stream.seek(payload_start + start)
                for offset in range(0, end - start, len(block)):
                    length = min(len(block), end - start - offset)
                    view = memoryview(block)[:length]
                    if stream.readinto(view) != length:
                        raise EOFError(f"Truncated decoder weight {key}")
                    src = torch.frombuffer(view, dtype=dtype)
                    flat.narrow(0, offset // itemsize, src.numel()).copy_(src, non_blocking=False)
                parent, attr = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), attr, nn.Parameter(dst, requires_grad=False))
    for layer in model.layers:
        old = layer.self_attn.rotary_emb
        rotary = type(old)(old.dim, old.max_position_embeddings, old.base, device=device)
        # Preserve FP32 inverse frequencies, as in the original transformer implementation.
        rotary.cos_cached = rotary.cos_cached.to(torch.bfloat16)
        rotary.sin_cached = rotary.sin_cached.to(torch.bfloat16)
        layer.self_attn.rotary_emb = rotary
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Unmaterialized decoder parameter or buffer")
    return model


def make_model(ds, role, seed, device):
    from .protocol import BACKBONE, DATASETS
    if role not in ("G", "T"):
        raise ValueError(f"Unknown expert role {role}")
    spec = DATASETS[ds]
    seed_all(seed)
    backbone = stream_backbone(BACKBONE, device)
    return Stage15Model(backbone, spec["audio_dim"], spec["vision_dim"], variant=role,
                        backbone_mode="lora_full", checkpointing=True, fp32_qk=True,
                        head={"mosi": "scalar", "sims": "hl_gauss"}[spec["profile"]])


def on_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


class ExpertRows:
    def __init__(self, source, stats, indices, donors, labels):
        from .data import PreparedDataset
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.donors = None if donors is None else np.asarray(donors, dtype=np.int64)
        if self.indices.ndim != 1 or ((self.indices < 0) | (self.indices >= len(source.ids))).any():
            raise ValueError("Invalid recipient indices")
        if self.donors is not None:
            if (labels or self.indices.shape != self.donors.shape
                    or ((self.donors < 0) | (self.donors >= len(source.ids))).any()):
                raise ValueError("Donors must be in-split, inference-only and aligned with recipients")
        self.rows = PreparedDataset(source, stats, labels=labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        recipient = int(self.indices[index])
        if self.donors is None:
            return self.rows[recipient]
        # The entire normalized donor A/V observation and its audit fields travel together.
        row = dict(self.rows[int(self.donors[index])])
        row.update(id=self.source.ids[recipient], raw_text=self.source.raw_text[recipient])
        return row


class ExpertInput:
    def __init__(self, root, ds, role, split):
        from .data import Prepared
        from .protocol import BACKBONE, DATASETS
        self.role = role
        self.source = Prepared(Path(root) / ds / "prepare", split, role)
        tok = AutoTokenizer.from_pretrained(BACKBONE, local_files_only=True, use_fast=True)
        bos = Qwen2Config.from_pretrained(BACKBONE, local_files_only=True).bos_token_id
        self.tokenizer = tok
        self.tokenize = TokenBatch15(tok, bos, {split: self.source}, DATASETS[ds]["profile"],
                                     CONFIG.max_text_tokens)

    def collate(self, rows):
        batch = self.tokenize(rows)
        if self.role == "T":
            # Stage15Model uses the shape of presence for its zero gate tensor.
            batch["presence"] = torch.zeros(len(rows), 2, dtype=torch.bool)
        return batch

    def loader(self, stats, indices=None, *, donors=None, labels=False, seed=0, shuffle=False, size=4):
        if indices is None:
            indices = np.arange(len(self.source.ids))
        if donors is not None and self.role != "G":
            raise ValueError("Joint donor replacement applies only to the multimodal expert")
        rows = ExpertRows(self.source, stats, indices, donors, labels)
        return DataLoader(rows, batch_size=size, shuffle=shuffle, num_workers=0,
                          collate_fn=self.collate, generator=torch.Generator().manual_seed(seed + 73))


@torch.inference_mode()
def predict_stream(model, stream, device, expected_ids):
    model.eval()
    ids, values = [], []
    for raw in stream:
        ids.extend(raw["id"])
        values.append(model(on_device(raw, device))["z_hat"].reshape(-1).float().cpu().numpy())
    scores = np.concatenate(values)
    if ids != list(expected_ids) or scores.shape != (len(ids),) or not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores or prediction ID/order mismatch")
    return scores


def train(model, loader, *, profile, scale, seed, device, out, identity, selection=None, fixed=None):
    """Use whole-window denominators and keep each role's 8-epoch scheduler on fixed refits."""
    if (selection is None) == (fixed is None) or fixed is not None and not 1 <= fixed <= CONFIG.epochs:
        raise ValueError("Specify either inner selection or a valid fixed epoch count")
    steps = math.ceil(len(loader) / CONFIG.accumulation) * CONFIG.epochs
    if not steps:
        raise ValueError("Empty fit split")
    warmup = max(1, math.ceil(steps * CONFIG.warmup))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = min(1., (step - warmup) / max(1, steps - warmup))
        return .5 * (1 + math.cos(math.pi * phase))

    groups = parameter_groups(model, CONFIG)
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    history, best, epoch_selected = [], math.inf, 0
    checkpoint = Path(out) / "checkpoint.pt"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(1, (fixed or CONFIG.epochs) + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed + 10000 + epoch)
        iterator = iter(loader)
        seen, total = 0, 0.
        while window := list(islice(iterator, CONFIG.accumulation)):
            n = sum(raw["labels"].numel() for raw in window)
            signs = sum(int((b["labels"] != 0).sum()) for b in window) if profile == "mosi" else n
            optimizer.zero_grad(set_to_none=True)
            for raw in window:
                b = on_device(raw, device)
                action = sample_actions(len(b["id"]), rng) if model.variant == "G" else None
                loss = task_loss15(model(b, gate_override=action), b, profile, scale, (n, signs))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite expert training loss")
                loss.backward()
                total += float(loss.detach()) * n
            nn.utils.clip_grad_norm_(params, CONFIG.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            seen += n
        entry = {"epoch": epoch, "train_loss": total / seen, "optimizer_steps": scheduler.last_epoch}
        if selection is not None:
            stream, ids, y = selection
            values = predict_stream(model, stream, device, ids)
            mae = metrics(profile, y, values * scale)["selection_mae"]
            entry["inner_native_mae"] = mae
            if mae < best:
                best, epoch_selected = mae, epoch
                save_checkpoint(model, checkpoint, identity=identity, epoch=epoch, valid_mae=mae)
        history.append(entry)
        if selection is not None and epoch - epoch_selected >= CONFIG.patience:
            break
    if fixed is not None:
        best, epoch_selected = None, fixed
        save_checkpoint(model, checkpoint, identity=identity, epoch=fixed, valid_mae=None)
    if restore_checkpoint(model, checkpoint, identity) != (epoch_selected, best):
        raise RuntimeError("Restored expert checkpoint disagrees with selected epoch")
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    return {"best_epoch": epoch_selected, "inner_native_mae": best, "history": history,
            "scheduler_horizon_steps": steps, "elapsed_seconds": seconds,
            "training_gpu_hours": seconds / 3600 if device.type == "cuda" else None,
            "identity": identity, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else None, "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if device.type == "cuda" else None}


def _statistics(source, fit, role, out):
    from .data import fit_statistics
    if role == "T":
        return None
    stats = fit_statistics(source, fit)
    with atomic_target(Path(out) / "statistics.pt") as dest:
        torch.save(stats, dest)
    return stats


def _identity(ds, role, seed, fit_ids, purpose, **extra):
    from .protocol import DATASETS
    return {"dataset": ds, "role": role, "seed": seed, "input_sha256": DATASETS[ds]["sha256"],
            "purpose": purpose, "fit_ids_sha256": fingerprint(fit_ids), "config": asdict(CONFIG), **extra}


def oof_task(root, ds, role, fold, out):
    from .data import grouped_plan
    from .protocol import DATASETS
    if fold not in range(3):
        raise ValueError("Expected a registered outer fold")
    device = require_device()
    seed = 2026 + fold
    inputs = ExpertInput(root, ds, role, "train")
    ids = inputs.source.ids
    plan = grouped_plan(ids)[fold]
    fit, stop, held = (plan[k] for k in ("fit", "early_stop", "outer_held"))
    roles = {k: [ids[i] for i in plan[k]] for k in ("fit", "early_stop", "outer_held")}
    stats = _statistics(inputs.source, fit, role, out)
    model = make_model(ds, role, seed, device)
    identity = _identity(ds, role, seed, roles["fit"], "oof", fold=fold,
                         early_stop_ids_sha256=fingerprint(roles["early_stop"]),
                         held_ids_sha256=fingerprint(roles["outer_held"]))
    spec = DATASETS[ds]
    run = train(model, inputs.loader(stats, fit, labels=True, shuffle=True, seed=seed),
                selection=(inputs.loader(stats, stop), roles["early_stop"], inputs.source.labels[stop]),
                profile=spec["profile"], scale=spec["scale"], device=device, seed=seed,
                out=out, identity=identity)
    scores = predict_stream(model, inputs.loader(stats, held), device, roles["outer_held"])
    np.savez(Path(out) / "held.npz", ids=np.asarray(roles["outer_held"], dtype=str), scores=scores)
    write_json(Path(out) / "run.json", dict(run, sample_roles=roles))


def deploy_task(root, ds, role, seed, out):
    from .protocol import DATASETS
    if seed not in SEEDS:
        raise ValueError("Unregistered deployment seed")
    device = require_device()
    spec = DATASETS[ds]
    epochs = []
    for fold in range(3):
        log = json.loads((Path(root) / ds / "oof" / role / str(fold) / "run.json").read_text())
        origin = log["identity"]
        if (origin["dataset"], origin["role"], origin["fold"], origin["input_sha256"]) != (
                ds, role, fold, spec["sha256"]):
            raise ValueError("OOF epoch source disagrees with deployment configuration")
        epochs.append(log["best_epoch"])
    inputs = ExpertInput(root, ds, role, "train")
    fit = np.arange(len(inputs.source.ids))
    stats = _statistics(inputs.source, fit, role, out)
    model = make_model(ds, role, seed, device)
    identity = _identity(ds, role, seed, inputs.source.ids, "deploy", fold_best_epochs=epochs)
    run = train(model, inputs.loader(stats, fit, labels=True, shuffle=True, seed=seed),
                fixed=int(median(epochs)), profile=spec["profile"], scale=spec["scale"],
                device=device, seed=seed, out=out, identity=identity)
    write_json(Path(out) / "run.json", run)


class Predictor:
    """Use matching deployed statistics and adapter. Donor indices refer to the same split."""
    def __init__(self, root, ds, role, seed, split, *, model=None):
        from .protocol import DATASETS
        self.device = require_device()
        directory = Path(root) / ds / "deploy" / role / str(seed)
        run = json.loads((directory / "run.json").read_text())
        identity = run["identity"]
        if (identity["dataset"], identity["role"], identity["seed"], identity["purpose"],
                identity["input_sha256"]) != (ds, role, seed, "deploy", DATASETS[ds]["sha256"]):
            raise ValueError("Deployment checkpoint origin differs from requested predictor")
        self.model = make_model(ds, role, seed, self.device) if model is None else model
        if self.model.variant != role:
            raise ValueError("Requested model has a different expert role")
        if restore_checkpoint(self.model, directory / "checkpoint.pt", identity) != (run["best_epoch"], None):
            raise ValueError("Unexpected deployment checkpoint epoch")
        self.model.eval()
        self.inputs = ExpertInput(root, ds, role, split)
        self.stats = (torch.load(directory / "statistics.pt", map_location="cpu", weights_only=True)
                      if role == "G" else None)
        self.ids = self.inputs.source.ids

    def predict(self, indices=None, *, donors=None):
        ix = np.arange(len(self.ids)) if indices is None else np.asarray(indices)
        return predict_stream(self.model, self.inputs.loader(self.stats, ix, donors=donors),
                              self.device, [self.ids[i] for i in ix])


def rss_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux process RSS unavailable")


def max_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def measure_reader(root, ds, split):
    """Measure isolated G+probe reader growth before any Qwen allocation or shard reads."""
    from .data import Prepared, PreparedDataset, collate_batch
    from .protocol import DATASETS
    spec = DATASETS[ds]
    baseline = rss_bytes()
    prior_peak = max_rss_bytes()
    inputs = ExpertInput(root, ds, "G", split)
    prepared = Prepared(Path(root) / ds / "prepare", split, "probe")
    # Statistics values do not change the allocations in normalization or clipped pooling.
    stats = {name: {"mean": np.zeros(spec[name + "_dim"], np.float32),
                    "std": np.ones(spec[name + "_dim"], np.float32)} for name in ("audio", "vision")}
    indices = np.linspace(0, len(prepared.ids) - 1, min(32, len(prepared.ids)), dtype=int)
    window = list(inputs.loader(stats, indices))
    probe_view = PreparedDataset(prepared, stats, indices, labels=False)
    probe_batch = collate_batch([probe_view[i] for i in range(min(4, len(probe_view)))])
    current, peak = rss_bytes(), max_rss_bytes()
    growth = max(0, current - baseline, peak - max(prior_peak, baseline))
    return {"split": split, "expert_accumulation_batches": len(window),
            "probe_batch_rows": len(probe_batch["id"]), "rss_before_bytes": baseline,
            "rss_with_batches_bytes": current, "peak_before_bytes": prior_peak,
            "peak_after_bytes": peak, "incremental_bytes": growth,
            "target_bytes": 2_000_000_000, "within_target": growth <= 2_000_000_000}


def host_memory():
    peak = max_rss_bytes()
    target = 12 * 2**30
    return {"process_max_rss_bytes": peak, "process_rss_target_bytes": target,
            "process_rss_within_target": peak <= target,
            "job_memory_budget_bytes": 20 * 2**30, "within_job_budget": peak <= 20 * 2**30}


def preflight_task(root, ds, out):
    from .protocol import DATASETS
    device = require_device()
    torch.cuda.reset_peak_memory_stats(device)
    reader = measure_reader(root, ds, "train")
    if reader.get("within_target") is False:
        raise MemoryError(f"{ds} data reader incremental RSS exceeded 2 GB budget: {reader}")
    inputs = ExpertInput(root, ds, "G", "train")
    spec = DATASETS[ds]
    audio_length, vision_length = AV_CAPACITY[ds]
    batch = {"id": [f"preflight-{i}" for i in range(4)], "bos_id": inputs.tokenize.bos,
             **inputs.tokenize.fixed_ids, "token_ids": torch.full((4, 128), inputs.tokenize.bos),
             "token_mask": torch.ones(4, 128, dtype=torch.bool), "presence": torch.ones(4, 2, dtype=torch.bool),
             "labels": torch.tensor([-.8, -.25, 0., .6]) * spec["scale"]}
    rng = torch.Generator().manual_seed(2026)
    for key, length in (("audio", audio_length), ("vision", vision_length)):
        max_seen = int(inputs.source.sequences[key].index[:, 2].max())
        if not 0 < max_seen <= length:
            raise ValueError(f"Training {key} maximum {max_seen} exceeds registered capacity {length}")
        batch[key] = torch.randn(4, length, spec[key + "_dim"], generator=rng)
        batch[key + "_lengths"] = torch.full((4,), length)
    batch = on_device(batch, device)
    model = make_model(ds, "G", 2026, device).train()
    trainables = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameter_groups(model, CONFIG))
    torch.cuda.synchronize(device)
    start = perf_counter()
    # Measure a steady-state window with initialized Adam moments and accumulated gradients.
    for microbatches in (1, CONFIG.accumulation):
        opt.zero_grad(set_to_none=True)
        window_loss = 0.
        for _ in range(microbatches):
            loss = task_loss15(model(batch), batch, spec["profile"], spec["scale"]) / microbatches
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite worst-case step loss")
            loss.backward()
            window_loss += float(loss.detach())
        norm = nn.utils.clip_grad_norm_(trainables, CONFIG.gradient_clip, error_if_nonfinite=True)
        opt.step()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_reserved(device)
    if peak > 24 * 2**30:
        raise RuntimeError("Worst-case training step exceeds 24 GiB")
    write_json(Path(out) / "preflight.json", {
        "dataset": ds, "device": torch.cuda.get_device_name(device), "device_bytes":
        torch.cuda.get_device_properties(device).total_memory, "batch_size": 4, "raw_tokens": 128,
        "audio_frames": audio_length, "vision_frames": vision_length, "both_present": 4, "data_reader_rss": reader,
        **host_memory(),
        "loss": window_loss, "gradient_norm": float(norm),
        "elapsed_seconds": perf_counter() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": peak, "reference_peak_gib": 16.2,
        "allocated_minus_reference_gib": torch.cuda.max_memory_allocated(device) / 2**30 - 16.2,
        "optimizer_steps": 2, "steady_state_accumulation": CONFIG.accumulation,
        "pass": True})
