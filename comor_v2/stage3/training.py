"""Stage 3 paired endpoint training, epoch snapshots and split-ordered inference."""
import fcntl
from itertools import islice
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import protocol
from .backends import load_tokenizer
from .data import fit_statistics, grouped_plan, make_loader, open_part, save_npz, save_torch
from .model import build_model

EPOCHS = 8
PATIENCE = 2
MICROBATCH = 4
ACCUMULATION = 8


def _on_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _device():
    # The worker exports this before any CUDA context is created. Set the
    # same default for a direct fit or predictor in a fresh interpreter.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda", torch.cuda.current_device())


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def histogram_targets(z):
    anchors = torch.arange(-15, 16, device=z.device, dtype=torch.float32) / 15
    edges = torch.cat((anchors[:1], (anchors[1:] + anchors[:-1]) / 2, anchors[-1:]))
    cdf = .5 * (1 + torch.erf((edges - z[:, None]) / (.05 * math.sqrt(2))))
    mass = cdf.diff(dim=1)
    return mass / mass.sum(dim=1, keepdim=True)


def make_optimizers(model, horizon):
    if horizon < 1:
        raise ValueError("Empty scheduler horizon")
    partitions = model.named_parameter_partitions()
    main_groups = []
    for name, lr, decay in (("main", 3e-4, .01), ("lora", 5e-5, .01), ("carrier", 3e-5, 0.)):
        params = [p for _, p in partitions[name]]
        if params:
            main_groups.append(dict(name=name, params=params, lr=lr, weight_decay=decay))
    optimizers = {"main": torch.optim.AdamW(main_groups)}
    for key, prefix in (("signed", "signed_heads."), ("histogram", "private_histograms.")):
        params = [p for name, p in partitions["aux"] if name.startswith(prefix)]
        if params:
            optimizers[key] = torch.optim.AdamW(params, lr=3e-4, weight_decay=.01)
    covered = [id(p) for opt in optimizers.values() for g in opt.param_groups for p in g["params"]]
    if len(covered) != len(set(covered)) or set(covered) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Trainable parameter partition mismatch")
    warmup = max(1, math.ceil(.06 * horizon))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = min(1., (step - warmup) / max(1, horizon - warmup))
        return .5 * (1 + math.cos(math.pi * phase))

    return optimizers, {key: torch.optim.lr_scheduler.LambdaLR(opt, factor) for key, opt in optimizers.items()}


def step_window(model, window, ds, optimizers, schedulers, *, private_histogram=True, aux_enabled=True):
    """Accumulate losses with effective-batch denominators and independent clipping."""
    spec = protocol.DATASETS[ds]
    english = spec["profile"] == "mosi"
    n = sum(b["labels"].numel() for b in window)
    signs = sum(int((b["labels"] != 0).sum()) for b in window) if english else n
    signed_count = n + sum(int(b["presence"].sum()) for b in window)
    device = next(model.parameters()).device
    active = {"main": optimizers["main"]}
    if aux_enabled:
        active["signed"] = optimizers["signed"]
        if english and private_histogram:
            active["histogram"] = optimizers["histogram"]
    for opt in optimizers.values():
        opt.zero_grad(set_to_none=True)
    model.train()
    totals = dict.fromkeys(active, 0.)
    for raw in window:
        batch = _on_device(raw, device)
        out = model(batch)
        z = batch["labels"].float().reshape(-1) / spec["scale"]
        positive = (z > 0).float()
        valid = (z != 0) if english else torch.ones_like(z, dtype=torch.bool)
        target = histogram_targets(z) if not english or "histogram" in active else None
        losses = {}
        for role in ("T", "G"):
            head = out[role]
            score = head["score"].float()
            endpoint = F.smooth_l1_loss(score, z, beta=.1, reduction="sum") / n
            for logits, weight in ((head["polarity"].float(), .05), (score / .1, .02)):
                term = F.binary_cross_entropy_with_logits(logits, positive, reduction="none")
                endpoint = endpoint + weight * term.masked_fill(~valid, 0).sum() / max(signs, 1)
            if target is not None:
                ce = -(target * head["logits"].float().log_softmax(-1)).sum() / n
                if english:
                    losses["histogram"] = losses.get("histogram", 0.) + .5 * .20 * ce
                else:
                    endpoint = endpoint + .20 * ce
            losses["main"] = losses.get("main", 0.) + .5 * endpoint
        if "signed" in active:
            signed = out["signed"].float()
            present = torch.cat((torch.ones_like(valid[:, None]), batch["presence"].bool()), dim=1)
            signed_loss = F.smooth_l1_loss(signed, z[:, None].expand_as(signed), beta=.1, reduction="none")
            losses["signed"] = signed_loss.masked_fill(~present, 0).sum() / signed_count
        for key in active:
            loss = losses[key]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite " + key + " loss")
            loss.backward()
            totals[key] += float(loss.detach())
    for key, opt in active.items():
        params = [p for g in opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        schedulers[key].step()
    return totals


@torch.inference_mode()
def predict_rows(model, source, loader, *, gamma_override=None, return_gamma=False, query_off=False):
    """Use each minibatch's recipient IDs to gather its full-split gamma rows."""
    model.eval()
    device = next(model.parameters()).device
    by_id = {sid: i for i, sid in enumerate(source.ids)}
    if len(by_id) != len(source.ids):
        raise ValueError("Expected unique source IDs")
    override = torch.as_tensor(gamma_override) if gamma_override is not None else None
    if override is not None:
        if override.ndim and (override.ndim != 4 or override.shape[:2] != (len(by_id), 4)
                              or override.shape[2] < 1 or override.shape[3] != 2):
            raise ValueError("Expected scalar gamma or full-split [N,4,K,2] overrides")
        if not torch.isfinite(override).all() or (override < 0).any() or (override > 1).any():
            raise ValueError("Gamma override outside [0,1]")
    rows, ids = {}, []
    for raw in loader:
        batch_ids = raw["id"]
        forced = override
        if override is not None and override.ndim:
            indices = torch.tensor([by_id[sid] for sid in batch_ids], device=override.device)
            forced = override.index_select(0, indices)
        out = model(_on_device(raw, device), gamma_override=forced, return_gamma=return_gamma,
                    query_off=query_off)
        outputs = {k: out[k]["score"] for k in ("T", "G")}
        outputs.update({f"logits_{k}": out[k]["logits"] for k in ("T", "G")})
        outputs.update({f"polarity_{k}": out[k]["polarity"] for k in ("T", "G")})
        outputs["signed"] = out["signed"]
        if return_gamma:
            outputs["gamma"] = out["gamma"]
        for k, tensor in outputs.items():
            value = tensor.float().cpu().numpy()
            if len(value) != len(batch_ids) or not np.isfinite(value).all():
                raise ValueError("Nonfinite or misaligned predictions for " + k)
            rows.setdefault(k, []).append(value)
        ids.extend(batch_ids)
    if not ids:
        raise ValueError("Empty prediction stream")
    return dict(ids=np.asarray(ids, dtype=str), **{k: np.concatenate(v) for k, v in rows.items()})


def _weights(model):
    return {name: p.detach().to("cpu", copy=True) for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def _restore(model, weights):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError("Trainable checkpoint names differ from model")
    for name, p in params.items():
        value = weights[name]
        if p.shape != value.shape or p.dtype != value.dtype:
            raise ValueError("Incompatible checkpoint parameter " + name)
        p.copy_(value)


def _base_identity(root, ds, bb, variant, kind, index):
    return {"protocol": Path(root).name, "dataset": ds, "backbone": bb, "variant": variant,
            "kind": kind, "index": int(index), "raw_sha256": protocol.DATASETS[ds]["sha256"]}


def _verified_fit(directory, base):
    note = protocol.read_json(directory / "fit.json")
    if any(note["identity"].get(k) != v for k, v in base.items()):
        raise ValueError("Committed fit identity mismatch")
    pred = "held.npz" if base["kind"] == "oof" else "valid.npz"
    if set(note["sha256"]) != {"checkpoint.pt", pred}:
        raise ValueError("Incomplete fit artifact inventory")
    for name, digest in note["sha256"].items():
        if protocol.file_hash(directory / name) != digest:
            raise ValueError("Committed fit artifact differs: " + name)
    return note


def _load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


class Predictor:
    def __init__(self, root, ds, bb, variant, seed, split, *, unlock_test=False):
        protocol.check_split(root, split, unlock_test=unlock_test)
        directory = protocol.fit_dir(root, ds, bb, variant, "deploy", seed)
        base = _base_identity(root, ds, bb, variant, "deploy", seed)
        note = _verified_fit(directory, base)
        checkpoint = _load(directory / "checkpoint.pt")
        if checkpoint["identity"] != note["identity"] or checkpoint["epoch"] != note["best_epoch"]:
            raise ValueError("Deployment checkpoint identity or epoch mismatch")
        self.source = open_part(root, ds, split, "G", unlock_test=unlock_test)
        self.stats = checkpoint["statistics"]
        self.device = _device()
        self.model = build_model(bb, variant, ds, self.device)
        _restore(self.model, checkpoint["weights"])
        self.model.eval()
        self.tokenizer = load_tokenizer(bb)
        self.backbone, self.profile = bb, protocol.DATASETS[ds]["profile"]

    def predict(self, indices=None, *, donors=None, gamma_override=None, return_gamma=False, query_off=False):
        loader = make_loader(self.source, self.stats, indices, self.tokenizer, self.backbone,
                             self.profile, donors=donors, batch_size=MICROBATCH)
        return predict_rows(self.model, self.source, loader, gamma_override=gamma_override,
                            return_gamma=return_gamma, query_off=query_off)


def infer(root, ds, bb, variant, seed, split, *, unlock_test=False):
    return Predictor(root, ds, bb, variant, seed, split, unlock_test=unlock_test).predict()


def _rng(device, loaders):
    algo, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (algo, keys.tolist(), pos, has_gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "loaders": {k: v.generator.get_state() for k, v in loaders.items()}}


def _restore_rng(state, device, loaders):
    random.setstate(state["python"])
    algo, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algo, np.asarray(keys, np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    for k, loader in loaders.items():
        loader.generator.set_state(state["loaders"][k])


def _selection(model, source, loader, indices, scale):
    rows = predict_rows(model, source, loader)
    if not np.array_equal(rows["ids"], np.asarray(source.ids)[indices]):
        raise ValueError("Inner holdout ID order mismatch")
    native = np.asarray(source.labels[indices], dtype=np.float64)
    errors = {k: float(np.mean(np.abs(native - rows[k].astype(np.float64) * scale))) for k in ("T", "G")}
    return dict(errors, mean=(errors["T"] + errors["G"]) / 2)


def _run_epochs(model, source, loaders, stop_indices, *, ds, identity, stats, resume_path, resumed, limit):
    device = next(model.parameters()).device
    horizon = math.ceil(len(loaders["fit"]) / ACCUMULATION) * EPOCHS
    optimizers, schedulers = make_optimizers(model, horizon)
    history, best_epoch, best, best_weights = [], 0, None, None
    elapsed = allocated = reserved = 0
    if resumed is not None:
        _restore(model, resumed["current"])
        for key in optimizers:
            optimizers[key].load_state_dict(resumed["optimizers"][key])
            schedulers[key].load_state_dict(resumed["schedulers"][key])
        history, best_epoch, best = resumed["history"], resumed["best_epoch"], resumed["best"]
        best_weights = resumed["best_weights"]
        elapsed, allocated, reserved = (resumed[k] for k in ("elapsed", "allocated", "reserved"))
        completed = len(history)
        if not 1 <= best_epoch <= completed <= limit or any(
                sched.last_epoch != completed * (horizon // EPOCHS) for sched in schedulers.values()):
            raise ValueError("Inconsistent epoch or scheduler state in resume snapshot")
        _restore_rng(resumed["rng"], device, loaders)
        resumed.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history) + 1, limit + 1):
        if "stop" in loaders and history and len(history) - best_epoch >= PATIENCE:
            break
        started = perf_counter()
        seen, totals = 0, dict.fromkeys(optimizers, 0.)
        iterator = iter(loaders["fit"])
        while window := list(islice(iterator, ACCUMULATION)):
            n = sum(b["labels"].numel() for b in window)
            losses = step_window(model, window, ds, optimizers, schedulers)
            for k, v in losses.items():
                totals[k] += n * v
            seen += n
        entry = {"epoch": epoch, "losses": {k: v / seen for k, v in totals.items()},
                 "optimizer_steps": schedulers["main"].last_epoch}
        current = _weights(model)
        if "stop" in loaders:
            error = _selection(model, source, loaders["stop"], stop_indices, protocol.DATASETS[ds]["scale"])
            entry["inner_native_mae"] = error
            if best is None or error["mean"] < best:
                best, best_epoch, best_weights = error["mean"], epoch, current
        else:
            best_epoch, best_weights = epoch, current
        history.append(entry)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = max(allocated, torch.cuda.max_memory_allocated(device))
            reserved = max(reserved, torch.cuda.max_memory_reserved(device))
        elapsed += perf_counter() - started
        save_torch(resume_path, dict(identity=identity, statistics=stats, current=current, best_weights=best_weights,
                                     optimizers={k: v.state_dict() for k, v in optimizers.items()},
                                     schedulers={k: v.state_dict() for k, v in schedulers.items()},
                                     rng=_rng(device, loaders), best_epoch=best_epoch, best=best, history=history,
                                     elapsed=elapsed, allocated=allocated, reserved=reserved))
    _restore(model, best_weights)
    return best_weights, {"history": history, "best_epoch": best_epoch, "inner_native_mae": best,
                          "epochs_run": len(history), "elapsed_seconds": elapsed,
                          "training_gpu_hours": elapsed / 3600 if device.type == "cuda" else 0.,
                          "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
                          "scheduler_horizon_steps": horizon}


def _fold_epochs(root, ds, bb, variant, plans, ids):
    epochs = []
    for k, plan in enumerate(plans):
        directory = protocol.fit_dir(root, ds, bb, variant, "oof", k)
        note = _verified_fit(directory, _base_identity(root, ds, bb, variant, "oof", k))
        role_hashes = {name: protocol.fingerprint([ids[i] for i in rows]) for name, rows in plan.items()}
        if (note["identity"]["roles"] != role_hashes or
                type(note["best_epoch"]) != int or not 1 <= note["best_epoch"] <= EPOCHS):
            raise ValueError("Fold identity or selected epoch mismatch")
        epochs.append(note["best_epoch"])
    return epochs


def train_fit(root, ds, bb, variant, kind, index):
    directory = protocol.fit_dir(root, ds, bb, variant, kind, index)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _train_fit(root, ds, bb, variant, kind, index, directory)


def _train_fit(root, ds, bb, variant, kind, index, directory):
    source = open_part(root, ds, "train", "G")
    plans = grouped_plan(source.ids)
    seed = 2026 + index if kind == "oof" else index
    fold_epochs = None
    if kind == "oof":
        plan = plans[index]
        fit, stop, held = (plan[k] for k in ("fit", "early_stop", "outer_held"))
        output_source, limit, output_name = source, EPOCHS, "held.npz"
    else:
        fold_epochs = _fold_epochs(root, ds, bb, variant, plans, source.ids)
        limit = int(np.median(fold_epochs))
        fit = np.arange(len(source.ids))
        plan, stop, held = {"fit": fit}, None, None
        output_source, output_name = open_part(root, ds, "valid", "G"), "valid.npz"
    roles = {k: [source.ids[i] for i in rows] for k, rows in plan.items()}
    base = _base_identity(root, ds, bb, variant, kind, index)
    identity = dict(base, seed=seed, roles={k: protocol.fingerprint(v) for k, v in roles.items()},
                    prediction_ids_sha256=protocol.fingerprint(
                        roles["outer_held"] if kind == "oof" else list(output_source.ids)),
                    fold_best_epochs=fold_epochs, limit=limit, horizon_epochs=EPOCHS,
                    patience=PATIENCE, microbatch=MICROBATCH, accumulation=ACCUMULATION)
    paths = [directory / name for name in ("checkpoint.pt", output_name, "fit.json")]
    resume_path = directory / "resume.pt"
    if paths[-1].exists():
        if _verified_fit(directory, base)["identity"] != identity:
            raise ValueError("Committed fit roles or schedule differ")
        resume_path.unlink(missing_ok=True)
        return paths

    device = _device()
    _seed(seed)
    resumed = _load(resume_path) if resume_path.exists() else None
    if resumed is not None and resumed["identity"] != identity:
        raise ValueError("Resume snapshot belongs to a different fit or schedule")
    stats = fit_statistics(source, fit) if resumed is None else resumed["statistics"]
    tokenizer = load_tokenizer(bb)
    profile = protocol.DATASETS[ds]["profile"]

    def loader(part, indices, **kwargs):
        return make_loader(part, stats, indices, tokenizer, bb, profile, seed=seed,
                           batch_size=MICROBATCH, **kwargs)

    loaders = {"fit": loader(source, fit, labels=True, shuffle=True)}
    if stop is not None:
        loaders["stop"] = loader(source, stop)
    model = build_model(bb, variant, ds, device)
    weights, report = _run_epochs(model, source, loaders, stop, ds=ds, identity=identity, stats=stats,
                                  resume_path=resume_path, resumed=resumed, limit=limit)
    rows = predict_rows(model, output_source, loader(output_source, held))
    if protocol.fingerprint(rows["ids"].tolist()) != identity["prediction_ids_sha256"]:
        raise ValueError("Output predictions and held/validation IDs differ")
    save_torch(paths[0], {"identity": identity, "epoch": report["best_epoch"], "weights": weights,
                          "statistics": stats})
    save_npz(paths[1], **rows)
    report.update(identity=identity, sample_roles=roles,
                  sha256={p.name: protocol.file_hash(p) for p in paths[:2]})
    protocol.atomic_json(paths[-1], report)
    resume_path.unlink(missing_ok=True)
    return paths
