"""Effective-batch training, epoch-boundary recovery and EMA endpoint inference."""
from contextlib import contextmanager
from itertools import islice
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..stage3.data import save_torch
from ..stage3.protocol import DATASETS
from ..stage3.training import _on_device, _restore, _restore_rng, _rng, _weights, histogram_targets
from .model import effective_presence


MICROBATCH = 4
ACCUMULATION = 8
SSD_PROBABILITIES = (.60, .10, .10, .10, .10)


def sample_ssd(n, generator):
    """One categorical action per recipient, drawn once for all four sites."""
    return torch.multinomial(torch.tensor(SSD_PROBABILITIES, dtype=torch.float64), n, replacement=True,
                             generator=generator)


def cosine_factor(step, total_steps):
    """Factor applied at zero-indexed optimizer step, including the final update."""
    if total_steps < 1 or step < 0:
        raise ValueError("Expected a nonempty schedule and a nonnegative step")
    if step + 1 >= total_steps:
        return .05
    warmup = math.ceil(.06 * total_steps)
    if step < warmup:
        return (step + 1) / warmup
    phase = (step + 1 - warmup) / (total_steps - warmup)
    return .05 + .95 * .5 * (1 + math.cos(math.pi * phase))


def make_optimizer(model, total_steps):
    partitions = model.named_parameter_partitions()
    groups = []
    for key, lr, decay in (("main", 3e-4, .01), ("lora", 5e-5, .01), ("carrier", 3e-5, 0.)):
        params = [p for _, p in partitions[key]]
        if params:
            groups.append(dict(name=key, params=params, lr=lr, weight_decay=decay))
    covered = [id(p) for group in groups for p in group["params"]]
    if len(set(covered)) != len(covered) or set(covered) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Trainable optimizer groups do not cover all trainable parameters exactly once")
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_factor(step, total_steps))
    return optimizer, scheduler


class EMAHelper:
    """FP32 shadow of every trainable parameter. Optimizer step numbers start at one."""
    def __init__(self, model, steps_per_epoch, warmup_steps):
        if steps_per_epoch < 1 or warmup_steps < 0:
            raise ValueError("Invalid EMA horizon")
        self.decay = 2 ** (-1 / max(1., .5 * steps_per_epoch))
        self.warmup_steps = warmup_steps
        self.shadow = {name: p.detach().float().clone() for name, p in model.named_parameters() if p.requires_grad}
        self.steps = 0

    @torch.no_grad()
    def update(self, model, step):
        if step != self.steps + 1:
            raise ValueError("EMA update must follow every optimizer step in order")
        live = dict(model.named_parameters())
        for name, shadow in self.shadow.items():
            value = live[name].detach().float()
            if step <= self.warmup_steps:
                shadow.copy_(value)
            else:
                shadow.lerp_(value, 1 - self.decay)
        self.steps = step

    def load(self, shadow, steps):
        if self.shadow.keys() != shadow.keys():
            raise ValueError("EMA parameter names differ from the snapshot")
        for name, target in self.shadow.items():
            saved = shadow[name]
            if saved.dtype != torch.float32 or target.shape != saved.shape:
                raise ValueError("Incompatible EMA parameter " + name)
            target.copy_(saved)
        self.steps = steps

    @contextmanager
    def apply(self, model):
        live = _weights(model)
        try:
            _restore(model, self.shadow)
            yield
        finally:
            _restore(model, live)


def null_consistency(g, t, effective_is_00, window_n00):
    """Weighted consistency on effective 00 rows, with a detached T teacher."""
    errors = F.smooth_l1_loss(g.float(), t.detach().float(), beta=.1, reduction="none")
    return .15 * errors.masked_fill(~effective_is_00, 0).sum() / max(window_n00, 1)


def step_window(model, window, ds, optimizer, scheduler, ssd_generator, *, actions=None):
    """Take one optimizer update, normalizing every term over its window of recipients."""
    if not window:
        raise ValueError("Empty accumulation window")
    if actions is None:
        actions = [sample_ssd(b["labels"].numel(), ssd_generator) for b in window]
    if len(window) != len(actions):
        raise ValueError("Each microbatch needs its own per-row SSD action vector")
    effective = [effective_presence(b, a) for b, a in zip(window, actions)]
    n00 = sum(int((~mask.any(-1)).sum()) for mask in effective)
    n = sum(b["labels"].numel() for b in window)
    spec = DATASETS[ds]
    english = spec["profile"] == "mosi"
    sign_n = sum(int((b["labels"] != 0).sum()) for b in window) if english else n
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    loss_total = 0.
    consistency_total = 0.
    for raw, action in zip(window, actions):
        batch = _on_device(raw, device)
        out = model(batch, ssd_actions=action.to(device))
        z = batch["labels"].reshape(-1).float() / spec["scale"]
        target = histogram_targets(z)
        positive = (z > 0).float()
        valid = z != 0 if english else torch.ones_like(z, dtype=torch.bool)
        consistency = null_consistency(out["G"]["score"], out["T"]["score"], out["effective_is_00"], n00)
        loss = consistency
        for role in ("T", "G"):
            head = out[role]
            score = head["score"].float()
            endpoint = F.smooth_l1_loss(score, z, beta=.1, reduction="sum") / n
            for logits, weight in ((head["polarity"].float(), .05), (score / .1, .02)):
                sign_loss = F.binary_cross_entropy_with_logits(logits, positive, reduction="none")
                endpoint = endpoint + weight * sign_loss.masked_fill(~valid, 0).sum() / max(sign_n, 1)
            hl = -(target * head["logits"].float().log_softmax(-1)).sum() / n
            loss = loss + .5 * (endpoint + (.10 if english else .20) * hl)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite pure endpoint loss")
        loss.backward()
        loss_total += float(loss.detach())
        consistency_total += float(consistency.detach())
    torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]],
                                   1., error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return dict(loss=loss_total, consistency=consistency_total, rows=n, effective_00=n00)


@torch.inference_mode()
def predict_rows(model, loader):
    """Predict in loader order with natural gates and the installed parameters."""
    model.eval()
    device = next(model.parameters()).device
    ids, fields = [], {}
    for raw in loader:
        out = model(_on_device(raw, device))
        ids.extend(raw["id"])
        for role in ("T", "G"):
            for name, field in ((role, "score"), ("logits_" + role, "logits"), ("polarity_" + role, "polarity")):
                values = out[role][field].float().cpu().numpy()
                if len(values) != len(raw["id"]) or not np.isfinite(values).all():
                    raise ValueError("Invalid predictions for " + name)
                fields.setdefault(name, []).append(values)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty stream of unique prediction IDs")
    return dict(ids=np.asarray(ids, dtype=str), **{k: np.concatenate(v) for k, v in fields.items()})


@torch.inference_mode()
def _inner_mae(model, loader, ds):
    model.eval()
    device = next(model.parameters()).device
    totals = {"T": 0., "G": 0.}
    n = 0
    for raw in loader:
        batch = _on_device(raw, device)
        out = model(batch)
        y = batch["labels"].double().reshape(-1)
        for role in totals:
            native = out[role]["score"].double() * DATASETS[ds]["scale"]
            totals[role] += float((native - y).abs().sum())
        n += len(y)
    if not n or not all(math.isfinite(s) for s in totals.values()):
        raise ValueError("Empty or nonfinite inner validation scores")
    errors = {role: s / n for role, s in totals.items()}
    return dict(errors, mean=(errors["T"] + errors["G"]) / 2)


def _cpu_state(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_state(v) for v in obj)
    return obj


def run_training(*, model, fit_loader, ds, limit, seed, identity, resume_path, stop_loader=None, statistics=None):
    """Train to the registered horizon and install the selected EMA weights in model.

    With a labeled stop loader, evaluate the EMA every epoch and select the first
    minimum of the two native MAEs' mean. With no stop loader, keep the final EMA.
    Each loader must own its shuffle/iteration generator for exact epoch recovery.
    """
    steps_per_epoch = math.ceil(len(fit_loader) / ACCUMULATION)
    if steps_per_epoch < 1 or type(limit) != int or limit < 1:
        raise ValueError("Empty fit loader or invalid epoch horizon")
    horizon = limit * steps_per_epoch
    optimizer, scheduler = make_optimizer(model, horizon)
    warmup = math.ceil(.06 * horizon)
    ema = EMAHelper(model, steps_per_epoch, warmup)
    device = next(model.parameters()).device
    ssd = torch.Generator(device="cpu").manual_seed(seed + 104729)
    loaders = {"fit": fit_loader}
    if stop_loader is not None:
        loaders["stop"] = stop_loader
    resume_path = Path(resume_path)
    history, best_epoch, best_error, best_weights = [], 0, None, None
    elapsed, allocated, reserved = 0., 0, 0
    descriptor = dict(dataset=ds, seed=seed, limit=limit, steps_per_epoch=steps_per_epoch,
                      accumulation=ACCUMULATION, pilot=stop_loader is not None)
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["schedule"] != descriptor:
            raise ValueError("Resume identity or matched schedule differs from this fit")
        history = state["history"]
        best_epoch, best_error, best_weights = state["best_epoch"], state["best_error"], state["best_ema"]
        elapsed, allocated, reserved = state["elapsed"], state["allocated"], state["reserved"]
        _restore(model, state["live"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema.load(state["ema"], state["ema_steps"])
        if (not 1 <= best_epoch <= len(history) <= limit
                or ema.steps != scheduler.last_epoch or ema.steps != len(history) * steps_per_epoch):
            raise ValueError("Resume epoch and optimizer/EMA step counts disagree")
        ssd.set_state(state["ssd_rng"])
        _restore_rng(state["rng"], device, loaders)
        del state

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history) + 1, limit + 1):
        start = perf_counter()
        iterator = iter(fit_loader)
        n, n00, loss = 0, 0, 0.
        while window := list(islice(iterator, ACCUMULATION)):
            last_factors = [float(group["lr"] / group["initial_lr"]) for group in optimizer.param_groups]
            result = step_window(model, window, ds, optimizer, scheduler, ssd)
            ema.update(model, scheduler.last_epoch)
            n += result["rows"]
            n00 += result["effective_00"]
            loss += result["rows"] * result["loss"]
        if scheduler.last_epoch != epoch * steps_per_epoch:
            raise ValueError("Loader length differs from its actual optimizer-step count")
        entry = dict(epoch=epoch, optimizer_steps=scheduler.last_epoch, loss=loss/n, effective_00=n00,
                     rows=n, last_applied_lr_factor=last_factors[0])
        if stop_loader is not None:
            with ema.apply(model):
                errors = _inner_mae(model, stop_loader, ds)
            entry["inner_native_mae"] = errors
            selected = best_error is None or errors["mean"] < best_error
            if selected:
                best_error = errors["mean"]
        else:
            selected = True
        shadow = _cpu_state(ema.shadow)
        if selected:
            best_epoch, best_weights = epoch, shadow
        history.append(entry)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = max(allocated, torch.cuda.max_memory_allocated(device))
            reserved = max(reserved, torch.cuda.max_memory_reserved(device))
        elapsed += perf_counter() - start
        save_torch(resume_path, dict(identity=identity, schedule=descriptor, statistics=statistics,
                                     live=_weights(model), ema=shadow, ema_steps=ema.steps, best_ema=best_weights,
                                     optimizer=_cpu_state(optimizer.state_dict()), scheduler=scheduler.state_dict(),
                                     rng=_rng(device, loaders), ssd_rng=ssd.get_state(), history=history,
                                     best_epoch=best_epoch, best_error=best_error, elapsed=elapsed,
                                     allocated=allocated, reserved=reserved))
    _restore(model, best_weights)
    model.eval()
    return dict(history=history, best_epoch=best_epoch, epochs_run=len(history), inner_native_mae=best_error,
                scheduler_horizon_steps=horizon, warmup_steps=warmup, ema_decay=ema.decay, ema_steps=ema.steps,
                elapsed_seconds=elapsed, training_gpu_hours=elapsed/3600 if device.type == "cuda" else 0.,
                peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
