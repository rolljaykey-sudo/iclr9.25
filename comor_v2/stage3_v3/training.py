"""Per-clip subset supervision and two-clock, epoch-resumable fitting."""
from contextlib import contextmanager
from itertools import islice
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..stage3.data import save_torch
from ..stage3.protocol import DATASETS, atomic_json, read_json
from ..stage3.training import _on_device, _restore_rng, _rng, histogram_targets
from ..stage3_pure.training import _cpu_state, cosine_factor, sample_ssd
from .model import effective_presence


MICROBATCH = 4
M_ROLES = ("TA", "TV", "TAV")
LEARNING_RATES = {"lora": 5e-5, "main": 3e-4, "cue": 3e-5}


def _feasible(presence):
    audio, video = presence.unbind(-1)
    return torch.stack((audio, video, audio & video), dim=-1)


def _endpoint_terms(head, z, target, english):
    score = head["score"].float()
    error = F.smooth_l1_loss(score, z, beta=.1, reduction="none")
    histogram_ce = -(target * head["logits"].float().log_softmax(-1)).sum(-1)
    endpoint = error + (.10 if english else .20) * histogram_ce
    positive = (z > 0).float()
    polarity = .05 * F.binary_cross_entropy_with_logits(head["polarity"].float(), positive, reduction="none")
    polarity += .02 * F.binary_cross_entropy_with_logits(score / .1, positive, reduction="none")
    return endpoint, polarity


def _window(model, window, ds, roles, ssd, joint):
    """Use whole-window recipient counts, even for partial accumulation windows."""
    english = DATASETS[ds]["profile"] == "mosi"
    actions = [sample_ssd(batch["labels"].numel(), ssd) for batch in window]
    masks = [effective_presence(batch, act).any(-1) for batch, act in zip(window, actions)]
    n = sum(mask.numel() for mask in masks)
    nm = sum(int(mask.sum()) for mask in masks)
    signs = [(b["labels"].reshape(-1) != 0) if english else torch.ones_like(mask)
             for b, mask in zip(window, masks)]
    nt_sign = sum(int(sign.sum()) for sign in signs)
    nm_sign = sum(int((mask & sign).sum()) for mask, sign in zip(masks, signs))
    device = next(model.parameters()).device
    active = ("T", "M") if joint else ("M",)
    for role in active:
        roles[role].optimizer.zero_grad(set_to_none=True)
    total = 0.
    for raw, act, has_m in zip(window, actions, masks):
        if not joint and not has_m.any():
            continue
        batch = _on_device(raw, device)
        out = model(batch, ssd_actions=act.to(device))
        z = batch["labels"].reshape(-1).float() / DATASETS[ds]["scale"]
        target = histogram_targets(z)
        valid = (z != 0) if english else torch.ones_like(z, dtype=torch.bool)
        loss = z.new_zeros(())
        if joint:
            endpoint, polarity = _endpoint_terms(out["T"], z, target, english)
            loss = .35 * (endpoint.sum() / n + polarity[valid].sum() / max(1, nt_sign))
        if has_m.any():
            feasible = _feasible(out["presence"])
            enabled = feasible.any(-1)
            # Select eligible clips before logsumexp to keep empty-set rows
            # out of both its forward and backward passes.
            mask = feasible[enabled]
            count = mask.sum(-1).float()
            terms = [_endpoint_terms(out[r], z, target, english) for r in M_ROLES]
            def clip_mean(vectors):
                values = torch.stack(vectors, dim=-1)[enabled]
                return values.masked_fill(~mask, 0.).sum(-1) / count
            mean_endpoint = clip_mean([pair[0] for pair in terms])
            mean_polarity = clip_mean([pair[1] for pair in terms])
            errors = torch.stack([(out[r]["score"].float() - z).abs() for r in M_ROLES], dim=-1)[enabled]
            log_weights = (-errors / .05).masked_fill(~mask, -torch.inf)
            softmin = -.05 * (torch.logsumexp(log_weights, dim=-1) - count.log())
            lm = (mean_endpoint + .1 * softmin).sum() / nm
            lm = lm + mean_polarity[valid[enabled]].sum() / max(1, nm_sign)
            loss = loss + .65 * lm
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite V3 training loss")
        loss.backward()
        total += float(loss.detach())

    for role in active:
        roles[role].step()
    return total, n, n - nm


class _Clock:
    """One independently clipped optimizer, capped schedule and FP32 EMA."""
    def __init__(self, records, steps_per_epoch, cap):
        self.params = {}
        groups = {}
        for category, decay, name, p in records:
            self.params[name] = p
            groups.setdefault((category, decay), []).append(p)
        self.horizon = cap * steps_per_epoch
        self.warm = math.ceil(.06 * self.horizon)
        self.decay = 2 ** (-1 / (.5 * steps_per_epoch))
        self.optimizer = torch.optim.AdamW([
            dict(params=params, lr=LEARNING_RATES[cat], weight_decay=.01 if decay else 0.)
            for (cat, decay), params in groups.items()
        ])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: cosine_factor(step, self.horizon))
        self.shadow = {name: p.detach().float().clone() for name, p in self.params.items()}

    @torch.no_grad()
    def step(self):
        torch.nn.utils.clip_grad_norm_(self.params.values(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        step = self.scheduler.last_epoch
        for name, shadow in self.shadow.items():
            live = self.params[name].detach().float()
            if step <= self.warm:
                shadow.copy_(live)
            else:
                shadow.lerp_(live, 1 - self.decay)

    def snapshot(self):
        return dict(live=_cpu_state(self.params), ema=_cpu_state(self.shadow),
                    optimizer=_cpu_state(self.optimizer.state_dict()), scheduler=self.scheduler.state_dict())

    @staticmethod
    @torch.no_grad()
    def copy(targets, values, *, allow_cast=False):
        if targets.keys() != values.keys():
            raise ValueError("V3 checkpoint parameter names differ from the model")
        for name, p in targets.items():
            value = values[name]
            if p.shape != value.shape or (not allow_cast and p.dtype != value.dtype):
                raise ValueError("Incompatible checkpoint tensor " + name)
            p.copy_(value)

    def restore(self, state):
        self.copy(self.params, state["live"])
        self.copy(self.shadow, state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

    def install_ema(self):
        self.copy(self.params, self.shadow, allow_cast=True)

    @contextmanager
    def evaluating(self):
        live = _cpu_state(self.params)
        try:
            self.install_ema()
            yield
        finally:
            self.copy(self.params, live)


def _make_clocks(model, steps, caps):
    records = {"T": [], "M": []}
    covered = set()
    for role, cat, decay, name, p in model.named_fit_parameters():
        if id(p) in covered or not p.requires_grad or cat not in LEARNING_RATES or (cat == "cue" and decay):
            raise ValueError("Invalid V3 parameter group for " + name)
        covered.add(id(p))
        records[role].append((cat, decay, name, p))
    if covered != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("V3 optimizer groups differ from the trainable parameter set")
    return {r: _Clock(records[r], steps, caps[r]) for r in records}


@torch.inference_mode()
def _inner_error(model, loader, ds, role):
    model.eval()
    device = next(model.parameters()).device
    total, n = 0., 0
    for raw in loader:
        batch = _on_device(raw, device)
        out = model(batch)
        y = batch["labels"].double().reshape(-1)
        scale = DATASETS[ds]["scale"]
        if role == "T":
            errors = (out["T"]["score"].double() * scale - y).abs()
        else:
            feasible = _feasible(out["presence"])
            eligible = feasible.any(-1)
            errors = torch.stack([(out[r]["score"].double() * scale - y).abs() for r in M_ROLES], dim=-1)
            errors = errors.masked_fill(~feasible, 0.).sum(-1)[eligible] / feasible.sum(-1)[eligible]
        total += float(errors.sum())
        n += len(errors)
    if not n or not math.isfinite(total):
        raise ValueError("Empty or nonfinite inner validation errors for " + role)
    return total / n


@torch.inference_mode()
def predict_rows(model, loader):
    """Predict normalized raw endpoints in loader order under natural presence."""
    model.eval()
    device = next(model.parameters()).device
    ids, columns = [], {}
    for raw in loader:
        out = model(_on_device(raw, device))
        ids.extend(raw["id"])
        presence = out["presence"].detach().cpu().bool()
        quality = raw.get("quality")
        if quality is None:
            quality = torch.zeros_like(presence, dtype=torch.float32)
        if quality.shape != presence.shape:
            raise ValueError("Expected per-recipient A/V quality")
        fields = dict(presence=presence, quality=quality.detach().float().cpu().masked_fill(~presence, 0.))
        for role in ("T", *M_ROLES):
            for column, key in ((role, "score"), ("logits_" + role, "logits"), ("polarity_" + role, "polarity")):
                fields[column] = out[role][key].detach().float().cpu()
        for name, tensor in fields.items():
            values = tensor.numpy()
            if len(values) != len(raw["id"]) or not np.isfinite(values).all():
                raise ValueError("Invalid V3 prediction column " + name)
            columns.setdefault(name, []).append(values)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty prediction stream with unique recipient IDs")
    return dict(ids=np.asarray(ids, dtype=str), **{k: np.concatenate(v) for k, v in columns.items()})


def fit_model(model, fit_loader, stop_loader, *, ds, seed, clocks, directory, identity):
    """Pilot with rewind, or fit a fresh model to previously selected epoch clocks.

    The caller constructs a seeded model and loaders and owns the fit-directory
    lock. A small atomic manifest publishes the latest completed epoch and its
    selected snapshots together. Keep resume_v3 until the fit is committed.
    """
    caps = {"T": 5, "M": 6} if ds == "mosei" else {"T": 6, "M": 12}
    accumulation = 8 if ds == "mosei" else 4
    steps = math.ceil(len(fit_loader) / accumulation)
    pilot = clocks is None
    if (stop_loader is not None) != pilot or steps < 1:
        raise ValueError("Expected a nonempty fit loader and an inner holdout only for pilot fitting")
    if getattr(fit_loader, "batch_size", MICROBATCH) != MICROBATCH:
        raise ValueError("V3 fitting requires microbatch four")
    if not pilot and (len(clocks) != 2 or any(type(k) is not int for k in clocks)
                      or not 1 <= clocks[0] <= caps["T"] or not clocks[0] < clocks[1] <= caps["M"]):
        raise ValueError("Invalid V3 selected T/M clocks")
    limits = caps if pilot else dict(zip(("T", "M"), clocks))
    device = next(model.parameters()).device
    roles = _make_clocks(model, steps, caps)
    loaders = dict(fit=fit_loader)
    if pilot:
        loaders["stop"] = stop_loader
    for key, loader in loaders.items():
        if not isinstance(getattr(loader, "generator", None), torch.Generator):
            raise ValueError("Epoch-recoverable fitting needs a generator on the " + key + " loader")
        sampler_generator = getattr(getattr(loader, "sampler", None), "generator", None)
        if sampler_generator is not None and sampler_generator is not loader.generator:
            raise ValueError("Shuffle and loader must use the same recoverable generator")
    ssd = torch.Generator(device="cpu").manual_seed(seed + 104729)
    resume = Path(directory) / "resume_v3"
    resume.mkdir(parents=True, exist_ok=True)
    manifest = resume / "cursor.json"
    description = json.loads(json.dumps(dict(version=1, identity=identity, ds=ds, seed=seed, limits=limits,
                                             pilot=pilot, caps=caps, steps=steps, microbatch=MICROBATCH,
                                             accumulation=accumulation), allow_nan=False))
    cursor = dict(fit=description, phase="joint", epoch=0, current=None, selected={"T": None, "M": None},
                  history=[], elapsed=0., allocated=0, reserved=0)
    if manifest.exists():
        cursor = read_json(manifest)
        if cursor["fit"] != description:
            raise ValueError("V3 resume belongs to a different fit, clock schedule or seed")

    def snapshot_name(phase, epoch):
        return f"{phase}-{epoch}.pt"

    def write_snapshot(phase, epoch):
        name = snapshot_name(phase, epoch)
        save_torch(resume / name, dict(fit=description, phase=phase, epoch=epoch,
                                       roles={r: clock.snapshot() for r, clock in roles.items()},
                                       rng=_rng(device, loaders), ssd_rng=ssd.get_state()))
        return name

    def restore(name):
        state = torch.load(resume / name, map_location="cpu", weights_only=True)
        phase, epoch = state["phase"], state["epoch"]
        if (state["fit"] != description or phase not in ("joint", "multimodal") or
                snapshot_name(phase, epoch) != name or not 1 <= epoch <= caps["M"]):
            raise ValueError("Incompatible V3 resume snapshot " + name)
        for r, clock in roles.items():
            clock.restore(state["roles"][r])
            clock_epoch = cursor["selected"]["T"]["epoch"] if phase == "multimodal" and r == "T" else epoch
            if clock.scheduler.last_epoch != steps * clock_epoch:
                raise ValueError("Restored V3 role has an inconsistent optimizer clock")
        _restore_rng(state["rng"], device, loaders)
        ssd.set_state(state["ssd_rng"])

    def commit():
        atomic_json(manifest, cursor)
        retained = {cursor["current"]}
        retained.update(sel["snapshot"] for sel in cursor["selected"].values() if sel)
        # A replaced manifest can leave an unreferenced previous epoch after a
        # crash. Filenames belong exclusively to this locked fit's resume area.
        for prefix in ("joint", "multimodal"):
            for path in resume.glob(prefix + "-*.pt"):
                if path.name not in retained:
                    path.unlink(missing_ok=True)

    def freeze():
        roles["T"].install_ema()
        roles["T"].optimizer.zero_grad(set_to_none=True)
        model.freeze_text()

    if cursor["current"] is not None:
        restore(cursor["current"])
    if cursor["phase"] in ("multimodal", "complete"):
        freeze()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while cursor["phase"] != "complete":
        phase = cursor["phase"]
        if phase not in ("joint", "multimodal"):
            raise ValueError("Unknown V3 resume phase")
        joint = phase == "joint"
        r = "T" if joint else "M"
        if cursor["epoch"] == limits[r]:
            # Rewind the entire fit before freezing T. This includes M moments,
            # live weights, shadows, cap-based LR clocks and all RNG streams.
            selection = cursor["selected"][r]
            restore(selection["snapshot"])
            if joint:
                freeze()
            cursor.update(phase="multimodal" if joint else "complete", epoch=selection["epoch"],
                          current=selection["snapshot"])
            if not joint:
                # Final M snapshot also contains the installed T EMA and its clock.
                cursor["selected"]["T"]["snapshot"] = selection["snapshot"]
            commit()
            continue
        start = perf_counter()
        epoch = cursor["epoch"] + 1
        model.train()
        iterator = iter(fit_loader)
        total_rows, n00, total_loss = 0, 0, 0.
        while window := list(islice(iterator, accumulation)):
            loss, n, empty = _window(model, window, ds, roles, ssd, joint)
            total_loss += loss * n
            total_rows += n
            n00 += empty
        expected = {"T": epoch if joint else cursor["selected"]["T"]["epoch"], "M": epoch}
        if not total_rows or any(roles[k].scheduler.last_epoch != v * steps for k, v in expected.items()):
            raise ValueError("V3 loader length differs from its optimizer-update count")
        error = None
        if pilot:
            with roles[r].evaluating():
                error = _inner_error(model, stop_loader, ds, r)
        entry = dict(epoch=epoch, phase=phase, rows=total_rows, effective_00=n00, loss=total_loss / total_rows,
                     optimizer_steps={k: clock.scheduler.last_epoch for k, clock in roles.items()})
        if pilot:
            entry["inner_native_mae"] = {r: error}
        cursor["history"].append(entry)
        cursor["epoch"] = epoch
        cursor["current"] = write_snapshot(phase, epoch)
        prev = cursor["selected"][r]
        if not pilot or prev is None or error < prev["error"]:
            cursor["selected"][r] = dict(epoch=epoch, error=error, snapshot=cursor["current"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            cursor["allocated"] = max(cursor["allocated"], torch.cuda.max_memory_allocated(device))
            cursor["reserved"] = max(cursor["reserved"], torch.cuda.max_memory_reserved(device))
        cursor["elapsed"] += perf_counter() - start
        commit()

    for clock in roles.values():
        clock.install_ema()
    model.eval()
    selected = cursor["selected"]
    return dict(k_t=selected["T"]["epoch"], k_m=selected["M"]["epoch"], history=cursor["history"],
                inner_native_mae={r: sel["error"] for r, sel in selected.items()} if pilot else None,
                scheduler_horizon_steps={r: c.horizon for r, c in roles.items()},
                warmup_steps={r: c.warm for r, c in roles.items()}, ema_decay={r: c.decay for r, c in roles.items()},
                elapsed_seconds=cursor["elapsed"], training_gpu_hours=cursor["elapsed"] / 3600 if device.type == "cuda" else 0.,
                peak_allocated_bytes=cursor["allocated"], peak_reserved_bytes=cursor["reserved"])
