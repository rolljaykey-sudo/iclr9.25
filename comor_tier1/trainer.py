"""Single-stage fitting. Selection has no access to held-out test metrics."""
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .audit import audit, evaluate, train_prior, write_json
from .data import collate, move, SPECS
from .math_utils import ATTENTION_ARCHES, PREFIX_ARCHES
from .model import (GATE_MODES, resolve_gate_mode, resolve_options, resolve_sensor_dropout,
                    rotate, saved_control, validate_control)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def variant_folder(arch, variant, diag_loss=None, projector="independent", sensor_dropout=None,
                   gate_mode=None, control="none"):
    diag_loss, projector = resolve_options(arch, diag_loss, projector)
    sensor_dropout = resolve_sensor_dropout(arch, sensor_dropout)
    gate_mode = resolve_gate_mode(arch, gate_mode)
    validate_control(control, arch, gate_mode, variant, projector, diag_loss, sensor_dropout)
    if control != "none":
        return f"v22_log_{control}"
    if arch in PREFIX_ARCHES:
        prefix = "v21" if arch == "v2_1" else f"v22_{gate_mode}"
        suffix = "" if sensor_dropout == .2 else f"_d{round(sensor_dropout * 100)}"
        return f"{prefix}{suffix}_{variant}"
    if arch == "tier1":
        return variant
    if arch == "v2":
        return ("v2_basis_" if projector == "shared_basis" else "v2_") + variant
    if projector == "shared_basis":
        prefix = "basis" if diag_loss == "hybrid" else "ce_basis"
    else:
        prefix = "hybrid" if diag_loss == "hybrid" else "tier1_1"
    return f"{prefix}_{variant}"


def optimizer_for(model, lr=3e-4, router_lr=None):
    arch = getattr(model, "arch", "tier1")
    if router_lr is None:
        router_lr = 1e-3 if arch in ATTENTION_ARCHES else 3e-3
    router_groups = []
    norm_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    groups = {(lr, .01): [], (lr, 0.): []}
    for name, p in model.named_parameters():
        if p.requires_grad:
            if name.startswith("llm.") or p.dtype != torch.float32:
                raise RuntimeError(f"Invalid trainable parameter: {name}, {p.dtype}")
            if name.startswith("router.") and arch != "tier1":
                router_groups.append(dict(params=[p], lr=router_lr, weight_decay=.01 if p.ndim > 1 else 0.))
                continue
            rate = lr
            decay = 0. if name.endswith(".bias") or id(p) in norm_ids else .01
            if arch in ATTENTION_ARCHES:
                if name.startswith(("encoders.", "projectors.")):
                    rate = .5 * lr
                elif name == "readout.beta":
                    rate, decay = 1e-3, 0.
            groups.setdefault((rate, decay), []).append(p)
    base = [dict(params=params, lr=rate, weight_decay=decay)
            for (rate, decay), params in groups.items()]
    return torch.optim.AdamW(base + router_groups, lr=lr, eps=1e-8)


def schedule(optimizer, steps):
    warm = max(1, math.ceil(.1 * steps))

    def factor(index):
        if index < warm:
            return (index + 1) / warm
        phase = (index - warm) / max(1, steps - warm)
        return .5 * (1 + math.cos(math.pi * min(phase, 1.)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def presence_rng(seed):
    return torch.Generator(device="cpu").manual_seed(seed + 100003)


def update(model, optimizer, data, indices, microbatch, scheduler=None, check=None,
           av_dropout=0., generator=None):
    """One presence draw, two global denominators and one EMA commit per update."""
    arch = getattr(model, "arch", "tier1")
    pairwise = arch != "tier1"
    if arch in ATTENTION_ARCHES and av_dropout:
        raise ValueError(f"{arch} requires zero modality dropout")
    n = len(indices)
    if pairwise:
        presence = torch.ones(n, 3, dtype=torch.bool)
        if av_dropout:
            if generator is None or not 0 <= av_dropout <= 1:
                raise ValueError("Modality dropout requires a dedicated generator and probability in [0, 1]")
            presence[:, 1:] = torch.rand(n, 2, generator=generator) >= av_dropout
        d = int(presence.sum())
        presence = presence.to(model.rho.device)
        stats = None
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=model.rho.device)
    for start in range(0, len(indices), microbatch):
        rows = [data[i] for i in indices[start:start + microbatch]]
        batch = move(collate(rows), model.rho.device)
        if pairwise:
            mask = presence[start:start + len(rows)]
            out = model(batch, presence=mask)
            loss = out["fused_loss_vec"].sum() / n + .3 * (out["diag_loss_mat"] * mask).sum() / d
            if stats is None:
                stats = out["phi_stats"]
            else:
                stats = tuple(a + b for a, b in zip(stats, out["phi_stats"]))
        else:
            out = model(batch)
            loss = out["loss"] * (len(rows) / n)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        total += loss.detach()
        del loss, out
    if check is not None:
        check(model)
    nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.,
                            error_if_nonfinite=True)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    if pairwise:
        model.router.update_stats(*stats)
    return total.item()


def model_config(model, config):
    if config.get("control", model.control) != model.control:
        raise ValueError("Incompatible control")
    if model.arch in ATTENTION_ARCHES:
        for key, value in (("arch", model.arch), ("variant", model.router.variant),
                           ("diag_loss", model.diag_loss), ("projector", model.projector_type)):
            if config.get(key) is not None and config[key] != value:
                raise ValueError(f"Incompatible {model.arch} {key}")
    if config.get("sensor_dropout") is not None and config["sensor_dropout"] != model.sensor_dropout:
        raise ValueError("Incompatible sensor_dropout")
    config = dict(config, diag_loss=model.diag_loss, projector=model.projector_type)
    mode = config.pop("gate_mode", None)
    if mode is not None and mode != model.gate_mode:
        raise ValueError("Incompatible gate_mode")
    if model.arch == "v2_2":
        config["gate_mode"] = model.gate_mode
        config["control"] = model.control
    if model.arch in PREFIX_ARCHES:
        config["sensor_dropout"] = model.sensor_dropout
    else:
        config.pop("sensor_dropout", None)
    if model.arch != "tier1":
        config["arch"] = model.arch
    if model.arch in ATTENTION_ARCHES:
        config["variant"] = model.router.variant
        config.setdefault("router_lr", 1e-3)
        config.setdefault("av_dropout", 0.)
        if config["av_dropout"] != 0.:
            raise ValueError(f"{model.arch} requires zero modality dropout")
    return config


def checkpoint(model, stats, config, epoch, score):
    config = model_config(model, config)
    return dict(format_version=1, config=config, stats=stats, epoch=epoch, valid_mae=score,
                model={k: v for k, v in model.state_dict().items() if not k.startswith("llm.")})


def restore(model, state):
    if state.get("format_version") != 1:
        raise ValueError("Unknown checkpoint format")
    config = state.get("config", {})
    if saved_control(config) != model.control:
        raise ValueError("Checkpoint control mismatch")
    if config.get("arch", "tier1") != model.arch:
        raise ValueError("Checkpoint architecture mismatch")
    options = resolve_options(model.arch, config.get("diag_loss"), config.get("projector", "independent"))
    if options != (model.diag_loss, model.projector_type):
        raise ValueError("Checkpoint diagnostic loss or projector mismatch")
    if model.arch != "tier1" and config.get("variant", model.router.variant) != model.router.variant:
        raise ValueError("Checkpoint routing variant mismatch")
    if (model.arch == "v2_2" or "gate_mode" in config) and config.get("gate_mode") != model.gate_mode:
        raise ValueError("Checkpoint gate_mode mismatch")
    if config.get("sensor_dropout", None if model.arch in PREFIX_ARCHES else 0.) != model.sensor_dropout:
        raise ValueError("Checkpoint sensor_dropout mismatch")
    if model.arch in ATTENTION_ARCHES and (config.get("av_dropout") != 0. or
                                            not {"variant", "diag_loss", "projector"} <= config.keys()):
        raise ValueError(f"Invalid {model.arch} checkpoint configuration")
    expected = {k for k in model.state_dict() if not k.startswith("llm.")}
    if expected != set(state["model"]):
        raise ValueError("Checkpoint parameters mismatch")
    if model.arch in ATTENTION_ARCHES and not torch.equal(
            state["model"]["diag_prompt"].cpu(), model.diag_prompt.cpu()):
        raise ValueError("Checkpoint sentiment query mismatch")
    model.load_state_dict(state["model"], strict=False)
    model.eval()


class Selection:
    def __init__(self, patience=6):
        self.score = math.inf
        self.epoch = 0
        self.patience = patience

    def consider(self, epoch, valid):
        score = valid["metrics"]["MAE_unrounded"]
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation MAE")
        if score < self.score:
            self.score, self.epoch = score, epoch
            return True
        return False

    def stopped(self, epoch):
        return epoch - self.epoch >= self.patience


def train_probe(train):
    indices = np.random.default_rng(20261213).choice(len(train), min(256, len(train)), replace=False)
    subset = torch.utils.data.Subset(train, indices.tolist())
    subset.ids = [train.ids[i] for i in indices]
    subset.labels = train.labels[indices]
    return subset


def fit(model, corpus, config, outdir):
    config = model_config(model, config)
    pairwise = model.arch != "tier1"
    order_rng = None
    if model.arch in ATTENTION_ARCHES:
        order_rng = torch.Generator(device="cpu").manual_seed(config["seed"] + 200003)
    elif pairwise:
        config.setdefault("router_lr", 3e-3)
        config.setdefault("av_dropout", .2)
    generator = presence_rng(config["seed"]) if pairwise else None
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    best = outdir / "best_valid_mae.pt"
    train, valid = corpus.train, corpus.split("valid")
    probe = train_probe(train) if pairwise else None
    micro = config["microbatch"]
    effective = micro * config["accum"]
    optim = optimizer_for(model, config["lr"], config.get("router_lr"))
    scheduler = schedule(optim, config["epochs"] * math.ceil(len(train) / effective))
    prior = train_prior(model, train.labels)
    selection = Selection(config["patience"])
    history = []
    for epoch in range(1, config["epochs"] + 1):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(len(train), generator=order_rng).tolist()
        epoch_loss = 0.
        for offset in range(0, len(train), effective):
            group = order[offset:offset + effective]
            loss = update(model, optim, train, group, micro, scheduler,
                          av_dropout=config.get("av_dropout", 0.), generator=generator)
            epoch_loss += len(group) * loss
        report, _, _ = evaluate(model, config["dataset"], valid, micro, prior)
        improved = selection.consider(epoch, report)
        if improved:
            tmp = best.with_suffix(".pt.tmp")
            torch.save(checkpoint(model, corpus.stats, config, epoch, selection.score), tmp)
            tmp.replace(best)
        record = dict(epoch=epoch, train_loss=epoch_loss / len(train), valid=report,
                      best_epoch=selection.epoch, seconds=time.perf_counter() - start)
        if pairwise:
            record["train_probe"], _, _ = evaluate(model, config["dataset"], probe, micro, prior)
            record["seconds"] = time.perf_counter() - start
        history.append(record)
        write_json(outdir / "history.json", history)
        print(json.dumps(record, allow_nan=False), flush=True)
        if selection.stopped(epoch):
            break
    state = torch.load(best, map_location="cpu")
    restore(model, state)
    return audit(model, corpus, config, outdir, state["epoch"], state["valid_mae"])


def check_gradients(model):
    groups = {}
    for name, param in model.named_parameters():
        if name.startswith("llm."):
            if param.requires_grad or param.grad is not None:
                raise RuntimeError(f"Backbone gradient: {name}")
            continue
        if not param.requires_grad:
            continue
        if param.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")
        if name == "router.theta":
            disabled = model.router.DISABLED.get(model.router.variant, ())
            if len(disabled) == model.router.WIDTH:
                if param.grad.count_nonzero():
                    raise RuntimeError("Disabled routing features received gradients")
                continue
            for sensor, row in zip(("A", "V"), param.grad):
                groups[f"router.theta.{sensor}"] = [row.norm()]
            continue
        if name == "router.b":
            groups[name] = [param.grad.norm()]
            continue
        key = name.rsplit(".", 1)[0]
        groups.setdefault(key, []).append(param.grad.detach().norm())
    norms = {key: torch.stack(values).norm().item() for key, values in groups.items()}
    bad = {key: val for key, val in norms.items() if not math.isfinite(val) or val <= 0}
    if bad:
        raise RuntimeError(f"Missing or nonfinite group gradients: {bad}")
    return norms


@torch.no_grad()
def directional_distance(model, batch):
    model.eval()
    z = model(batch)["tokens"]
    layernorm = model.llm.transformer.encoder.layers[0].block.input_layernorm
    dtype = model.llm.transformer.get_input_embeddings().weight.dtype
    distances = []
    for m in range(2):
        directions = []
        for g in (.1, .9):
            gates = z.new_zeros(len(z), 2)
            gates[:, m] = g
            x = rotate(z, gates, model.null_dirs, model.rho)[:, m]
            directions.append(nn.functional.normalize(layernorm(x.to(dtype)).float(), dim=-1))
        distances.append((directions[0] - directions[1]).norm(dim=-1))
    distance = torch.stack(distances).min().item()
    if not math.isfinite(distance) or distance <= .05:
        raise RuntimeError(f"Insufficient RMSNorm sensitivity: {distance}")
    return distance


@torch.no_grad()
def v2_invariants(model, batch):
    """Perturb each stream separately with the other stream and gates fixed."""
    model.eval()
    presence = torch.ones(len(batch["text_ids"]), 3, device=model.rho.device, dtype=torch.bool)
    diag, z = model.diagnose(batch, presence)
    gates = z.new_full((len(z), 2), .5)
    _, base, valid = model.fuse_v2(batch, z, presence, gates.log(), gates > 0, return_states=True)
    if len(base) != 29:
        raise RuntimeError("Expected 29 hidden states")
    a = valid.size(1) - len(model.diag_prompt) - 8
    text = valid[:, :a].T
    checks = {}
    text_diffs = []
    for m, name in enumerate(("audio_to_vision", "vision_to_audio")):
        changed = z.clone()
        changed[:, m].neg_()
        _, other, _ = model.fuse_v2(batch, changed, presence, gates.log(), gates > 0, return_states=True)
        start = a + 4 * (1 - m)
        cross = []
        for x, y in zip(base, other):
            text_diffs.append((x[:a] - y[:a]).abs().masked_fill(~text[..., None], 0).amax())
            cross.append((x[start:start+4] - y[start:start+4]).abs().amax())
        checks[name + "_max_diff"] = torch.stack(cross).max().item()
        del other
    checks["text_max_diff"] = torch.stack(text_diffs).max().item()
    if any(diff != 0 for diff in checks.values()):
        raise RuntimeError(f"Block-causal isolation failed: {checks}")
    del base
    return _check_attention_limits(model, batch, presence, diag, z, gates, checks)


@torch.no_grad()
def _prefix_invariants(model, batch):
    """Isolate the prefix banks, while requiring active evidence to condition text."""
    model.eval()
    presence = torch.ones(len(batch["text_ids"]), 3, device=model.rho.device, dtype=torch.bool)
    diag, z = model.diagnose(batch, presence)
    gates = z.new_full((len(z), 2), .5)

    def inspect(tokens):
        if model.arch == "v2_2":
            return model.fuse_v2_2(batch, tokens, presence, gates, return_states=True)
        return model.fuse_v2_1(batch, tokens, presence, gates.log(), gates > 0, return_states=True)

    _, base, valid = inspect(z)
    if len(base) != 29:
        raise RuntimeError("Expected 29 hidden states")
    index = torch.arange(valid.size(1), device=z.device)[None, :]
    local = index - (~valid).sum(1, keepdim=True)
    text = (local >= 10) & (index < valid.size(1) - len(model.diag_prompt))
    checks = {}
    for m, name in enumerate(("audio_to_vision", "vision_to_audio")):
        changed = z.clone()
        changed[:, m].neg_()
        _, other, _ = inspect(changed)
        start = 6 if m == 0 else 2
        bank = ((local >= start) & (local < start + 4)).T
        diffs = [(x - y).abs().amax(-1).masked_fill(~bank, 0).amax() for x, y in zip(base, other)]
        checks[name + "_max_diff"] = torch.stack(diffs).max().item()
        del other
    if any(diff != 0 for diff in checks.values()):
        raise RuntimeError(f"Prefix isolation failed: {checks}")
    _, other, _ = inspect(-z)
    diffs = [(x - y).abs().amax(-1).masked_fill(~text.T, 0).amax() for x, y in zip(base, other)]
    change = torch.stack(diffs).max().item()
    del base, other
    if not math.isfinite(change) or change <= 1e-3:
        raise RuntimeError(f"Insufficient transcript conditioning: {change}")
    checks["text_conditioned_change"] = change
    muted = gates.clone()
    muted[:, 0] = 0
    changed = z.clone()
    changed[:, 0].neg_()
    ref = model.fuse(batch, z, presence, muted)
    diff = (ref - model.fuse(batch, changed, presence, muted)).abs().max().item()
    if diff != 0:
        raise RuntimeError(f"Muted audio changed the prediction: {diff}")
    checks["audio_zero_invariance_max_diff"] = diff
    return _check_attention_limits(model, batch, presence, diag, z, gates, checks)


def v2_1_invariants(model, batch):
    return _prefix_invariants(model, batch)


def v2_2_invariants(model, batch):
    checks = _prefix_invariants(model, batch)
    if model.gate_mode == "qr":
        checks["minimum_direction_distance"] = directional_distance(model, batch)
    return checks


def _check_attention_limits(model, batch, presence, diag, z, gates, checks):
    zero = model(batch, gates_override=torch.zeros_like(gates))["logits"]
    zero_neg = model.fuse(batch, -z, presence, torch.zeros_like(gates))
    checks["zero_gate_invariance_max_diff"] = (zero - zero_neg).abs().max().item()
    if checks["zero_gate_invariance_max_diff"] != 0:
        raise RuntimeError(f"Zero-gate invariance failed: {checks['zero_gate_invariance_max_diff']}")
    if model.gate_mode == "log":
        # Independent T and F classifiers can diverge even on identical text states.
        anchor = diag[:, 0]
        if model.control == "independent_heads":
            anchor = model.readout(model.text_states(batch, presence), deterministic=True)
        boundary = (zero - anchor).abs().max().item()
        score_diff = (zero.softmax(-1) - anchor.softmax(-1)) @ model.anchors * model.scale
        score_boundary = score_diff.abs().max().item()
        exact = model.arch == "v2_2" and zero.device.type == "cpu"
        if not (boundary <= (0. if exact else 2e-2) and score_boundary <= (0. if exact else 5e-3)):
            raise RuntimeError(f"Text-anchor mismatch: logit={boundary}, score={score_boundary}")
        checks.update(anchor_max_diff=boundary, anchor_score_max_diff=score_boundary)
    low, high = (model.fuse(batch, z, presence, torch.full_like(gates, g)) for g in (.1, .9))
    response = (high - low).abs().max().item()
    if not math.isfinite(response) or response <= 1e-3:
        raise RuntimeError(f"Insufficient gate response: {response}")
    return dict(checks, gate_response=response)


def preflight(model, corpus, config):
    if model.arch in PREFIX_ARCHES:
        config = model_config(model, config)
    device = model.rho.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if any(p.dtype != torch.bfloat16 for p in model.llm.parameters()):
        raise RuntimeError("Expected a fully BF16 backbone")
    model.train()
    if any(m.training for m in model.llm.modules()):
        raise RuntimeError("Backbone must stay in eval mode")
    optim = optimizer_for(model, config["lr"], config.get("router_lr"))
    micro = config["microbatch"]
    # All sensors present. Initialize router moments or warm up the Tier 1 MLP.
    count = max(2, micro) if model.arch != "tier1" else micro
    # Use long transcripts to exercise padding, attention and activation memory.
    indices = sorted(range(len(corpus.train)), key=lambda i: len(corpus.train.text[i]),
                     reverse=True)[:count]
    update(model, optim, corpus.train, indices, micro)
    if model.arch != "tier1" and not model.router.ema_init.all():
        raise RuntimeError("Preflight failed to initialize router statistics")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    gradients = {}
    loss = update(model, optim, corpus.train, indices, micro,
                  check=lambda m: gradients.update(check_gradients(m)))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    batch = move(collate([corpus.train[i] for i in indices]), device)
    if model.arch == "v2_2":
        checks = v2_2_invariants(model, batch)
    elif model.arch == "v2_1":
        checks = v2_1_invariants(model, batch)
    elif model.arch == "v2":
        checks = v2_invariants(model, batch)
    else:
        checks = dict(minimum_direction_distance=directional_distance(model, batch))
    with torch.no_grad():
        before = model(batch)
        buffer = io.BytesIO()
        torch.save(checkpoint(model, corpus.stats, config, 0, None), buffer)
        model.readout.head[-1].bias.add_(torch.arange(31, device=device))
        moments = {}
        if model.arch != "tier1":
            for key in ("ema_mean", "ema_sq", "ema_init"):
                buf = getattr(model.router, key)
                moments[key] = buf.clone()
                buf.zero_()
        buffer.seek(0)
        restore(model, torch.load(buffer, map_location="cpu"))
        after = model(batch)
        for key, value in moments.items():
            torch.testing.assert_close(getattr(model.router, key), value, rtol=0, atol=0)
        for key in ("logits_diag", "weights", "gates", "log_odds", "logits", "y_hat"):
            if model.arch == "v2_2":
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
            else:
                torch.testing.assert_close(before[key], after[key], rtol=1e-5, atol=1e-6)
    return dict(checks, loss=loss, gradient_norms=gradients,
                checkpoint_parity=True, microbatch_step_seconds=elapsed,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)


def aggregate(root, seeds=(1111, 1113, 1115)):
    root = Path(root)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected three distinct seeds")
    table = ["# CoMoR", "", "Validation-selected test results, mean ± sample SD, n=3. "
             "Historical targets used test selection. Negative MAE differences favor the listed model.", "",
             "| Dataset | Router | MAE | Corr | Acc2 (%) | F1 (%) | Historical MAE | Difference |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for ds, spec in SPECS.items():
        for folder in sorted((root / ds).glob("*")):
            paths = [folder / f"seed_{s}" / "result.json" for s in seeds]
            if not all(p.is_file() for p in paths):
                continue
            rows = [json.loads(p.read_text()) for p in paths]
            if not all(r.get("status") == "complete" and r["selection_split"] == "valid" for r in rows):
                continue
            configs = [dict(r["config"]) for r in rows]
            for seed, cfg in zip(seeds, configs):
                cfg["control"] = saved_control(cfg)
                arch = cfg.setdefault("arch", "tier1")
                cfg["diag_loss"], cfg["projector"] = resolve_options(
                    arch, cfg.get("diag_loss"), cfg.get("projector", "independent"))
                if arch == "tier1":
                    cfg.setdefault("av_dropout", 0.)
                    cfg.setdefault("router_lr", cfg.get("lr", 3e-4))
                if arch in ATTENTION_ARCHES and cfg.get("av_dropout", 0.) != 0.:
                    raise ValueError(f"Unexpected {arch} modality dropout under {folder}")
                cfg["sensor_dropout"] = resolve_sensor_dropout(arch, cfg.get("sensor_dropout"))
                if arch == "v2_2" and cfg.get("gate_mode") not in GATE_MODES:
                    raise ValueError(f"Invalid or missing gate_mode under {folder}")
                expected = variant_folder(arch, cfg["variant"], cfg["diag_loss"], cfg["projector"],
                                          cfg["sensor_dropout"], cfg.get("gate_mode"), cfg["control"])
                if cfg.pop("seed") != seed or cfg["dataset"] != ds or expected != folder.name:
                    raise ValueError(f"Mislabeled run under {folder}")
            if any(c != configs[0] for c in configs):
                raise ValueError(f"Inconsistent training settings under {folder}")
            scores, cells = {}, []
            for key in ("MAE", "Corr", "Acc2", "F1"):
                values = [r["test"][key + "_unrounded"] for r in rows]
                if any(v is None for v in values):
                    scores[key] = None
                    cells.append("undefined")
                    continue
                mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
                scores[key] = dict(mean=mean, sample_sd=sd, seeds=values)
                scale = 100 if key in ("Acc2", "F1") else 1
                cells.append(f"{mean * scale:.4f} ± {sd * scale:.4f}")
            diff = scores["MAE"]["mean"] - spec.target
            summary[f"{ds}/{folder.name}"] = dict(metrics=scores, target=spec.target,
                                                 difference=diff, beats_target=diff < 0)
            table.append(f"| {ds} | {folder.name} | " + " | ".join(cells) +
                         f" | {spec.target:.3f} | {diff:+.5f} |")
    if not summary:
        raise ValueError("No complete three-seed sets")
    write_json(root / "summary.json", dict(seeds=seeds, results=summary))
    (root / "summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    return summary
