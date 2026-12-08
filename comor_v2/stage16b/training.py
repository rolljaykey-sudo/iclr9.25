"""Fit and verify the single-forward causal dual-readout model."""
from itertools import islice
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..evaluation import metrics
from .io import checked
from ..stage15_model import task_loss15
from ..stage15_run import train_config
from ..trainer import parameter_groups, restore_checkpoint, save_checkpoint


def actions(count, generator):
    """NaNs select learned gates. The other actions are visible in-place endpoints."""
    draws = torch.rand(count, generator=generator)
    out = torch.full((count, 2), float("nan"))
    for i, endpoint in enumerate(((0., 0.), (1., 0.), (0., 1.), (1., 1.))):
        lo, hi = (6+i)/10, (7+i)/10
        out[(draws >= lo) & (draws < hi)] = torch.tensor(endpoint)
    return out


def denominators(window, dataset):
    n = sum(batch["labels"].numel() for batch in window)
    signs = sum(int((batch["labels"] != 0).sum()) for batch in window) if dataset=="mosi" else n
    present_v = sum(int(batch["presence"][:, 1].sum()) for batch in window)
    return n, signs, present_v


def loss_terms(out, batch, dataset, scale, counts, aux):
    """All denominators cover the entire accumulation window, including sparse vision."""
    lt = task_loss15(out["t"], batch, dataset, scale, counts[:2])
    lm = task_loss15(out["m"], batch, dataset, scale, counts[:2])
    total = .5*(lt+lm)
    if aux:
        pred = out["vision_z"].reshape(-1).float()
        z = batch["labels"].reshape(-1).float()/scale
        valid = batch["presence"][:,1].bool()
        losses = F.smooth_l1_loss(pred, z, beta=.1, reduction="none")
        total = total + aux * (losses * valid).sum()/max(counts[2],1)
    return total


@torch.inference_mode()
def validation(model, loader, dataset, scale):
    model.eval()
    y, text, multimodal = [], [], []
    for batch in loader:
        out = model(batch)
        y.extend(batch["labels"].reshape(-1).tolist())
        for dest,key in ((text,"t"),(multimodal,"m")):
            dest.extend((out[key]["z_hat"].float().reshape(-1)*scale).tolist())
    st, sm = metrics(dataset,y,text), metrics(dataset,y,multimodal)
    return {"t":st, "m":sm, "selection_mae":(st["selection_mae"]+sm["selection_mae"])/2}


def train(model, train_loader, selection_loader_or_None, *, dataset, scale, recipe,
          checkpoint, identity, epochs=None, seed=2026):
    """Restore the earliest minimum of mean native t/m MAEs or the exact fixed refit epoch."""
    checkpoint = checked(checkpoint)
    if dataset not in ("mosi","sims") or scale<=0:
        raise ValueError("Invalid training dataset or scale")
    cfg = train_config(recipe)
    selection = selection_loader_or_None
    if (selection is None) != (epochs is not None):
        raise ValueError("Supply selection data or a fixed positive epoch count")
    if epochs is not None and (type(epochs) is not int or not 1 <= epochs <= cfg.epochs):
        raise ValueError("Fixed refit epoch exceeds the original scheduler horizon")
    steps_per_epoch = math.ceil(len(train_loader)/cfg.accumulation)
    if not steps_per_epoch:
        raise ValueError("Empty training data")
    horizon = steps_per_epoch*cfg.epochs
    warmup = max(1, math.ceil(horizon*cfg.warmup))
    def factor(step):
        if step < warmup:
            return (step+1)/warmup
        fraction = min(1.,(step-warmup)/max(1,horizon-warmup))
        return .5*(1+math.cos(math.pi*fraction))

    groups = parameter_groups(model,cfg)
    params = [p for grp in groups for p in grp["params"]]
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    best, best_epoch, history = math.inf, None, []
    for epoch in range(1,(epochs or cfg.epochs)+1):
        model.train()
        generator = torch.Generator().manual_seed(seed+10000+epoch)
        iterator = iter(train_loader)
        total, seen = 0., 0
        while window := list(islice(iterator,cfg.accumulation)):
            counts = denominators(window,dataset)
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                gate = actions(len(batch["labels"]),generator)
                output = model(batch,gate_override=gate)
                loss = loss_terms(output,batch,dataset,scale,counts,model.aux)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite dual-readout loss")
                loss.backward()
                total += loss.detach().item()*counts[0]
            torch.nn.utils.clip_grad_norm_(params,cfg.gradient_clip,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            seen += counts[0]
        entry = {"epoch":epoch,"train_loss":total/seen,"scheduler_step":scheduler.last_epoch}
        if selection is not None:
            scores = validation(model,selection,dataset,scale)
            entry["validation"] = scores
            if scores["selection_mae"] < best:
                best, best_epoch = scores["selection_mae"], epoch
                save_checkpoint(model,checkpoint,identity=identity,epoch=epoch,valid_mae=best)
        history.append(entry)
        if selection is not None and epoch-best_epoch >= cfg.patience:
            break
    if selection is None:
        best, best_epoch = None, epochs
        save_checkpoint(model,checkpoint,identity=identity,epoch=best_epoch,valid_mae=None)
    if restore_checkpoint(model,checkpoint,identity) != (best_epoch,best):
        raise ValueError("Restored epoch/selection MAE differs from selected checkpoint")
    model.eval()
    return {"best_epoch":best_epoch,"best_valid_mae":best,"selection_mae":best,"epochs_run":len(history),
            "selection":"fixed_epochs" if selection is None else "mean_of_t_m_validation_mae",
            "scheduler_horizon_steps":horizon,"history":history}


def _perturb_observations(batch):
    altered = dict(batch)
    if not batch["presence"].bool().all():
        raise ValueError("Use a preflight batch with both observed modalities for every row")
    changed_lengths = False
    for name in ("audio","vision"):
        raw = batch[name].roll(1,0).clone()
        length = batch[name+"_lengths"].roll(1,0).clone()
        original = batch[name+"_lengths"]
        if torch.equal(length,original):
            if raw.shape[1] < 2:
                raw = F.pad(raw,(0,0,0,1))
            length = torch.where(length > 1,length-1,length+1)
        changed_lengths |= not torch.equal(length,original)
        # Deterministic perturbation also works for constant raw channels or a single example.
        raw = raw.flip(-1)*-.7 + .25
        mask = torch.arange(raw.shape[1],device=raw.device)[None,:] < length[:,None]
        altered[name] = raw * mask[:,:,None]
        altered[name+"_lengths"] = length
    if not changed_lengths:
        raise AssertionError("A/V length perturbation was ineffective")
    return altered


def preflight(model, batch, dataset, scale, recipe, checkpoint, identity):
    checkpoint = checked(checkpoint)
    forwards = []
    hook = model.backbone.register_forward_pre_hook(lambda *_: forwards.append(1))
    try:
        model.eval()
        with torch.no_grad():
            clean = model(batch)
            altered = model(_perturb_observations(batch))
            dt = max((clean["t"][k]-altered["t"][k]).abs().max().item() for k in clean["t"])
            dm = (clean["m"]["z_hat"]-altered["m"]["z_hat"]).abs().max().item()
        if len(forwards)!=2 or not dt<1e-6 or not dm>0 or not math.isfinite(dm):
            raise ValueError(f"Causal preflight failed: t={dt}, m={dm}, forwards={len(forwards)}")
        model.train()
        optimizer = torch.optim.AdamW(parameter_groups(model,train_config(recipe)))
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss = loss_terms(out,batch,dataset,scale,denominators([batch],dataset),model.aux)
        loss.backward()
        if len(forwards)!=3:
            raise ValueError("Training batch required more than one backbone forward")
        groups = model.audit_groups()
        norms = {}
        for name, params in groups.items():
            squares = []
            for p in params:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise ValueError(f"Missing or nonfinite {name} gradient")
                squares.append(p.grad.detach().float().square().sum().item())
            norm = math.sqrt(sum(squares))
            if not norm > 0:
                raise ValueError(f"No gradient reached {name}")
            norms[name] = norm
        optimizer.step()
        model.eval()
        with torch.no_grad():
            target = model(batch)
        save_checkpoint(model,checkpoint,identity=identity,epoch=1,valid_mae=None)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(.02)
        restore_checkpoint(model,checkpoint,identity)
        with torch.no_grad():
            reloaded = model(batch)
            errors = {key:max((target[key][k]-reloaded[key][k]).abs().max().item() for k in target[key])
                      for key in ("t","m")}
        if not all(e<1e-6 for e in errors.values()) or len(forwards)!=5:
            raise ValueError(f"Reload failed: {errors}, forwards={len(forwards)}")
        return {"causal_t_max_abs":dt,"changed_m_max_abs":dm,"changed_av_lengths":True,
                "reload_max_abs":errors,"backbone_calls":len(forwards),"batches_forwarded":5,
                "gradient_norms":norms,"loss":float(loss.detach())}
    finally:
        hook.remove()
