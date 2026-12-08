"""Verify one natural G update and endpoint interventions on an allocated GPU."""

if __package__:
    from ._stage15_environment import local_runtime15
else:
    from _stage15_environment import local_runtime15

local_runtime15()

import argparse
import json
import math
from pathlib import Path

import torch

from comor_v2 import stage15_io as io
from comor_v2.runtime import DEFAULT_BACKBONE, file_hash, write_json
from comor_v2.stage15_eval import CORNERS, corner_reference
from comor_v2.stage15_model import task_loss15
from comor_v2.stage15_run import Context, make_recipe, train_config
from comor_v2.trainer import parameter_groups, restore_checkpoint, save_checkpoint


def _gradient_norms(model):
    groups = {"audio": [], "vision": [], "global_gate": [], "null": [], "readout": []}
    if model.backbone_mode != "frozen":
        groups["lora_B"] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Missing or nonfinite gradient for {name}")
        if name.endswith(".lora_A"):
            continue  # With B initialized to zero, A has a zero gradient on the first step.
        if name == "global_logits":
            if (p.grad == 0).any():
                raise RuntimeError("Both G logits must receive a natural-task gradient")
            key = "global_gate"
        elif name == "null_anchors":
            key = "null"
        elif name.endswith(".lora_B"):
            key = "lora_B"
        elif name.startswith("audio_encoder."):
            key = "audio"
        elif name.startswith("vision_encoder."):
            key = "vision"
        elif name.startswith("readout."):
            key = "readout"
        else:
            raise ValueError(f"Unexpected Stage 1.5 G trainable: {name}")
        groups[key].append(float(p.grad.detach().float().norm()))
    norms = {k: math.hypot(*v) for k,v in groups.items()}
    if any(not math.isfinite(norm) or norm <= 0 for norm in norms.values()):
        raise RuntimeError(f"Natural-task gradients did not reach every group: {norms}")
    return norms


@torch.no_grad()
def _audit_layout(model, batch):
    """Check retained slot counts and the actual RoPE indices on real and simulated missingness."""
    original = batch["presence"].bool()
    test_presence = original.clone()
    test_presence[0, 0] = False
    if len(original) > 1:
        test_presence[1, 1] = False
    if len(original) > 2:
        test_presence[2] = False
    fixed = 1 + sum(torch.as_tensor(batch[k]).numel()
                    for k in ("wrapper_before_ids", "wrapper_after_ids", "prompt_ids"))
    slot_start = 1 + torch.as_tensor(batch["wrapper_before_ids"]).numel()
    evidence = model._evidence(batch)
    read = model.backbone.get_input_embeddings()(torch.as_tensor(batch["prompt_ids"][-1],
                                                                 device=original.device))
    for available in (original, test_presence):
        expected = fixed + batch["token_mask"].sum(-1) + 4 * available.sum(-1)
        for corner in CORNERS:
            forced = torch.tensor([int(x) for x in corner], device=available.device)
            slots, mask, positions = model._sequence(batch, available, forced[None, :] * available)
            left = (torch.arange(mask.size(1), device=mask.device)[None, :]
                    >= mask.size(1)-expected[:,None])
            correct_pos = (left.long().cumsum(-1)-1).clamp_min(0)
            if not (torch.equal(mask.bool(), left) and torch.equal(positions, correct_pos)
                    and torch.equal(slots[:, -1], read.expand_as(slots[:, -1]))):
                raise RuntimeError(f"Slot visibility, prompt READ or RoPE positions failed for {corner}")
            agreed = model._interpolate(evidence, forced[None, :] * available).to(slots.dtype)
            for i, observed in enumerate(available):
                expected_slots = agreed[i, observed].flatten(0, 1)
                visible = slots[i, mask[i].bool()]
                if not torch.equal(visible[slot_start:slot_start + len(expected_slots)], expected_slots):
                    raise RuntimeError(f"Wrong modality retained in visible slots for {corner}")
    return {"observed_presence": original.int().tolist(), "simulated_presence": test_presence.int().tolist(),
            "corners_checked": list(CORNERS), "observed_tokens": (fixed + batch["token_mask"].sum(-1)
                                                                   + 4*original.sum(-1)).tolist()}


def _max_error(left, right):
    keys = ("z_hat", "polarity", "gates", "gate_logits")
    if "hl_logits" in left:
        keys += ("hl_logits",)
    errors = {k: float((left[k]-right[k]).abs().max()) for k in keys}
    if not all(math.isfinite(v) for v in errors.values()):
        raise FloatingPointError(f"Nonfinite preflight outputs: {errors}")
    return errors


def verify_step(model, batch, dataset, scale, recipe, directory, identity):
    """Single-device callable used by both the real GPU entry point and tiny CPU test."""
    if model.variant != "G" or not batch["presence"].bool().any(0).all():
        raise ValueError("Stage 1.5 preflight needs G and observed examples of each modality")
    checkpoint = io.checked(Path(directory) / "best_valid_mae.pt")
    cfg = train_config(recipe)
    groups = parameter_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups)
    bs = {n:p for n,p in model.named_parameters() if n.endswith(".lora_B")}
    if any(torch.count_nonzero(p).item() for p in bs.values()):
        raise ValueError("Expected fresh zero-initialized LoRA-B matrices")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = task_loss15(model(batch), batch, dataset, scale)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite natural preflight task loss")
    loss.backward()
    gradients = _gradient_norms(model)
    params = [p for group in groups for p in group["params"]]
    torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    b_norms = {n:float(p.detach().float().norm()) for n,p in bs.items()}
    if any(v <= 0 or not math.isfinite(v) for v in b_norms.values()):
        raise RuntimeError("At least one LoRA-B value did not update")
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    model.eval()
    with torch.no_grad():
        layout = _audit_layout(model, batch)
        tangent = model.tangent_audit(batch)
        if not tangent["direction_fraction_above_1e-3"] >= .9:
            raise RuntimeError(f"First layer angular response too small: {tangent}")
        natural = model(batch)
        override_errors = _max_error(natural, model(batch, gate_override=natural["gates"]))
        if max(override_errors.values()) >= 1e-6:
            raise RuntimeError(f"Self-override disagrees with natural predictions: {override_errors}")
        save_checkpoint(model, checkpoint, identity=identity, epoch=0, valid_mae=None)
        # Exercise restore for every trainable parameter, including all G, LoRA and readout heads.
        for p in params:
            p.zero_()
        corrupted = _max_error(natural, model(batch))
        if max(corrupted.values()) <= 1e-6:
            raise RuntimeError("Perturbation failed to change the output")
        restore_checkpoint(model, checkpoint, identity)
        reload_errors = _max_error(natural, model(batch))
        if max(reload_errors.values()) >= 1e-6:
            raise RuntimeError(f"Preflight checkpoint round-trip error: {reload_errors}")
        rows, refs = corner_reference(model, [batch], dataset, scale)
        for row in rows:
            y = row["label"]
            efficiency = (abs(y-row["00"])-abs(y-row["11"]))/scale
            if not math.isclose(row["u_a"]+row["u_v"], efficiency, abs_tol=1e-6, rel_tol=1e-6):
                raise RuntimeError("Endpoint reference utilities are in inconsistent label units")
    return {"loss": float(loss.detach()), "batch_ids": batch["id"], "gradient_norms": gradients,
            "lora_B_norms_after_step": b_norms, "layout": layout, "first_rmsnorm": tangent,
            "self_override_errors": override_errors, "max_perturbation":max(corrupted.values()),
            "reload_errors": reload_errors, "max_reload_error":max(reload_errors.values()),
            "five_conditions": ["natural", *CORNERS], "references": refs, "reference_rows": rows,
            "checkpoint_sha256": file_hash(checkpoint)}


def run(args):
    recipe = make_recipe(args.mode, args.head, microbatch=args.microbatch, max_text_tokens=args.max_text_tokens)
    directory = io.checked(io.ROOT/"preflight"/args.dataset/args.mode/args.head/f"seed_{args.seed}")
    with io.claim(directory/"preflight.claim") as acquired:
        if not acquired:
            raise RuntimeError(f"Preflight already in progress in {directory}")
        ctx = Context(args.dataset, labels=("train",), backbone=args.backbone)
        sizes = {name:len(view.ids) for name,view in ctx.splits.items()}
        expected = (1284,229,686) if args.dataset=="mosi" else (1368,456,457)
        if tuple(sizes[n] for n in ("train","valid","test")) != expected:
            raise ValueError(f"Unexpected {args.dataset} sample counts: {sizes}")
        audit = ctx.cache["mask_audit"]
        if args.dataset=="mosi" and audit["test"]["vision"]["recovered_frames"] <= 0:
            raise ValueError("MOSI test mask audit failed to recover trailing observed visual frames")
        identity = {"purpose":"stage15_one_step", "seed":args.seed, "recipe_key":io.recipe_key(
            args.dataset, recipe, ctx.sources), "preflight_sha256":file_hash(__file__)}
        report_file = io.checked(directory/"preflight.json")
        if report_file.exists():
            existing = io.read(report_file)
            if existing["identity"] != identity or existing["checkpoint_sha256"] != file_hash(
                    io.checked(directory/"best_valid_mae.pt")):
                raise ValueError(f"Preflight artifacts differ from the requested configuration: {directory}")
            return report_file
        batch = next((b for b in ctx.loader("train",recipe,args.seed)
                      if b["presence"].bool().any(0).all()
                      and (args.dataset!="mosi" or (b["labels"]!=0).any())), None)
        if batch is None:
            raise ValueError("No suitable preflight batch")
        torch.cuda.reset_peak_memory_stats(ctx.device)
        model = ctx.make_model(recipe, args.seed, variant="G")
        result = verify_step(model, batch, args.dataset, ctx.spec.scale, recipe, directory, identity)
        result.update(identity=identity, recipe=recipe, dataset=args.dataset, gpu=torch.cuda.get_device_name(ctx.device),
                      peak_bytes=torch.cuda.max_memory_allocated(ctx.device), mask_audit=audit,
                      data_sha256=ctx.sources["data_sha256"], cache_payload_sha256=ctx.sources["probe_payload_sha256"],
                      samples_per_split=sizes)
        write_json(report_file,result)
        return report_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=io.DATASETS, required=True)
    parser.add_argument("--backbone-mode", "--mode", dest="mode", choices=io.MODES, default="lora_full")
    parser.add_argument("--head", choices=io.HEADS, default="hl_gauss")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--max-text-tokens", type=int, default=128)
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    print(json.dumps({"report":str(run(parser.parse_args()))}))


if __name__ == "__main__":
    main()
