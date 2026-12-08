"""One allocated-GPU smoke step with verified real data and reversible checkpoint reload."""
from _environment import local_runtime

local_runtime()
import json
import math

import torch

from comor_v2.data import SPECS
from comor_v2.pipeline import options, prepare
from comor_v2.runtime import project_output, run_lock, write_json
from comor_v2.trainer import (TrainConfig, denominators, parameter_groups, restore_checkpoint,
                              save_checkpoint, task_loss)


def gradient_norm(model, select):
    total = 0.
    found = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or not select(name):
            continue
        found += 1
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Missing or nonfinite gradient for {name}")
        total += float(parameter.grad.float().norm()) ** 2
    if not found or total == 0:
        raise RuntimeError("Expected a nonzero parameter-group gradient")
    return total ** .5


def run(args):
    cfg = TrainConfig(microbatch=args.microbatch, accumulation=args.accumulation,
                      max_text_tokens=args.max_text_tokens)
    out = project_output(args.output_dir) / "preflight" / args.dataset / args.backbone_mode / args.variant / f"seed_{args.seed}"
    with run_lock(out):
        model, _, loaders, common, identity, audit, data_path = prepare(args, cfg)
        identity = dict(identity, purpose="single-step-preflight")
        expected = {"mosi": (1284, 229, 686), "sims": (1368, 456, 457)}
        sizes = tuple(len(loaders[k].loader.dataset) for k in ("train", "valid", "test"))
        if data_path == SPECS[args.dataset].path and expected[args.dataset] != sizes:
            raise ValueError(f"Unexpected split sizes: {sizes}")
        if data_path == SPECS["mosi"].path and not audit["test"]["vision"]["recovered_frames"] > 0:
            raise ValueError("MOSI test visual truncation audit recovered no trailing nonzero frames")
        batch = next((b for b in loaders["train"] if b["presence"].any(0).all()), None)
        if batch is None:
            raise RuntimeError("No train batch with both audio and visual observations")
        model.train()
        optimizer = torch.optim.AdamW(parameter_groups(model, cfg))
        mask = batch["presence"].bool()
        scale = SPECS[args.dataset].scale
        out_scores = model(batch)
        loss = task_loss(out_scores, batch, mask, args.dataset, scale, model.variant,
                         denominators([batch], [mask], args.dataset, model.variant))
        loss.backward()
        checks = {"readout": lambda n: n.startswith("readout.")}
        if model.variant != "T":
            checks.update(audio=lambda n: n.startswith("audio_encoder."),
                          vision=lambda n: n.startswith("vision_encoder."),
                          null=lambda n: n == "null_anchors",
                          router=lambda n: n.startswith("router.") or n in {"global_logits", "modality_bias"})
        if args.backbone_mode == "lora":
            checks["lora_B"] = lambda n: n.endswith(".lora_B")
        gradients = {name: gradient_norm(model, rule) for name, rule in checks.items()}
        torch.nn.utils.clip_grad_norm_(list(p for p in model.parameters() if p.requires_grad),
                                       cfg.gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        b_norms = {n: float(p.detach().float().norm()) for n, p in model.named_parameters()
                   if n.endswith(".lora_B")}
        if args.backbone_mode == "lora" and (not b_norms or min(b_norms.values()) <= 0
                                              or not all(math.isfinite(v) for v in b_norms.values())):
            raise RuntimeError("LoRA-B was not updated in every selected Q/V projection")
        model.eval()
        with torch.no_grad():
            before = model(batch)
            tangent = model.tangent_audit(batch) if model.variant != "T" else None
            if tangent and tangent["direction_fraction_above_1e-3"] < .9:
                raise RuntimeError(f"Insufficient first-layer angular response: {tangent}")
            checkpoint = out / "best_valid_mae.pt"
            save_checkpoint(model, checkpoint, identity=identity, epoch=0, valid_mae=None)
            # Destroy the readout bias so a no-op load cannot pass this verification.
            model.readout[-1].bias.add_(1.)
            restore_checkpoint(model, checkpoint, identity)
            restored = model(batch)
            error = max(float((before[k]-restored[k]).abs().max())
                        for k in ("z_hat", "polarity", "gates"))
            if not error < 1e-6:
                raise RuntimeError(f"Checkpoint round trip changed outputs by {error}")
        record = {"identity": identity, "data_sha256": common["data_sha256"],
                  "cache_payload_sha256": common["probe_payload_sha256"], "mask_audit": audit,
                  "samples_per_split": sizes, "batch_ids": batch["id"], "loss": float(loss.detach()),
                  "gradient_norms": gradients, "lora_B_norms_after_step": b_norms,
                  "first_rmsnorm": tangent, "max_reload_error": error,
                  "gpu": torch.cuda.get_device_name(), "peak_bytes": torch.cuda.max_memory_allocated()}
        write_json(out / "preflight.json", record)
        print(json.dumps({"report": str(out / "preflight.json"), "reload_error": error}))


if __name__ == "__main__":
    parser = options(__doc__)
    parser.set_defaults(microbatch=2)
    run(parser.parse_args())
