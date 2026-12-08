"""Wire local data, cached diagnostics and the Hugging Face Qwen2 base model."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .data import SPECS, load_splits, read_total_labels
from .model import CoMoRModel, canonical_variant
from .oof_probe import load_cache
from .runtime import (DEFAULT_BACKBONE, DEFAULT_OUTPUT, PROJECT, base_identity, file_hash,
                      fingerprint, project_output, run_lock, write_json)
from .trainer import TrainConfig, build_loaders, fit, restore_checkpoint, seed_all


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=tuple(SPECS), required=True)
    parser.add_argument("--variant", type=canonical_variant, default="C")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--backbone-mode", choices=["lora", "frozen"], default="lora")
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--lora-layers", type=int, nargs="+", metavar="INDEX",
                        help="Zero-based Q/V layer indices. Default: every decoder layer.")
    parser.add_argument("--data", type=Path, help="Override the official local PKL")
    parser.add_argument("--cache", type=Path, help="Verified OOF cache; default <output-dir>/cache/oof_cache_<dataset>.pt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-text-tokens", type=int, default=128)
    return parser


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("The production entry point needs an allocated CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected device must support native bfloat16")
    return torch.device("cuda", 0)


def prepare(args, cfg):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

    spec = SPECS[args.dataset]
    device = require_gpu()
    if args.backbone_mode == "frozen" and args.lora_layers is not None:
        raise ValueError("--lora-layers is meaningful only with --backbone-mode lora")
    root = project_output(args.output_dir)
    path = Path(args.data or spec.path).resolve()
    cache_path = args.cache or root / "cache" / f"oof_cache_{args.dataset}.pt"
    cache = load_cache(args.dataset, path, cache_path)
    splits = load_splits(args.dataset, path, label_splits=("train", "valid"))
    # Verify the independently rebuilt masks agree with the immutable probe input.
    for name, split in splits.items():
        if split.audit != cache["mask_audit"][name]:
            raise ValueError(f"Frame-mask audit mismatch on {name}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, local_files_only=True, use_fast=True)
    config = Qwen2Config.from_pretrained(args.backbone, local_files_only=True)
    if config.bos_token_id is None:
        raise ValueError("Missing Qwen BOS ID")
    train, loaders = build_loaders(splits, cache, tokenizer, config.bos_token_id, args.dataset,
                                   cfg, device, args.seed)
    common = {
        "protocol": "comor-v2-stage1", "dataset": args.dataset,
        "data_sha256": cache["data_sha256"], "probe_config_sha256": cache["config_sha256"],
        "probe_payload_sha256": cache["payload_sha256"], "base": base_identity(args.backbone),
        "backbone_mode": args.backbone_mode, "lora_layers": args.lora_layers,
        "lora": {"r": 8, "alpha": 16, "dropout": .05}, "dtype": "bfloat16",
        "attention": "eager-cache-free-fp32-qk", "seed": args.seed, "config": asdict(cfg),
        "source_sha256": {name: file_hash(PROJECT / "comor_v2" / name) for name in
                          ("model.py", "trainer.py", "pipeline.py", "data.py", "oof_probe.py", "evaluation.py")},
    }
    key = fingerprint(common)
    identity = {"comparison_key": key, "variant": args.variant}
    seed_all(args.seed)
    backbone = Qwen2Model.from_pretrained(args.backbone, torch_dtype=torch.bfloat16,
                                          local_files_only=True, attn_implementation="eager")
    backbone.to(device)
    model = CoMoRModel(backbone, spec.audio_dim, spec.vision_dim, variant=args.variant,
                       backbone_mode=args.backbone_mode, lora_layers=args.lora_layers,
                       checkpointing=True, fp32_qk=True)
    return model, train, loaders, common, identity, cache["mask_audit"], path


def release_test_labels(loader, path, scale):
    """Bind native M labels only after the chosen checkpoint has been restored."""
    view = loader.loader.dataset
    if view.labels or view.split.labels is not None:
        raise RuntimeError("Test labels were released before validation selection")
    view.split.labels = read_total_labels(path, "test", view.split.ids, scale)
    view.labels = True


def run(args):
    from .evaluation import post_evaluate
    cfg = TrainConfig(epochs=args.epochs, patience=args.patience, microbatch=args.microbatch,
                      accumulation=args.accumulation, max_text_tokens=args.max_text_tokens)
    root = project_output(args.output_dir)
    directory = root / args.dataset / args.backbone_mode / args.variant / f"seed_{args.seed}"
    with run_lock(directory):
        if (directory / "evaluation.json").exists():
            raise FileExistsError(f"Completed run at {directory}; use the aggregator to refresh paired analyses")
        if (directory / "manifest.json").exists() and not args.evaluate_only:
            raise FileExistsError(f"Run already exists at {directory}; choose a fresh output root or --evaluate-only")
        if args.evaluate_only and not (directory / "training.json").is_file():
            raise ValueError("--evaluate-only requires completed validation selection")
        model, train, loaders, common, identity, _, path = prepare(args, cfg)
        if args.evaluate_only:
            old = json.loads((directory / "manifest.json").read_text())
            if old["identity"] != identity:
                raise ValueError("Configuration differs from the saved run")
            epoch, mae = restore_checkpoint(model, directory / "best_valid_mae.pt", identity)
            selected = json.loads((directory / "training.json").read_text())
            if (epoch, mae) != (selected["best_epoch"], selected["best_valid_mae"]):
                raise ValueError("Checkpoint and completed validation selection disagree")
        else:
            params = {k: sum(p.numel() for n, p in model.named_parameters()
                             if p.requires_grad and n.endswith(k)) for k in (".lora_A", ".lora_B")}
            write_json(directory / "manifest.json", {"identity": identity, "common": common,
                       "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "lora_parameter_counts": params})
            fit(model, train, loaders["valid"], dataset=args.dataset, scale=SPECS[args.dataset].scale,
                cfg=cfg, seed=args.seed, directory=directory, identity=identity)
        release_test_labels(loaders["test"], path, SPECS[args.dataset].scale)
        return post_evaluate(model, loaders, args.dataset, args.variant, SPECS[args.dataset].scale,
                             directory, args.seed, data_path=path, comparison_key=identity["comparison_key"])
