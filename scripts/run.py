#!/usr/bin/env python3
"""Local-only CoMoR entrypoint."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  HF_HOME=str(ROOT / ".cache/hf"), XDG_CACHE_HOME=str(ROOT / ".cache"))
import torch

from comor_tier1.audit import audit
from comor_tier1.backbone import load_local
from comor_tier1.data import BACKBONE, SPECS, Corpus, embedding_rms
from comor_tier1.math_utils import ARCHES, ATTENTION_ARCHES, DIAG_LOSSES
from comor_tier1.model import (CoMoR, CONTROLS, GATE_MODES, PROJECTORS, VARIANTS, resolve_gate_mode,
                               resolve_options, resolve_sensor_dropout, saved_control)
from comor_tier1.trainer import aggregate, fit, preflight, restore, seed_all, variant_folder


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("train", "preflight"):
        p = sub.add_parser(cmd)
        p.add_argument("--dataset", choices=SPECS, required=True)
        p.add_argument("--router-variant", dest="variant", choices=VARIANTS, default="full")
        p.add_argument("--control", choices=CONTROLS, default="none")
        p.add_argument("--arch", choices=ARCHES, default="tier1_1")
        p.add_argument("--gate-mode", choices=GATE_MODES, help="v2_2 routing (default log)")
        p.add_argument("--diag-loss", choices=DIAG_LOSSES)
        p.add_argument("--projector", choices=PROJECTORS, default="independent")
        p.add_argument("--router-lr", type=float)
        p.add_argument("--av-dropout", type=float)
        p.add_argument("--sensor-dropout", type=float,
                       help="Post-pooling channel dropout shared across slots (v2_1/v2_2 default 0.2)")
        p.add_argument("--seed", type=int, default=1111)
        p.add_argument("--microbatch", type=int, default=4)
        p.add_argument("--accum", type=int, default=4)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--epochs", type=int, default=25)
        p.add_argument("--patience", type=int, default=6)
        if cmd == "train":
            p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("audit")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--gate-mode", choices=GATE_MODES, help="Check the saved routing mode")
    p.add_argument("--control", choices=CONTROLS, help="Check the saved architectural control")
    p = sub.add_parser("aggregate")
    p.add_argument("--seeds", nargs=3, type=int, default=[1111, 1113, 1115])
    args = parser.parse_args()
    if args.command in ("train", "preflight"):
        legacy = args.arch == "tier1"
        try:
            args.diag_loss, args.projector = resolve_options(args.arch, args.diag_loss, args.projector)
            args.sensor_dropout = resolve_sensor_dropout(args.arch, args.sensor_dropout)
            args.gate_mode = resolve_gate_mode(args.arch, args.gate_mode)
        except ValueError as exc:
            parser.error(str(exc))
        if args.router_lr is None:
            args.router_lr = 1e-3 if args.arch in ATTENTION_ARCHES else (args.lr if legacy else 3e-3)
        if args.av_dropout is None:
            args.av_dropout = .2 if args.arch == "tier1_1" else 0.
        try:
            saved_control(vars(args))
        except ValueError as exc:
            parser.error(str(exc))
        if args.arch in ATTENTION_ARCHES and args.av_dropout:
            parser.error(f"{args.arch} requires zero modality dropout")
        if not (args.router_lr > 0 and 0 <= args.av_dropout <= 1):
            parser.error("Require positive router LR and A/V dropout in [0, 1]")
        if legacy and (args.av_dropout or args.router_lr != args.lr):
            parser.error("Tier 1 uses zero modality dropout and the base learning rate for routing")
    return args


def main():
    args = arguments()
    if args.command == "aggregate":
        aggregate(OUTPUTS, args.seeds)
        print((OUTPUTS / "summary.md").read_text())
        return
    state = None
    if args.command == "audit":
        path = args.checkpoint.resolve()
        if ROOT not in path.parents:
            raise ValueError("Audit checkpoints must be inside CoMoR_Tier1")
        state = torch.load(path, map_location="cpu")
        config = state["config"]
        control = saved_control(config)
        if args.control is not None and args.control != control:
            raise ValueError("Checkpoint control mismatch")
        arch = config.get("arch", "tier1")
        if arch == "v2_2" and config.get("gate_mode") not in GATE_MODES:
            raise ValueError("Invalid or missing checkpoint gate_mode")
        mode = resolve_gate_mode(arch, config.get("gate_mode"))
        if args.gate_mode is not None and args.gate_mode != mode:
            raise ValueError("Checkpoint gate_mode mismatch")
        outdir = path.parent / "reaudit"
    else:
        config = {k: v for k, v in vars(args).items() if k not in ("command", "overwrite")}
        if min(config[k] for k in ("microbatch", "accum", "epochs", "patience", "lr")) <= 0:
            raise ValueError("All training settings must be positive")
        folder = variant_folder(args.arch, args.variant, args.diag_loss, args.projector,
                                args.sensor_dropout, args.gate_mode, args.control)
        outdir = OUTPUTS / args.dataset / folder / f"seed_{args.seed}"
        if args.command == "train" and (outdir / "result.json").exists() and not args.overwrite:
            raise FileExistsError(f"Completed run at {outdir}. Use --overwrite to replace it.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable GPU allocation is required")
    seed_all(config["seed"])
    spec = SPECS[config["dataset"]]
    device = torch.device("cuda:0")
    print(json.dumps(config), flush=True)
    llm, tokenizer = load_local(BACKBONE, device)
    corpus = Corpus(spec.path, tokenizer, state["stats"] if state else None)
    rho = (float(state["model"]["rho"]) if state else
           embedding_rms(llm.transformer.get_input_embeddings(), corpus.train))
    model = CoMoR(llm, tokenizer, corpus.dims, spec.scale, spec.lang, config["variant"], rho,
                  arch=config.get("arch", "tier1"), projector=config.get("projector", "independent"),
                  diag_loss=config.get("diag_loss"), sensor_dropout=config.get("sensor_dropout"),
                  gate_mode=config.get("gate_mode"), control=config.get("control", "none")).to(device)
    print(f"train={len(corpus.train)} dims={corpus.dims} rho={rho:.8f} "
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}", flush=True)
    if args.command == "preflight":
        result = preflight(model, corpus, config)
    elif args.command == "audit":
        restore(model, state)
        result = audit(model, corpus, config, outdir, state["epoch"], state["valid_mae"])
    else:
        if args.overwrite and (outdir / "result.json").exists():
            (outdir / "result.json").unlink()
        result = fit(model, corpus, config, outdir)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
