"""Step A training and final evaluation with separate label-release entry points."""
from dataclasses import asdict
from itertools import islice
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import stage15_io as io
from .data import FeatureDataset, SPECS, load_splits
from .oof_probe import load_cache
from .pipeline import require_gpu
from .runtime import DEFAULT_BACKBONE, DEFAULT_OUTPUT, PROJECT, base_identity, file_hash, write_json
from .stage15_eval import natural_predictions, export_base
from .stage15_model import Stage15Model, TokenBatch15, sample_actions, task_loss15
from .trainer import (DeviceBatches, TrainConfig, parameter_groups, restore_checkpoint,
                      save_checkpoint, seed_all)


def make_recipe(mode, head, **options):
    if mode not in io.MODES or head not in io.HEADS:
        raise ValueError("Invalid backbone or readout")
    return {"mode":mode, "head":head, **asdict(TrainConfig(**options))}


def train_config(recipe):
    return TrainConfig(**{k:v for k,v in recipe.items() if k not in ("mode", "head")})


class Context:
    """Read immutable inputs. Neither model weights nor tokenizer are needed for CPU routing."""
    def __init__(self, dataset, labels=("train",), backbone=DEFAULT_BACKBONE, device=None,
                 *, data=None, cache_path=None):
        if "test" in labels:
            io.require_confirmed(dataset)
        self.dataset = dataset
        self.spec = SPECS[dataset]
        self.path = Path(data or self.spec.path)
        self.backbone = Path(backbone)
        self.device = require_gpu() if device is None else torch.device(device)
        self.cache = load_cache(dataset, self.path, cache_path or DEFAULT_OUTPUT/"cache"/f"oof_cache_{dataset}.pt")
        all_splits = load_splits(dataset, self.path, label_splits=labels)
        self.splits = all_splits
        for name, split in all_splits.items():
            cached = self.cache["splits"][name]
            if split.audit != self.cache["mask_audit"][name] or cached["ids"] != split.ids:
                raise ValueError(f"{name}: immutable light probe IDs or frame audit differ")
        files = ("model.py", "data.py", "trainer.py", "evaluation.py", "oof_probe.py", "runtime.py",
                 "stage15_model.py", "stage15_eval.py", "stage15_io.py", "stage15_run.py")
        self.sources = {
            "protocol":"stage15-visible-null-01-v1", "data_sha256":self.cache["data_sha256"],
            "probe_payload_sha256":self.cache["payload_sha256"], "probe_config_sha256":self.cache["config_sha256"],
            "base":json.loads(json.dumps(base_identity(self.backbone))),
            "source_sha256":{n:file_hash(PROJECT/"comor_v2"/n) for n in files},
        }
        self.collators = {}

    def make_model(self, recipe, seed, variant="G"):
        from transformers import Qwen2Model
        seed_all(seed)
        backbone = Qwen2Model.from_pretrained(self.backbone, torch_dtype=torch.bfloat16,
                                               local_files_only=True, attn_implementation="eager")
        backbone.to(self.device)
        return Stage15Model(backbone, self.spec.audio_dim, self.spec.vision_dim, variant=variant,
                            backbone_mode=recipe["mode"], head=recipe["head"],
                            checkpointing=True, fp32_qk=True)

    def loader(self, split, recipe, seed, *, indices=None, statistics=None, shuffle=False):
        from transformers import AutoTokenizer, Qwen2Config
        data = self.splits[split]
        if data.labels is None:
            raise ValueError(f"No label access for {split} in this context")
        if split != "train" and shuffle:
            raise ValueError("Only training batches may be shuffled")
        key = (split, recipe["max_text_tokens"])
        if key not in self.collators:
            tok = AutoTokenizer.from_pretrained(self.backbone, local_files_only=True, use_fast=True)
            bos = Qwen2Config.from_pretrained(self.backbone, local_files_only=True).bos_token_id
            self.collators[key] = TokenBatch15(tok, bos, {split:data}, self.dataset, key[1])
        # The 7B teacher never receives Stage 1 utility targets. Routing features use p(T/A/V) only.
        cached_rows = {"probabilities": self.cache["splits"][split]["probabilities"]}
        view = FeatureDataset(data, self.cache["statistics"] if statistics is None else statistics,
                              indices, cache_rows=cached_rows)
        loader = DataLoader(view, batch_size=recipe["microbatch"], shuffle=shuffle, num_workers=0,
                            collate_fn=self.collators[key], pin_memory=self.device.type=="cuda",
                            generator=torch.Generator().manual_seed(seed+73))
        return DeviceBatches(loader, self.device)


def train_base(model, train, valid, *, recipe, seed, dataset, scale, directory, identity, fixed_epochs=None):
    """A teacher stops after its locked pilot duration, retaining the pilot LR schedule."""
    directory = io.checked(directory)
    checkpoint = io.checked(directory/"best_valid_mae.pt")
    cfg = train_config(recipe)
    if fixed_epochs is not None and (valid is not None or not 1 <= fixed_epochs <= cfg.epochs):
        raise ValueError("A fixed epoch budget is only valid for a teacher within the pilot horizon")
    stop_epoch = cfg.epochs if fixed_epochs is None else fixed_epochs
    groups = parameter_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups)
    steps = math.ceil(len(train) / cfg.accumulation) * cfg.epochs
    if not steps:
        raise ValueError("Empty training fold")
    warmup = max(1, math.ceil(steps * cfg.warmup))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        portion = min(1., (step-warmup) / max(1, steps-warmup))
        return .5 * (1 + math.cos(math.pi*portion))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    params = [p for g in groups for p in g["params"]]
    best, best_epoch, history = math.inf, 0, []
    for epoch in range(1, stop_epoch+1):
        model.train()
        iterator = iter(train)
        gen = torch.Generator().manual_seed(seed+10000+epoch)
        loss_sum, seen = 0., 0
        while window := list(islice(iterator, cfg.accumulation)):
            count = sum(b["labels"].numel() for b in window)
            sign = sum(int((b["labels"]!=0).sum()) for b in window) if dataset=="mosi" else count
            optimizer.zero_grad(set_to_none=True)
            for b in window:
                action = sample_actions(len(b["id"]), gen) if model.variant=="G" else None
                out = model(b, gate_override=action)
                loss = task_loss15(out, b, dataset, scale, (count, sign))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite Stage 1.5 task loss")
                loss.backward()
                loss_sum += loss.detach().item() * count
            torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            seen += count
        entry = {"epoch":epoch, "train_loss":loss_sum/seen}
        if valid is not None:
            _, scores = natural_predictions(model, valid, dataset, scale)
            mae = scores["selection_mae"]
            entry["valid"] = scores
            if mae < best:
                best, best_epoch = mae, epoch
                save_checkpoint(model, checkpoint, identity=identity, epoch=epoch, valid_mae=best)
        history.append(entry)
        write_json(io.checked(directory/"history.json"), history)
        if valid is not None and epoch-best_epoch >= cfg.patience:
            break
    if valid is None:
        best, best_epoch = None, epoch
        save_checkpoint(model, checkpoint, identity=identity, epoch=epoch, valid_mae=None)
    restore_checkpoint(model, checkpoint, identity)
    model.eval()
    report = {"best_valid_mae":best, "best_epoch":best_epoch, "epochs_run":len(history),
              "selection":"fixed training epochs" if valid is None else "minimum unrounded valid MAE"}
    write_json(io.checked(directory/"training.json"), dict(report, identity=identity))
    return report


def restore_base(ctx, lock, seed, variant="G"):
    recipe = lock["recipe"]
    record = io.check_base(ctx.dataset, recipe, seed, variant)
    if record["recipe_key"] != lock["recipe_key"] or ctx.sources != lock["sources"]:
        raise ValueError("Base checkpoint does not match locked sources")
    model = ctx.make_model(recipe, seed, variant)
    path = io.base_dir(ctx.dataset, recipe, seed, variant)/"best_valid_mae.pt"
    restore_checkpoint(model, path, record["identity"])
    return model.eval(), record["checkpoint_sha256"]


def run_cell(dataset, recipe, seed, variant="G", *, backbone=DEFAULT_BACKBONE):
    directory = io.base_dir(dataset, recipe, seed, variant)
    if seed != 1111 or variant == "T":
        lock = io.locked_recipe(dataset)
        if recipe != lock["recipe"]:
            raise ValueError("Confirmation requires the exact locked pilot recipe")
    with io.claim(directory/"train.claim") as owner:
        if not owner:
            return "busy"
        if (directory/"complete.json").is_file():
            io.check_base(dataset, recipe, seed, variant)
            return "complete"
        ctx = Context(dataset, labels=("train", "valid"), backbone=backbone)
        key = io.recipe_key(dataset, recipe, ctx.sources)
        if (seed != 1111 or variant == "T") and key != lock["recipe_key"]:
            raise ValueError("Locked pilot inputs have changed")
        identity = {"recipe_key":key, "variant":variant, "seed":seed}
        model = ctx.make_model(recipe, seed, variant)
        valid = ctx.loader("valid", recipe, seed)
        training_file = directory/"training.json"
        if training_file.is_file():
            report = io.read(training_file)
            selected = restore_checkpoint(model, directory/"best_valid_mae.pt", identity)
            if report["identity"] != identity or selected != (report["best_epoch"],report["best_valid_mae"]):
                raise ValueError("Interrupted run has inconsistent checkpoint or validation selection")
        else:
            report = train_base(model, ctx.loader("train", recipe, seed, shuffle=True), valid,
                                recipe=recipe, seed=seed, dataset=dataset, scale=ctx.spec.scale,
                                directory=directory, identity=identity)
        valid_report = export_base(model, valid, dataset, ctx.spec.scale, directory/"valid")
        if abs(valid_report["natural"]["selection_mae"] - report["best_valid_mae"]) > 1e-6:
            raise ValueError("Reloaded validation predictions differ from the selected checkpoint")
        record = {"dataset":dataset, "variant":variant, "seed":seed, "recipe":recipe,
                  "recipe_key":key, "sources":ctx.sources, "identity":identity,
                  "best_valid_mae":report["best_valid_mae"], "best_epoch":report["best_epoch"],
                  "reloaded_valid_mae":valid_report["natural"]["selection_mae"],
                  "checkpoint_sha256":file_hash(directory/"best_valid_mae.pt")}
        if variant == "G":
            record["reference_sha256"] = file_hash(directory/"valid"/"g_reference.csv")
        write_json(io.checked(directory/"complete.json"), record)
        return "trained"


def unlock_base(dataset, seed, variant="G", *, backbone=DEFAULT_BACKBONE):
    lock = io.require_confirmed(dataset)
    recipe = lock["recipe"]
    directory = io.base_dir(dataset, recipe, seed, variant)
    record = io.check_base(dataset, recipe, seed, variant)
    if record["recipe_key"] != lock["recipe_key"]:
        raise ValueError("Requested final checkpoint differs from locked recipe")
    with io.claim(directory/"test.claim") as owner:
        if not owner:
            return "busy"
        marker = directory/"test"/"complete.json"
        if marker.exists():
            if io.read(marker)["checkpoint_sha256"] != record["checkpoint_sha256"]:
                raise ValueError("Final test checkpoint mismatch")
            return "complete"
        ctx = Context(dataset, labels=("test",), backbone=backbone)
        model, digest = restore_base(ctx, lock, seed, variant)
        export_base(model, ctx.loader("test",recipe,seed), dataset,ctx.spec.scale,directory/"test")
        release = {"checkpoint_sha256":digest,"recipe_key":lock["recipe_key"]}
        if variant == "G":
            release["reference_sha256"] = file_hash(directory/"test"/"g_reference.csv")
        write_json(io.checked(marker), release)
        return "evaluated"
