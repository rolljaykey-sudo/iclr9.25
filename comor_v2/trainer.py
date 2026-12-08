"""Validation-selected training, parameter-only checkpoints and reproducible input streams."""
from dataclasses import asdict, dataclass
from itertools import islice
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .runtime import atomic_target, write_json


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    patience: int = 5
    microbatch: int = 4
    accumulation: int = 8
    max_text_tokens: int = 128
    main_lr: float = 3e-4
    lora_lr: float = 5e-5
    null_lr: float = 3e-5
    warmup: float = .06
    gradient_clip: float = 1.0

    def __post_init__(self):
        if not 1 <= self.epochs <= 20 or not 1 <= self.patience <= 5:
            raise ValueError("Stage 1 allows 1–20 epochs and 1–5 epochs of patience")
        if min(self.microbatch, self.accumulation, self.max_text_tokens) < 1:
            raise ValueError("Batch size, accumulation and token limit must be positive")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parameter_groups(model, cfg):
    groups = {"lora": [], "main": [], "null": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith((".lora_A", ".lora_B")):
            group = "lora"
        elif name == "null_anchors":
            group = "null"
        elif name.startswith("backbone."):
            raise ValueError(f"Unexpected trainable backbone weight {name}")
        else:
            group = "main"
        groups[group].append(param)
    specs = {"lora": (cfg.lora_lr, .01), "main": (cfg.main_lr, .01), "null": (cfg.null_lr, 0.)}
    return [{"name": k, "params": v, "lr": specs[k][0], "weight_decay": specs[k][1]}
            for k, v in groups.items() if v]


def save_checkpoint(model, path, *, identity, epoch, valid_mae):
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    with atomic_target(path) as temp:
        torch.save({"format": 1, "identity": identity, "epoch": epoch,
                    "valid_mae": valid_mae, "state": state}, temp)


def restore_checkpoint(model, path, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != 1 or saved["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if saved["state"].keys() != parameters.keys():
        raise ValueError("Trainable checkpoint keys do not match the model")
    for name, parameter in parameters.items():
        value = saved["state"][name]
        if value.shape != parameter.shape or value.dtype != parameter.dtype:
            raise ValueError(f"Incompatible checkpoint tensor {name}")
    with torch.no_grad():
        for key, value in saved["state"].items():
            parameters[key].copy_(value)
    return saved["epoch"], saved["valid_mae"]


def sample_presence(presence, rng):
    # CPU stream isolated from shuffling, model initialization and dropout.
    draws = torch.rand(presence.shape[0], generator=rng)
    keep = torch.stack((draws < .8, (draws < .7) | ((draws >= .8) & (draws < .9))), dim=1)
    return presence.bool() & keep.to(presence.device)


def denominators(batches, masks, dataset, variant):
    n = sum(b["labels"].numel() for b in batches)
    n_sign = sum(int((b["labels"] != 0).sum()) for b in batches) if dataset == "mosi" else n
    weight = (sum((b["utility_weight"] * m).sum() for b, m in zip(batches, masks))
              if variant != "T" else 0.)
    return n, max(1, n_sign), weight


def task_loss(output, batch, mask, dataset, scale, variant, totals):
    n, n_sign, weight = totals
    y = batch["labels"].reshape(-1).float()
    z = output["z_hat"].float()
    loss = F.huber_loss(z, y / scale, reduction="sum", delta=.1) / n
    sign = (y > 0).float()
    valid = (y != 0) if dataset == "mosi" else torch.ones_like(y, dtype=torch.bool)
    for logits, coeff in [(output["polarity"].float(), .15), (z / .1, .05)]:
        values = F.binary_cross_entropy_with_logits(logits, sign, reduction="none")
        loss = loss + coeff * (values * valid).sum() / n_sign
    if variant != "T":
        # Use finite unmasked logits for absent slots, even if a model emits -inf there.
        logits = torch.where(mask, output["gate_logits"].float(), 0.)
        values = F.binary_cross_entropy_with_logits(logits, batch["utility_target"].float(), reduction="none")
        loss = loss + .10 * (values * batch["utility_weight"] * mask).sum() / (weight + 1e-8)
    return loss


def fit(model, train, valid, *, dataset, scale, cfg, seed, directory, identity):
    from .evaluation import validate
    directory = Path(directory)
    checkpoint = directory / "best_valid_mae.pt"
    groups = parameter_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups)
    steps = math.ceil(len(train) / cfg.accumulation) * cfg.epochs
    warmup = max(1, math.ceil(cfg.warmup * steps))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return .5 * (1 + math.cos(math.pi * min(1., progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    trainable = [p for group in groups for p in group["params"]]
    best, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        subset_rng = torch.Generator().manual_seed(seed + 10000 + epoch)
        batches = iter(train)
        loss_sum, count = 0., 0
        while window := list(islice(batches, cfg.accumulation)):
            masks = [sample_presence(b["presence"], subset_rng) if model.variant != "T"
                     else torch.zeros_like(b["presence"], dtype=torch.bool) for b in window]
            totals = denominators(window, masks, dataset, model.variant)
            optimizer.zero_grad(set_to_none=True)
            window_loss = 0.
            for batch, mask in zip(window, masks):
                loss = task_loss(model(batch, presence=mask), batch, mask, dataset, scale,
                                 model.variant, totals)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
                loss.backward()
                window_loss += float(loss.detach())
            nn.utils.clip_grad_norm_(trainable, cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            count += totals[0]
            loss_sum += window_loss * totals[0]
        if not count:
            raise ValueError("Empty training split")
        scores = validate(model, valid, dataset, scale)
        mae = scores["selection_mae"]
        if not math.isfinite(mae):
            raise FloatingPointError("Nonfinite validation MAE")
        if mae < best:
            best, best_epoch = mae, epoch
            save_checkpoint(model, checkpoint, identity=identity, epoch=epoch, valid_mae=mae)
        history.append({"epoch": epoch, "train_loss": loss_sum / count, "valid": scores})
        write_json(directory / "history.json", history)
        print(f"epoch={epoch} valid_mae={mae:.7f} best_epoch={best_epoch}", flush=True)
        if epoch - best_epoch >= cfg.patience:
            break
    restore_checkpoint(model, checkpoint, identity)
    report = {"best_epoch": best_epoch, "best_valid_mae": best, "epochs_run": len(history),
              "selection": "minimum unrounded validation MAE (earliest tie)", "config": asdict(cfg)}
    write_json(directory / "training.json", report)
    return report


class TokenBatch:
    """Tokenize each utterance once and append the native EOS token as READ."""
    def __init__(self, tokenizer, bos_id, splits, dataset, max_tokens):
        from .data import collate_batch
        self.base_collate = collate_batch
        self.bos = int(bos_id)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.bos
        prompt = ("\nEstimate the speaker's sentiment intensity. Sentiment:"
                  if dataset == "mosi" else "\n判断说话者的情感强度。情感分数：")
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids or tokenizer.eos_token_id is None:
            raise ValueError("A nonempty prompt and native EOS readout token are required")
        self.prompt = torch.tensor([*prompt_ids, tokenizer.eos_token_id], dtype=torch.long)
        texts = sorted({str(text) for split in splits.values() for text in split.raw_text})
        self.tokens = {}
        for start in range(0, len(texts), 256):
            chunk = texts[start:start+256]
            rows = tokenizer(chunk, add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
            self.tokens.update(zip(chunk, (torch.tensor(row, dtype=torch.long) for row in rows)))

    def __call__(self, rows):
        batch = self.base_collate(rows)
        tokens = [self.tokens[str(t)] for t in batch["raw_text"]]
        batch["token_ids"] = nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=self.pad)
        lengths = torch.tensor([x.numel() for x in tokens])
        batch["token_mask"] = torch.arange(batch["token_ids"].shape[1])[None, :] < lengths[:, None]
        batch["bos_id"], batch["prompt_ids"] = self.bos, self.prompt
        return batch


class DeviceBatches:
    def __init__(self, loader, device):
        self.loader, self.device = loader, device

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            yield {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}


def build_loaders(splits, cache, tokenizer, bos, dataset, cfg, device, seed):
    from .data import make_dataset
    collate = TokenBatch(tokenizer, bos, splits, dataset, cfg.max_text_tokens)
    datasets = {k: make_dataset(splits, cache, k) for k in ("train", "valid", "test")}

    def create(split, shuffle=False):
        loader = DataLoader(datasets[split], batch_size=cfg.microbatch, shuffle=shuffle,
                            collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(seed + (73 if shuffle else 74)))
        return DeviceBatches(loader, device)

    return create("train", True), {k: create(k) for k in datasets}
