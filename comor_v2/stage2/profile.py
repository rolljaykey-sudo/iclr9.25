"""End-to-end deployment cost on fixed validation IDs with live required probe heads."""
from collections import defaultdict
from copy import copy, deepcopy
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import bounded_windows
from ..stage16_profile import timed
from .data import Prepared, PreparedDataset, collate_batch
from .experts import CONFIG, Predictor, host_memory, measure_reader, on_device, require_device
from .probe import load_deploy
from .protocol import DATASETS, SEEDS, write_json
from .readout import method_keys, predict


def text_peer(source):
    """Independent text adapter/readout on the exact same immutable Qwen tensor storage."""
    if source.variant != "G":
        raise ValueError("A deployed multimodal source is required")
    memo = {id(p): p for p in source.backbone.parameters() if not p.requires_grad}
    memo.update({id(b): b for b in source.backbone.buffers()})
    multimodal = ("audio_encoder", "vision_encoder", "null_anchors", "global_logits", "embedding_rms")
    memo.update({id(getattr(source, k)): getattr(source, k) for k in multimodal})
    peer = deepcopy(source, memo)
    for key in multimodal:
        delattr(peer, key)
    peer.variant = "T"
    return peer.eval()


def probe_modalities(family, name):
    if name in ("P_pred", "P_cap", "C_pred"):
        return ("text", "audio", "vision")
    if name == "E_score":
        return ("text", "vision") if family == "single_7b" else ("text",)
    if name in ("G_cal", "U_four"):
        return ("vision",)
    return ()


class LiveProbe(nn.Module):
    """Keep and run only deployed ordinal encoders. References and fusion are training-only."""
    def __init__(self, model, modalities):
        super().__init__()
        self.modalities = modalities
        if "text" in modalities:
            self.text_projection, self.text_pool = model.text_projection, model.text_pool
        for name in modalities:
            if name != "text":
                setattr(self, name, getattr(model, name))
        self.heads = nn.ModuleDict({m: model.heads[i] for i, m in enumerate(("text", "audio", "vision"))
                                    if m in modalities})

    def forward(self, batch):
        prob = np.full((len(batch["presence"]), 3, 7), np.nan, dtype=np.float32)
        for name in self.modalities:
            if name == "text":
                state = self.text_pool(self.text_projection(batch["text"]), batch["text_mask"])
            else:
                state = getattr(self, name)(batch[name], batch[name + "_lengths"])
            index = ("text", "audio", "vision").index(name)
            prob[:, index] = self.heads[name](state).softmax(-1).float().cpu().numpy()
        return prob


def _probe_batch(part, stats, modalities, n):
    rows = []
    for i in range(n):
        row = {"quality": torch.tensor(part.quality[i]), "presence": torch.tensor(
            [bool(part.sequences[k].index[i, 2]) for k in ("audio", "vision")])}
        for name in modalities:
            if name == "text":
                row["text"] = torch.tensor(part.text[i])
                row["text_mask"] = torch.ones(len(row["text"]), dtype=torch.bool)
            else:
                x = part.sequences[name][i]
                mean, std = (np.asarray(stats[name][s]) for s in ("mean", "std"))
                x = bounded_windows(np.clip((x - mean) / std, -10., 10.), 96)
                row[name] = torch.from_numpy(x)
                row[name + "_lengths"] = torch.tensor(len(x))
        rows.append(row)
    return collate_batch(rows)


def _expert_batch(primary, rows, n):
    # Encode real transcripts on each request; reuse just the fixed wrapper and prompt encodings.
    data = [rows[i] for i in range(n)]
    texts = [x["raw_text"] for x in data]
    ids = primary.inputs.tokenizer(texts, add_special_tokens=False, truncation=True,
                                   max_length=CONFIG.max_text_tokens)["input_ids"]
    collate = copy(primary.inputs.tokenize)
    collate.tokens = {t: torch.tensor(seq, dtype=torch.long) for t, seq in zip(texts, ids, strict=True)}
    batch = collate(data)
    if primary.model.variant == "T":
        batch["presence"] = torch.zeros(n, 2, dtype=torch.bool)
    return on_device(batch, primary.device)


def _measure(predictors, fits, keys, probedata, cpu_probe, stats):
    primary = predictors[0]
    ds_rows = PreparedDataset(primary.inputs.source, primary.stats, labels=False)
    if any(p.ids != primary.ids for p in predictors) or primary.ids != probedata.ids:
        raise ValueError("Profiling inputs differ in row order")
    device = primary.device
    methods = {}
    records = []
    for p in predictors:
        adapters = [v for k, v in p.model.named_parameters() if k.endswith((".lora_A", ".lora_B"))]
        if len(adapters) != 4 * len(p.model.backbone.layers):
            raise ValueError("Incomplete set of all-layer Q/V LoRA projections")
        records.append({"role": p.model.variant, "lora_parameters": sum(v.numel() for v in adapters),
                        "lora_bytes": sum(v.numel() * v.element_size() for v in adapters),
                        "expert_trainable_bytes": sum(v.numel() * v.element_size()
                                                      for v in p.model.parameters() if v.requires_grad)})
    for key in keys:
        family, _, name = key.split("/")
        modalities = probe_modalities(family, name)
        probe = LiveProbe(deepcopy(cpu_probe), modalities).to(device).eval() if modalities else None
        methods[key] = {}
        for size in (1, 4):
            def deployment():
                batch = _expert_batch(primary, ds_rows, size)
                table = {}
                for expert in predictors:
                    b = batch
                    if expert.model.variant == "T" and primary.model.variant == "G":
                        b = {k: batch[k] for k in ("token_ids", "token_mask", "bos_id", "prompt_ids")}
                        b["presence"] = torch.zeros(size, 2, device=device, dtype=torch.bool)
                    col = "T1" if expert.model.variant == "T" else "G"
                    table[col] = expert.model(b)["z_hat"].reshape(-1).float().cpu().numpy()
                if probe is not None:
                    raw = _probe_batch(probedata, stats, modalities, size)
                    table.update(presence=raw["presence"].numpy(), quality=raw["quality"].numpy(),
                                 probabilities=probe(on_device(raw, device)))
                return predict(fits[key], table)[0]

            # Inspect the actual inputs to each decoder once, then time without hook overhead.
            calls = []

            def record(module, args, kwargs):
                b, seq = kwargs["inputs_embeds"].shape[:2]
                mask = kwargs["attention_mask"]
                calls.append({"batch_size": b, "padded_tokens": b * seq,
                              "attended_tokens": int((mask == 0).any(dim=1).any(dim=1).sum())})

            handles = [p.model.backbone.register_forward_pre_hook(record, with_kwargs=True) for p in predictors]
            try:
                with torch.inference_mode():
                    scores = deployment()
                if len(calls) != len(predictors) or scores.shape != (size,) or not np.isfinite(scores).all():
                    raise ValueError("Invalid profiled forward stream count or scores")
            finally:
                for hook in handles:
                    hook.remove()
            torch.cuda.empty_cache()
            cost = timed(deployment, device, warmup=10, repeats=50)
            cost.update(ids=primary.ids[:size], examples_per_second=1000 * size / cost["mean_ms"],
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device), tokens_per_stream=calls,
                        forwards_per_batch=len(calls), base_copies=1, lora_sets=len(records),
                        expert_streams=records, live_probe_modalities=modalities,
                        probe_parameter_bytes=sum(p.numel() * p.element_size() for p in probe.parameters())
                        if probe is not None else 0)
            methods[key][str(size)] = cost
        del probe
    return methods


def _training_cost(root, ds):
    totals = {}
    for role in ("T", "G"):
        directory = Path(root) / ds
        fold = [json.loads((directory / "oof" / role / str(i) / "run.json").read_text())["training_gpu_hours"]
                for i in range(3)]
        deploy = [json.loads((directory / "deploy" / role / str(s) / "run.json").read_text())["training_gpu_hours"]
                  for s in SEEDS]
        totals[role] = {"oof_gpu_hours": fold, "deploy_gpu_hours": dict(zip(map(str, SEEDS), deploy)),
                        "total_gpu_hours": sum(fold) + sum(deploy)}
    probe = json.loads((Path(root) / ds / "probe" / "manifest.json").read_text())
    totals["probe_gpu_hours"] = probe["training_gpu_hours"]
    return totals


def profile_task(root, ds, out):
    root = Path(root)
    device = require_device()
    reader = measure_reader(root, ds, "valid")
    fits = json.loads((root / ds / "fits" / "fits.json").read_text())["fits"]
    groups = defaultdict(list)
    for key in method_keys(ds):
        family, _, name = key.split("/")
        roles = ("G", "T") if family == "dual_7b" else (("T",) if name == "T" else ("G",))
        groups[roles].append(key)
    cpu_probe, stats, _ = load_deploy(root / ds / "probe", DATASETS[ds], torch.device("cpu"))
    probe_data = Prepared(root / ds / "prepare", "valid", "probe")
    results = {}
    for roles, keys in groups.items():
        gc.collect()
        torch.cuda.empty_cache()
        experts = [Predictor(root, ds, roles[0], SEEDS[0], "valid")]
        if len(roles) == 2:
            peer = text_peer(experts[0].model)
            experts.append(Predictor(root, ds, "T", SEEDS[0], "valid", model=peer))
            del peer
        results.update(_measure(experts, fits, keys, probe_data, cpu_probe, stats))
        del experts
    write_json(Path(out) / "profile.json", {
        "dataset": ds, "split": "valid", "seed": SEEDS[0], "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device), "device_bytes": torch.cuda.get_device_properties(device).total_memory,
        "scope": "Prepared transcripts/stream features through tokenization, live encoders and host readout",
        "online_bert_representation_extraction": {"measured": False, "reason": "Archive supplies pre-extracted features"},
        "data_reader_rss": reader, **host_memory(),
        "training_cost_scope": "Synchronized wall time on one GPU for each fit, including inner selection and checkpoint I/O",
        "training_cost": _training_cost(root, ds), "methods": results})
