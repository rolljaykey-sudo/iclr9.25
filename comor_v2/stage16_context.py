"""Use the archived model and collator with exactly one official split per Stage 1.6 task."""
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from . import stage16_io as io
from .data import MODALITIES, SPECS, Split, _native_labels, _strings, clean_span
from .oof_probe import load_cache
from .pipeline import require_gpu
from .runtime import DEFAULT_BACKBONE, DEFAULT_OUTPUT, PROJECT, base_identity, file_hash
from .stage15_io import locked_recipe
from .stage15_run import Context as ArchivedContext


def _read_partition(dataset, split, path):
    # The trusted pickle stores all partitions in one object; only index the requested one.
    with Path(path).open("rb") as stream:
        part = pickle.load(stream)[split]
    spec = SPECS[dataset]
    ids = _strings(part["id"])
    raw_text = _strings(part["raw_text"])
    text = np.asarray(part["text"], dtype=np.float32)
    mask = np.asarray(part["text_bert"][:,1,:], dtype=bool)
    n = len(ids)
    if (not n or n != len(set(ids)) or len(raw_text) != n or len(text) != n
            or text.shape != (*mask.shape,768) or not mask.any(axis=1).all()):
        raise ValueError(f"Invalid text arrays on {split}")
    quality = np.zeros((n,2), dtype=np.float32)
    sequences, audits = {}, {}
    for m,name in enumerate(MODALITIES):
        frames = part[name]
        lengths = np.asarray(part[name+"_lengths"]).reshape(-1)
        if len(frames)!=n or len(lengths)!=n or frames.shape[-1]!=getattr(spec,name+"_dim"):
            raise ValueError(f"Invalid {name} on {split}")
        sequences[name], audits[name] = [], {}
        for i,(seq,length) in enumerate(zip(frames,lengths,strict=True)):
            x,quality[i,m],counts = clean_span(seq,length,clean_visual_outliers=dataset=="sims" and name=="vision")
            sequences[name].append(x)
            for key,value in counts.items():
                audits[name][key] = audits[name].get(key,0) + value
    return Split(ids,raw_text,text,mask,sequences,quality,_native_labels(part,n,spec.scale,split),audits)


class Context(ArchivedContext):
    """Inherit the exact Stage 1.5 model, tokenizer, batching and 4D mask path."""
    def __init__(self,dataset,labels=("train",),backbone=DEFAULT_BACKBONE,device=None,
                 *,data=None,cache_path=None,release_root=None,unlock_test=False):
        if tuple(labels) not in (("train",),("valid",),("test",)):
            raise ValueError("A Stage 1.6 task must request a single split")
        split, = labels
        if split=="test":
            io.require_release(release_root,dataset,unlock_test)
        self.dataset = dataset
        self.spec = SPECS[dataset]
        self.path = Path(data or self.spec.path)
        self.backbone = Path(backbone)
        self.device = require_gpu() if device is None else torch.device(device)
        self.cache = load_cache(dataset,self.path,cache_path or DEFAULT_OUTPUT/"cache"/f"oof_cache_{dataset}.pt")
        expected = locked_recipe(dataset)["sources"]
        self.sources = {
            "protocol":"stage15-visible-null-01-v1", "data_sha256":self.cache["data_sha256"],
            "probe_payload_sha256":self.cache["payload_sha256"],
            "probe_config_sha256":self.cache["config_sha256"],
            "base":json.loads(json.dumps(base_identity(self.backbone))),
            "source_sha256":{name:file_hash(PROJECT/"comor_v2"/name) for name in expected["source_sha256"]},
        }
        if self.sources != expected:
            raise ValueError("Model, data or probe differ from the locked Stage 1.5 sources")
        part = _read_partition(dataset,split,self.path)
        rows = self.cache["splits"][split]
        if list(rows["ids"])!=part.ids or self.cache["mask_audit"][split]!=part.audit:
            raise ValueError(f"{split}: immutable probe ID order or frame audit differs")
        self.cache["splits"] = {split:rows}
        self.cache["mask_audit"] = {split:part.audit}
        self.splits = {split:part}
        self.collators = {}
