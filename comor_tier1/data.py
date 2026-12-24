"""Official splits. Normalize each sensor from train frames only, in bounded chunks."""
from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

BASE = Path("/gpfs/work/cpt/jiachenhou23")
BACKBONE = BASE / "models/THUDM/chatglm3-6b-base"
DATA = BASE / "datasets/MSA/data"
SENSORS = ("audio", "vision")


@dataclass(frozen=True)
class Spec:
    path: Path
    scale: float
    lang: str
    target: float


SPECS = {
    "mosi": Spec(DATA / "CMU-MOSI/Processed/unaligned_50.pkl", 3., "en", .581),
    "sims": Spec(BASE / "MSE-Router/derived_data/CH-SIMS/unaligned_39_router_fp16_safe.pkl", 1., "cn", .349),
    "mosei": Spec(DATA / "CMU-MOSEI/Processed/unaligned_50.pkl", 3., "en", .493),
    "simsv2": Spec(DATA / "SIMS_V2/ch-simsv2s.pkl", 1., "cn", .271),
}


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def repair(x, lengths):
    x = np.asarray(x, dtype=np.float32)
    if not x.flags.writeable:
        x = x.copy()
    n, t, _ = x.shape
    lengths = np.asarray(lengths).reshape(n)
    mask = np.empty((n, t), dtype=bool)
    for start in range(0, n, 64):
        sl = slice(start, start + 64)
        a = x[sl]
        a[~np.isfinite(a)] = 0.
        last = (np.any(a != 0, axis=-1) * np.arange(1, t + 1)).max(axis=1)
        effective = np.maximum(np.nan_to_num(lengths[sl]), last).clip(1, t).astype(int)
        mask[sl] = np.arange(t) < effective[:, None]
    return x, mask


def fit_stats(x, mask):
    # Parallel variance update avoids cancellation on nearly constant channels.
    n, mean, m2 = 0, 0., 0.
    for start in range(0, len(x), 64):
        sl = slice(start, start + 64)
        a = x[sl][mask[sl]].astype(np.float64)
        delta = a.mean(axis=0) - mean
        total = n + len(a)
        mean = mean + delta * len(a) / total
        m2 = m2 + len(a) * a.var(axis=0) + delta**2 * n * len(a) / total
        n = total
    return {"mean": mean, "std": np.sqrt(m2 / n).clip(min=1e-6)}


def standardize(x, mask, stats):
    for start in range(0, len(x), 64):
        sl = slice(start, start + 64)
        a = x[sl]
        a[:] = np.clip((a - stats["mean"]) / stats["std"], -5, 5)
        a[~mask[sl]] = 0
    return x


class Clips(Dataset):
    def __init__(self, raw, tokenizer, stats, fit=False):
        self.ids = [decode(i) for i in raw["id"]]
        self.labels = torch.as_tensor(np.asarray(raw["regression_labels"], dtype=np.float32).reshape(-1))
        if not torch.isfinite(self.labels).all():
            raise ValueError("Non-finite sentiment labels")
        self.text = [torch.tensor(encode(tokenizer, decode(t))[:512], dtype=torch.long)
                     for t in raw["raw_text"]]
        self.sensors = {}
        for name in SENSORS:
            x, mask = repair(raw[name], raw[name + "_lengths"])
            if fit:
                stats[name] = fit_stats(x, mask)
            self.sensors[name] = torch.from_numpy(standardize(x, mask, stats[name]))
            self.sensors[name + "_mask"] = torch.from_numpy(mask)
        if any(len(v) != len(self) for v in (self.text, self.labels, *self.sensors.values())):
            raise ValueError("Unaligned sample counts")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return dict(ids=self.ids[i], labels=self.labels[i], text_ids=self.text[i],
                    **{k: v[i] for k, v in self.sensors.items()})


class Corpus:
    def __init__(self, path, tokenizer, stats=None):
        with open(path, "rb") as f:
            splits = pickle.load(f)
        keys = ("id", "raw_text", "regression_labels", "audio", "audio_lengths", "vision", "vision_lengths")
        self.raw = {s: {k: splits[s][k] for k in keys} for s in ("train", "valid", "test")}
        del splits
        self.tokenizer = tokenizer
        self.stats = {} if stats is None else stats
        self.train = Clips(self.raw.pop("train"), tokenizer, self.stats, fit=stats is None)
        self.dims = [self.train.sensors[k].size(-1) for k in SENSORS]
        self.loaded = {"train": self.train}

    def split(self, name):
        if name not in self.loaded:
            self.loaded[name] = Clips(self.raw.pop(name), self.tokenizer, self.stats)
        return self.loaded[name]


def collate(rows):
    b = len(rows)
    lengths = torch.tensor([len(r["text_ids"]) for r in rows])
    width = int(lengths.max())
    mask = torch.arange(width) >= width - lengths[:, None]
    ids = torch.zeros(b, width, dtype=torch.long)
    ids[mask] = torch.cat([r["text_ids"] for r in rows])
    batch = dict(ids=[r["ids"] for r in rows], labels=torch.stack([r["labels"] for r in rows]),
                 text_ids=ids, text_mask=mask)
    for name in SENSORS:
        key = name + "_mask"
        valid = torch.stack([r[key] for r in rows])
        end = int(valid.sum(1).max())
        batch[key] = valid[:, :end]
        batch[name] = torch.stack([r[name][:end] for r in rows])
    return batch


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def embedding_rms(embedding, train):
    tokens = torch.cat(train.text)
    if not len(tokens):
        raise ValueError("No train text tokens")
    total = torch.zeros((), dtype=torch.float64, device=embedding.weight.device)
    for chunk in tokens.split(2048):
        vectors = embedding(chunk.to(total.device)).float()
        total += vectors.square().sum()
    return (total / (len(tokens) * embedding.weight.shape[1])).sqrt().item()
