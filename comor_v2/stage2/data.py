"""Lazy Stage 2 dataset views, per-fit normalization and source-video partitions."""
from collections import OrderedDict
import json
import os
import operator
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from ..data import MODALITIES, bounded_windows, fit_statistics
from ..oof_probe import grouped_folds
from .prepare import CACHE_SCHEMA, SHARD_BYTES

OPEN_SHARDS = 64


class Ragged:
    """Map only the small index and read individual frames through cached shard handles."""
    def __init__(self, directory, dim, n):
        self.directory = directory
        self.dim = dim
        self.index = np.load(directory / "index.npy", mmap_mode="r", allow_pickle=False)
        if self.index.shape != (n, 3) or self.index.dtype != np.int64:
            raise ValueError(f"Invalid ragged index at {directory}")
        self.handles = OrderedDict()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        shard, start, length = map(int, self.index[operator.index(i)])
        if (shard, start, length) == (-1, 0, 0):
            return np.empty((0, self.dim), dtype=np.float32)
        size = length * self.dim * 4
        if min(shard, start) < 0 or not 0 < size <= SHARD_BYTES:
            raise ValueError("Invalid ragged shard offset or length")
        if shard not in self.handles:
            if len(self.handles) >= OPEN_SHARDS:
                self.handles.popitem(last=False)[1].close()
            path = self.directory / f"{shard:04d}.f32"
            self.handles[shard] = path.open("rb", buffering=0)
        else:
            self.handles.move_to_end(shard)
        frame_bytes = os.pread(self.handles[shard].fileno(), size, start * self.dim * 4)
        if len(frame_bytes) != size:
            raise ValueError("Ragged row exceeds stored shard")
        return np.frombuffer(frame_bytes, dtype="<f4").reshape(length, self.dim)

    def __del__(self):
        for handle in getattr(self, "handles", {}).values():
            handle.close()



class Prepared:
    def __init__(self, directory, split, view):
        if split not in ("train", "valid", "test") or view not in ("T", "G", "probe"):
            raise ValueError("Unknown Stage 2 split or view")
        self.directory = Path(directory)
        self.split, self.view = split, view
        self.part = self.directory / split
        info = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if info.get("schema") != CACHE_SCHEMA:
            raise ValueError("Unknown Stage 2 prepared cache schema")
        self.ids = json.loads((self.part / "ids.json").read_text(encoding="utf-8"))
        if view != "probe":
            self.raw_text = json.loads((self.part / "transcripts.json").read_text(encoding="utf-8"))
            if len(self.raw_text) != len(self.ids):
                raise ValueError(f"Prepared transcript count differs on {split}")
        n = len(self.ids)
        if n != info["splits"][split]["rows"] or n != len(set(self.ids)):
            raise ValueError(f"Prepared row identity or count differs on {split}")
        self._labels = None
        if view in ("G", "probe"):
            self.quality = np.load(self.part / "quality.npy", mmap_mode="r", allow_pickle=False)
            if self.quality.shape != (n, 2):
                raise ValueError("Invalid prepared A/V quality")
            self.sequences = {m: Ragged(self.part / m, info[m + "_dim"], n) for m in MODALITIES}
        if view == "probe":
            self.text = Ragged(self.part / "text", 768, n)

    @property
    def labels(self):
        if self.split == "test":
            return None
        if self._labels is None:
            self._labels = np.load(self.part / "M.npy", mmap_mode="r", allow_pickle=False)
            if self._labels.shape != (len(self.ids),):
                raise ValueError("Invalid prepared M vector")
        return self._labels


class PreparedDataset(Dataset):
    def __init__(self, prepared, statistics=None, indices=None, *, labels=True):
        self.prepared = prepared
        self.indices = range(len(prepared.ids)) if indices is None else list(indices)
        self.labels = labels
        if labels and prepared.labels is None:
            raise ValueError("Test features have no prepared labels")
        self.statistics = {}
        if prepared.view != "T":
            if statistics is None:
                raise ValueError("A/V views require fit-role normalization")
            for m in MODALITIES:
                self.statistics[m] = (np.asarray(statistics[m]["mean"]), np.asarray(statistics[m]["std"]))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i, split = self.indices[k], self.prepared
        row = {"id": split.ids[i]}
        if split.view != "probe":
            row["raw_text"] = split.raw_text[i]
        if self.labels:
            row["labels"] = torch.tensor(split.labels[i], dtype=torch.float32)
        if split.view == "T":
            return row
        row["quality"] = torch.tensor(split.quality[i])
        if split.view == "probe":
            row["text"] = torch.tensor(split.text[i])
            row["text_mask"] = torch.ones(len(row["text"]), dtype=torch.bool)
        present = []
        for m in MODALITIES:
            x = split.sequences[m][i]
            mean, std = self.statistics[m]
            x = np.clip((x - mean) / std, -10., 10.)
            if split.view == "probe":
                x = bounded_windows(x, 96)
            row[m] = torch.from_numpy(x)
            row[m + "_lengths"] = torch.tensor(len(x), dtype=torch.long)
            present.append(bool(len(x)))
        row["presence"] = torch.tensor(present, dtype=torch.bool)
        return row


def collate_batch(rows):
    batch = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key in ("id", "raw_text"):
            batch[key] = values
        elif key in (*MODALITIES, "text", "text_mask"):
            padded = pad_sequence(values, batch_first=True)
            if key in MODALITIES and not padded.shape[1]:
                padded = padded.new_zeros((len(values), 1, padded.shape[-1]))
            batch[key] = padded
        else:
            batch[key] = torch.stack(values)
    return batch


def grouped_plan(ids):
    """Outer group-balanced 3-fold and a fixed 10% inner source-video holdout per fold."""
    assignment = grouped_folds(ids, seed=2026, folds=3)
    groups = np.array([sid.split("$_$", 1)[0] for sid in ids])
    roles = []
    for k in range(3):
        refit = np.flatnonzero(assignment != k)
        outer_held = np.flatnonzero(assignment == k)
        sources = sorted(set(groups[refit]))
        ordered = np.random.default_rng(3026 + k).permutation(sources)
        size = max(1, int(round(0.1 * len(sources))))
        stop = np.isin(groups[refit], ordered[:size])
        if stop.all():
            raise ValueError("Inner fit requires at least one source after early-stop split")
        roles.append({"fit": refit[~stop], "early_stop": refit[stop], "refit": refit,
                      "outer_held": outer_held})
    return roles
