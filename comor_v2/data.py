"""Stage 1 data views. Only the multimodal regression label is exposed."""
from __future__ import annotations
import onepass_paths as paths

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = paths.DATA
MODALITIES = ("audio", "vision")


@dataclass(frozen=True)
class DatasetSpec:
    path: Path
    scale: float
    audio_dim: int
    vision_dim: int


SPECS = {
    "mosi": DatasetSpec(DATA_ROOT / "CMU-MOSI/Processed/unaligned_50.pkl", 3., 5, 20),
    "sims": DatasetSpec(DATA_ROOT / "CH-SIMS/Processed/unaligned_39.pkl", 1., 33, 709),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Split:
    ids: list[str]
    raw_text: list[str]
    text: np.ndarray
    text_mask: np.ndarray
    sequences: dict[str, list[np.ndarray]]
    quality: np.ndarray
    labels: np.ndarray | None
    audit: dict


def clean_span(raw, stored_length, clean_visual_outliers=False):
    """Return cleaned observation, pre-cleaning quality, and audit counts.

    Empty arrays encode true absence. Interior silent frames keep their time index.
    The final finite nonzero element is located before any replacement.
    """
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("Expected frames × features")
    stored = int(np.clip(stored_length, 0, len(x)))
    finite = np.isfinite(x)
    nonzero = np.any(finite & (x != 0), axis=1)
    locations = np.flatnonzero(nonzero)
    end = max(stored, int(locations[-1]) + 1 if len(locations) else 0)
    counts = {"extended_samples": int(end > stored),
              "recovered_frames": int(nonzero[stored:end].sum()),
              "nonzero_frames": int(len(locations)), "missing_samples": 0}
    if not len(locations):
        counts["missing_samples"] = 1
        return x[:0], 0., counts
    x = x[:end]
    finite = finite[:end]
    extreme = np.abs(x) > 10000
    good_frame = finite.all(axis=1) & nonzero[:end]
    quality = float(good_frame.mean() * (finite & ~extreme).mean())
    cleaned = np.where(finite & (~extreme if clean_visual_outliers else True), x, 0.)
    if not np.any(cleaned):
        counts["missing_samples"] = 1
        return cleaned[:0], 0., counts
    return np.ascontiguousarray(cleaned, dtype=np.float32), quality, counts


def _strings(sequence):
    return [x.decode() if isinstance(x, bytes) else str(x)
            for x in np.asarray(sequence).reshape(-1)]


def _native_labels(part, count, scale, split):
    labels = np.asarray(part["regression_labels"], dtype=np.float32).reshape(-1)
    if len(labels) != count or not np.isfinite(labels).all() or (abs(labels) > scale + 1e-5).any():
        raise ValueError(f"Invalid total labels on {split}")
    return labels


def read_total_labels(path, split, ids, scale):
    """Read M from one official split and certify row order before evaluation."""
    if split not in ("train", "valid", "test"):
        raise ValueError(f"Invalid split {split}")
    with Path(path).open("rb") as src:
        part = pickle.load(src)[split]
    actual = _strings(part["id"])
    if actual != list(ids) or len(set(actual)) != len(actual):
        raise ValueError(f"Total label IDs/order differ on {split}")
    return _native_labels(part, len(actual), scale, split)


def load_splits(dataset, path=None, label_splits=("train", "valid", "test")):
    """Deserialize trusted local MMSA data. Access M only on requested splits."""
    spec = SPECS[dataset]
    with Path(path or spec.path).open("rb") as stream:
        raw = pickle.load(stream)
    splits = {}
    for split in ("train", "valid", "test"):
        part = raw.pop(split)
        ids = _strings(part["id"])
        raw_text = _strings(part["raw_text"])
        text = np.asarray(part["text"], dtype=np.float32)
        text_mask = np.asarray(part["text_bert"][:, 1, :], dtype=bool)
        if (len(ids) != len(set(ids)) or not ids or len(raw_text) != len(ids)
                or text.shape != (*text_mask.shape, 768) or len(text) != len(ids)
                or not np.all(text_mask.any(axis=1))):
            raise ValueError(f"Invalid text shape, masks or IDs on {split}")
        labels = None
        if split in label_splits:
            labels = _native_labels(part, len(ids), spec.scale, split)
        quality = np.zeros((len(ids), 2), dtype=np.float32)
        sequences, audits = {}, {}
        for m, modality in enumerate(MODALITIES):
            frames = part[modality]
            lengths = np.asarray(part[f"{modality}_lengths"]).reshape(-1)
            if len(lengths) != len(ids) or len(frames) != len(ids) or frames.shape[-1] != getattr(spec, modality + "_dim"):
                raise ValueError(f"Invalid {split}/{modality} features")
            cleaned_sequences = []
            audit = {}
            for i, (seq, length) in enumerate(zip(frames, lengths)):
                cleaned, quality[i, m], counts = clean_span(
                    seq, length, clean_visual_outliers=(dataset == "sims" and modality == "vision"))
                cleaned_sequences.append(cleaned)
                for key, value in counts.items():
                    audit[key] = audit.get(key, 0) + value
            sequences[modality], audits[modality] = cleaned_sequences, audit
        splits[split] = Split(ids, raw_text, text, text_mask, sequences, quality, labels, audits)
    return splits


def fit_statistics(split, indices):
    indices = list(indices)
    if not indices:
        raise ValueError("A training fold must contain observations")
    result = {}
    for modality in MODALITIES:
        vectors = split.sequences[modality]
        total = np.zeros(vectors[0].shape[-1], dtype=np.float64)
        squares = np.zeros_like(total)
        count = 0
        for i in indices:
            x = vectors[i].astype(np.float64, copy=False)
            total += x.sum(axis=0)
            squares += (x*x).sum(axis=0)
            count += len(x)
        mean = total / max(1, count)
        std = np.sqrt(np.maximum(squares / max(1, count) - mean ** 2, 0.))
        std[std < 1e-6] = 1.
        result[modality] = {"mean": torch.tensor(mean, dtype=torch.float32),
                            "std": torch.tensor(std, dtype=torch.float32), "count": count}
    return result


def bounded_windows(x, limit):
    if len(x) <= limit:
        return x
    # Disjoint, ordered windows include every frame, including the last one.
    edges = (np.arange(limit + 1, dtype=np.int64) * len(x)) // limit
    sums = np.add.reduceat(x, edges[:-1], axis=0)
    return (sums / np.diff(edges)[:, None]).astype(np.float32)


class FeatureDataset(Dataset):
    def __init__(self, split, statistics, indices=None, *, cache_rows=None,
                 labels=True, probe=False):
        self.split, self.statistics = split, statistics
        self.indices = list(range(len(split.ids))) if indices is None else list(indices)
        self.cache_rows, self.labels, self.probe = cache_rows, labels, probe
        if labels and split.labels is None:
            raise ValueError("Labeled view requested on an inference-only split")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        split = self.split
        row = {"id": split.ids[i], "raw_text": split.raw_text[i],
               "quality": torch.from_numpy(split.quality[i])}
        if self.probe:
            row["text"] = torch.from_numpy(split.text[i])
            row["text_mask"] = torch.from_numpy(split.text_mask[i])
        present = []
        for modality in MODALITIES:
            x = split.sequences[modality][i]
            stats = self.statistics[modality]
            x = np.clip((x - stats["mean"].numpy()) / stats["std"].numpy(), -10., 10.)
            if self.probe:
                x = bounded_windows(x, 96)
            row[modality] = torch.from_numpy(x)
            row[modality + "_lengths"] = torch.tensor(len(x), dtype=torch.long)
            present.append(bool(len(x)))
        row["presence"] = torch.tensor(present, dtype=torch.bool)
        if self.labels:
            row["labels"] = torch.tensor(split.labels[i], dtype=torch.float32)
        if self.cache_rows is not None:
            for key in ("probabilities", "utility_target", "utility_weight"):
                if key in self.cache_rows:
                    row[key] = self.cache_rows[key][i]
        return row


def make_dataset(splits, cache, split):
    source = splits[split]
    rows = cache["splits"][split]
    if rows["ids"] != source.ids:
        raise ValueError(f"Cache IDs/order differ on {split}")
    return FeatureDataset(source, cache["statistics"], cache_rows=rows,
                          labels=source.labels is not None)


def collate_batch(rows):
    batch = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if key in ("id", "raw_text"):
            batch[key] = values
        elif key in MODALITIES:
            padded = pad_sequence(values, batch_first=True)
            if padded.shape[1] == 0:
                padded = padded.new_zeros((len(rows), 1, padded.shape[-1]))
            batch[key] = padded
        else:
            batch[key] = torch.stack(values)
    return batch
