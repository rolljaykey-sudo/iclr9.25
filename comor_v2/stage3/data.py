"""Split-selective Stage 3 input preparation, grouped roles and compact tokenization."""
import onepass_paths as paths
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data import PROJECT, _native_labels, fit_statistics
from ..oof_probe import grouped_folds
from ..runtime import fingerprint
from ..stage2 import release
from ..stage2.data import Prepared, PreparedDataset, collate_batch
from ..stage2.prepare import CACHE_SCHEMA, FEATURE_FIELDS, _split
from .protocol import DATASETS, atomic_json, check_split, read_json

STAGE2_LOCK = "c234d6e887186fe1f10021521f169903e9b9baa64c1a5bbf8a0db7270c1f1779"
TEXT_PROMPTS = {
    "mosi": "Please predict the sentiment intensity of the above text in the range [-3.0, +3.0]. Assistant: The sentiment is",
    "sims": "请对上述文本的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为",
}
MULTIMODAL_PROMPTS = {
    "mosi": "Please predict the sentiment intensity of the above multimodal content in the range [-3.0, +3.0]. Assistant: The sentiment is",
    "sims": "请对上述多模态内容的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为",
}
START = {"qwen25_7b": 151643, "qwen18": 151644}
PAD = 151643


@contextmanager
def atomic_binary(path):
    """Publish checkpoints and prediction tables after a successful write and fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save_npz(path, **rows):
    with atomic_binary(path) as stream:
        np.savez(stream, **rows)


def save_torch(path, obj):
    with atomic_binary(path) as stream:
        torch.save(obj, stream)


def _array(stream, value):
    if release._is_call(value, "_reconstruct", ("numpy.core.multiarray", "numpy._core.multiarray")):
        _, shape, dtype, fortran, payload = value.state
        if type(fortran) is not bool:
            raise ValueError("Invalid ndarray order flag")
        order = "F" if fortran else "C"
    elif release._is_call(value, "_frombuffer", ("numpy.core.numeric", "numpy._core.numeric")):
        payload, dtype, shape, flag = value.args
        order = release._text(stream, flag, 1)
    else:
        raise ValueError("Expected a trusted-layout numerical or text array")
    shape = tuple(release._number(stream, dim) for dim in shape)
    if not (order in ("C", "F") and 1 <= len(shape) <= 3 and
            all(type(dim) is int and dim > 0 for dim in shape)):
        raise ValueError("Unsupported array layout")
    dtype = release._dtype(stream, dtype)
    if dtype.kind == "O" and len(shape) == 1 and isinstance(payload, list) and len(payload) == shape[0]:
        return [release._text(stream, x, 2**20) for x in payload]
    if (dtype.kind not in "iufSU" or not isinstance(payload, release._Span) or
            payload.kind != "bytes" or payload.size != math.prod(shape) * dtype.itemsize):
        raise ValueError("Archive array shape, dtype and byte extent disagree")
    return np.memmap(stream, dtype=dtype, mode="r", offset=payload.offset, shape=shape, order=order)


def _selected(stream, split):
    # The symbolic unpickler seeks over all byte fields and never calls constructors.
    # Use an unbuffered descriptor so seeks over sealed data cannot trigger read-ahead.
    reader = release._Index(stream)
    top = reader.load()
    if reader.proto not in (3, 4, 5):
        raise ValueError("Unsupported archive protocol")
    selected = release._field(stream, top, split)
    data = {}
    for key in sorted(FEATURE_FIELDS | {"regression_labels"}):
        value = release._field(stream, selected, key)
        if isinstance(value, (list, tuple)):
            if key in ("id", "raw_text"):
                data[key] = [release._text(stream, x, 2**20) for x in value]
            elif key in ("audio_lengths", "vision_lengths", "regression_labels"):
                data[key] = [release._number(stream, x[0] if isinstance(x, (tuple, list)) else x)
                             for x in value]
            else:
                data[key] = [_array(stream, x) for x in value]
        else:
            data[key] = _array(stream, value)
    return data


def _stat(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _bundle(root, ds, split):
    return Path(root) / ds / "prepare" / split


def prepare(root, ds, split, *, unlock_test=False):
    check_split(root, split, unlock_test=unlock_test)
    spec = DATASETS[ds]
    raw = Path(spec["path"]).resolve()
    identity = {"dataset": ds, "split": split, "raw_path": str(raw), "registered_sha256": spec["sha256"],
                "raw_stat": _stat(raw), "schema": CACHE_SCHEMA}
    dest = _bundle(root, ds, split)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ("." + split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            note = read_json(dest / "source.json")
            if note["identity"] != identity:
                raise ValueError("Prepared split and registered source identity differ")
            return note
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            staging = Path(td) / "bundle"
            staging.mkdir()
            prior = paths.OUTPUT / "outputs_stage2" / STAGE2_LOCK / ds / "prepare"
            if ds in ("mosei", "simsv2") and split in ("train", "valid") and prior.is_dir():
                meta = read_json(prior / "manifest.json")
                if (meta["schema"] != CACHE_SCHEMA or meta["raw_path"] != str(raw) or
                        meta["raw_sha256"] != spec["sha256"] or any(
                            meta[k] != spec[k] for k in ("audio_dim", "vision_dim", "scale"))):
                    raise ValueError("Incompatible archived ragged split")
                # Refer only to this split of the read-only, pinned Stage 2 cache.
                note = {"identity": identity, "archive": str(prior), "rows": meta["splits"][split]["rows"]}
            else:
                with raw.open("rb", buffering=0) as stream:
                    part = _selected(stream, split)
                    labels = (_native_labels(part, len(part["id"]), spec["scale"], split)
                              if split == "test" else None)
                    info = _split(staging / split, part, split, spec)
                    if labels is not None:
                        np.save(staging / split / "M.npy", labels)
                meta = {"schema": CACHE_SCHEMA, "splits": {split: info}, "raw_path": str(raw),
                        "audio_dim": spec["audio_dim"], "vision_dim": spec["vision_dim"],
                        "scale": spec["scale"], "registered_sha256": spec["sha256"]}
                atomic_json(staging / "manifest.json", meta)
                note = {"identity": identity, "archive": None, "rows": info["rows"]}
            if _stat(raw) != identity["raw_stat"]:
                raise RuntimeError("Registered source changed during split preparation")
            atomic_json(staging / "source.json", note)
            os.replace(staging, dest)
            return note


class _ReleasedPart(Prepared):
    @property
    def labels(self):
        if self._labels is None:
            self._labels = np.load(self.part / "M.npy", mmap_mode="r", allow_pickle=False)
            if self._labels.shape != (len(self.ids),):
                raise ValueError("Unexpected released native labels")
        return self._labels


def open_part(root, ds, split, view, *, unlock_test=False):
    # The seal is checked on cache hits as well as misses.
    note = prepare(root, ds, split, unlock_test=unlock_test)
    directory = note["archive"] or _bundle(root, ds, split)
    cls = _ReleasedPart if split == "test" else Prepared
    return cls(directory, split, view)


def grouped_plan(ids):
    assignment = grouped_folds(ids, seed=2026, folds=5)
    groups = np.array([sid.split("$_$", 1)[0] for sid in ids])
    roles = []
    for fold in range(5):
        available = np.flatnonzero(assignment != fold)
        sources = sorted(set(groups[available]))
        ordered = np.random.default_rng(3026 + fold).permutation(sources)
        stop = np.isin(groups[available], ordered[:max(1, round(.1 * len(sources)))])
        if stop.all():
            raise ValueError("Insufficient distinct sources for the inner holdout")
        roles.append({"fit": available[~stop], "early_stop": available[stop],
                      "outer_held": np.flatnonzero(assignment == fold)})
    return roles


def make_collator(tokenizer, backbone, profile):
    start = START[backbone]
    def encode(text):
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        if not ids:
            raise ValueError("A fixed prompt encoded to an empty sequence")
        return ids
    t_prompt = encode(TEXT_PROMPTS[profile])
    before, after = encode("<Multimodal>"), encode("</Multimodal>")
    m_prompt = encode(MULTIMODAL_PROMPTS[profile])

    def collate(rows):
        batch = collate_batch(rows)
        streams, terminals, slots, m_prompts = [], [], [], []
        for row in rows:
            transcript = list(tokenizer.encode(row["raw_text"], add_special_tokens=False))[:128]
            prefix = [start] + transcript + t_prompt
            first = len(prefix) + len(before)
            prompt_start = first + 8 + len(after)
            ids = prefix + before + [PAD] * 8 + after + m_prompt
            if len(ids) > 256:
                raise ValueError("Compact sequence exceeds 256 tokens")
            streams.append(ids)
            terminals.append(len(prefix) - 1)
            slots.append(list(range(first, first + 8)))
            m_prompts.append(prompt_start)
        # Right pad only after the M readout. Real prefix positions are batch-independent.
        length = max(map(len, streams))
        ids = torch.tensor([x + [PAD] * (length - len(x)) for x in streams], dtype=torch.long)
        t_idx = torch.tensor(terminals)
        m_idx = torch.tensor([len(x) - 1 for x in streams])
        positions = torch.arange(length)[None, :]
        attended = positions <= m_idx[:, None]
        role_t = positions <= t_idx[:, None]
        batch.update(input_ids=ids, attention_mask=attended, role_t_mask=role_t,
                     role_m_mask=attended & ~role_t, t_idx=t_idx, m_idx=m_idx,
                     slot_indices=torch.tensor(slots).reshape(-1, 2, 4),
                     prompt_m_mask=(positions >= torch.tensor(m_prompts)[:, None]) & attended)
        return batch
    return collate


class _SwapRows(Dataset):
    def __init__(self, source, stats, recipients, donors):
        self.rows = PreparedDataset(source, stats, donors, labels=False)
        self.source, self.recipients = source, recipients

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        row = self.rows[k]
        i = self.recipients[k]
        row.update(id=self.source.ids[i], raw_text=self.source.raw_text[i])
        return row


def make_loader(source, stats, indices, tokenizer, backbone, profile, *, labels=False, shuffle=False,
                seed=0, batch_size=4, donors=None, collator=None):
    indices = np.arange(len(source.ids)) if indices is None else np.asarray(indices)
    if indices.dtype.kind not in "iu" or indices.ndim != 1 or np.any((indices < 0) | (indices >= len(source.ids))):
        raise ValueError("Invalid recipient indices")
    if donors is not None:
        donors = np.asarray(donors)
        if (labels or donors.shape != indices.shape or donors.dtype.kind not in "iu" or
                np.any((donors < 0) | (donors >= len(source.ids)))):
            raise ValueError("Invalid prediction donors")
        rows = _SwapRows(source, stats, indices, donors)
    else:
        rows = PreparedDataset(source, stats, indices, labels=labels)
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=collator or make_collator(tokenizer, backbone, profile),
                      generator=torch.Generator().manual_seed(seed))
