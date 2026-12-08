"""Deserialize the pinned corpus on a prepare/release worker, one split and row at a time."""
from contextlib import contextmanager
import hashlib
import json
import pickle
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import MODALITIES, _native_labels, _strings, clean_span

SPLITS = ("train", "valid", "test")
CACHE_SCHEMA = "stage2-ragged-f32-v1"
SHARD_BYTES = 64 * 1024**2
FEATURE_FIELDS = {
    "id", "raw_text", "text", "text_bert", "audio", "audio_lengths", "vision", "vision_lengths"
}


@contextmanager
def _verified_stream(path, spec):
    """Authorize deserialization against the whole-file hash on the same descriptor."""
    if Path(path).resolve() != Path(spec["path"]).resolve():
        raise ValueError("Raw data path differs from the registered dataset")
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError("Raw data SHA256 differs from the registered dataset")
        stream.seek(0)
        yield stream


def _retain(part, allowed):
    for field in tuple(part):
        if field not in allowed:
            del part[field]


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")


class _RaggedWriter:
    """Write whole rows directly to size-limited shards without concatenating them."""
    def __init__(self, directory, dim, rows):
        self.directory = directory
        self.directory.mkdir()
        self.dim = dim
        self.index = np.empty((rows, 3), dtype=np.int64)
        self.shard = -1
        self.frames = 0
        self.stream = None

    def __enter__(self):
        return self

    def append(self, i, x):
        x = np.ascontiguousarray(x, dtype="<f4")
        if x.ndim != 2 or x.shape[1] != self.dim or x.nbytes > SHARD_BYTES:
            raise ValueError("Invalid feature shape or single sample larger than shard capacity")
        if len(x) == 0:
            self.index[i] = (-1, 0, 0)
            return
        if self.stream is None or (self.frames + len(x)) * self.dim * 4 > SHARD_BYTES:
            if self.stream is not None:
                self.stream.close()
            self.shard += 1
            self.frames = 0
            self.stream = (self.directory / f"{self.shard:04d}.f32").open("xb")
        self.index[i] = (self.shard, self.frames, len(x))
        self.stream.write(memoryview(x).cast("B"))
        self.frames += len(x)

    def __exit__(self, exc_type, exc, tb):
        if self.stream is not None:
            self.stream.close()
        if exc_type is None:
            np.save(self.directory / "index.npy", self.index)


def _split(out, part, name, spec):
    out.mkdir()
    ids = _strings(part.pop("id"))
    transcripts = _strings(part.pop("raw_text"))
    n = len(ids)
    if not n or len(set(ids)) != n or len(transcripts) != n:
        raise ValueError(f"Invalid IDs or transcript count on {name}")
    for sid in ids:
        source, sep, clip = sid.partition("$_$")
        if not (source and sep and clip):
            raise ValueError(f"Invalid source/clip ID on {name}")
    _write_json(out / "ids.json", ids)
    _write_json(out / "transcripts.json", transcripts)
    if name != "test":
        if "regression_labels" not in part:
            raise ValueError(f"Missing official {name} M")
        np.save(out / "M.npy", _native_labels(part, n, spec["scale"], name))
        del part["regression_labels"]

    quality = np.empty((n, 2), dtype="<f4")
    audits = {}
    for column, modality in enumerate(MODALITIES):
        frames = part.pop(modality)
        lengths = np.asarray(part.pop(modality + "_lengths")).reshape(-1)
        dim = spec[modality + "_dim"]
        if len(frames) != n or len(lengths) != n:
            raise ValueError(f"Invalid {name}/{modality} row count")
        audits[modality] = {}
        with _RaggedWriter(out / modality, dim, n) as writer:
            for i, (seq, length) in enumerate(zip(frames, lengths)):
                x, quality[i, column], counts = clean_span(
                    seq, length, clean_visual_outliers=(spec["profile"] == "sims" and modality == "vision")
                )
                writer.append(i, x)
                for key, value in counts.items():
                    audits[modality][key] = audits[modality].get(key, 0) + value
        del frames
    np.save(out / "quality.npy", quality)
    text = part.pop("text")
    bert = part.pop("text_bert")
    if len(text) != n or len(bert) != n:
        raise ValueError(f"Invalid {name}/text row count")
    with _RaggedWriter(out / "text", 768, n) as writer:
        for i, (seq, tokens) in enumerate(zip(text, bert)):
            seq = np.asarray(seq)
            tokens = np.asarray(tokens)
            if seq.ndim != 2 or seq.shape[1] != 768 or tokens.ndim != 2 or tokens.shape[0] < 2:
                raise ValueError(f"Invalid text shape on {name}")
            mask = tokens[1]
            if mask.shape != (len(seq),) or not np.isin(mask, (0, 1)).all() or not mask.any():
                raise ValueError(f"Invalid text mask on {name}")
            observed = seq[mask.astype(bool)].astype(np.float32, copy=False)
            if not np.isfinite(observed).all():
                raise ValueError(f"Nonfinite observed text features on {name}")
            writer.append(i, observed)
    return {"rows": n, "source_groups": len({sid.split("$_$", 1)[0] for sid in ids}), "audit": audits}


def prepare_dataset(out: Path, spec: dict):
    """Create split caches in an empty staging directory; the worker publishes them together."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Prepare requires an empty staging directory")
    started = perf_counter()
    with _verified_stream(spec["path"], spec) as stream:
        raw = pickle.load(stream)
    _retain(raw, SPLITS)
    for name in ("test", "train", "valid"):
        _retain(raw[name], FEATURE_FIELDS if name == "test" else FEATURE_FIELDS | {"regression_labels"})
    summary = {}
    for name in SPLITS:
        summary[name] = _split(out / name, raw.pop(name), name, spec)
    metadata = {"schema": CACHE_SCHEMA, "raw_path": str(Path(spec["path"]).resolve()), "raw_sha256": spec["sha256"],
                "layout": {"ids": "{split}/ids.json", "transcripts": "{split}/transcripts.json",
                           "native_M": "{train,valid}/M.npy", "preclean_quality": "{split}/quality.npy",
                           "ragged_index": "{split}/{audio,vision,text}/index.npy",
                           "index_columns": ["shard", "frame_offset", "frames"], "index_dtype": "int64",
                           "frames": "{split}/{audio,vision,text}/{shard:04d}.f32",
                           "frame_dtype": "<f4", "shard_bytes_max": SHARD_BYTES, "text_width": 768},
                "audio_dim": spec["audio_dim"],
                "vision_dim": spec["vision_dim"], "scale": spec["scale"], "splits": summary}
    metadata.update(preparation_seconds=perf_counter()-started,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    # Both human-readable and torch manifests describe the same shards. Neither embeds data arrays.
    import torch
    torch.save(metadata, out / "prepared.pt")
    _write_json(out / "manifest.json", metadata)
    return metadata


def read_test_labels(raw_path, spec, expected_ids, *, unlock_test=False):
    """Dedicated release worker only. Return the native M vector in certified official order."""
    if unlock_test is not True:
        raise PermissionError("Test M requires explicit release")
    from .release import selected_test_m
    with _verified_stream(raw_path, spec) as stream:
        return selected_test_m(stream, expected_ids, spec["scale"])
