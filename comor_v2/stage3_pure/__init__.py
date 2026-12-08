"""CoMoR-OnePass pure experiments on grouped training rows and official validation."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from torch.utils.data import Subset

from ..data import fit_statistics
from ..oof_probe import grouped_folds
from ..stage2.data import Prepared
from ..stage3 import protocol

ROOT = protocol.PROJECT / "outputs_stage3_pure"
MID = protocol.PROJECT / "outputs_stage3_mid" / "qwen25_7b_split4_mid14"
STAGE3A = protocol.OUTPUT / "cbf669060c7cab0592e35ce60f49b9dcd8690181c1e8fdcc1f451882b33a09b8"
DATASETS = ("mosi", "mosei", "sims", "simsv2")


def check_source(ds, split):
    if ds not in DATASETS or split not in ("train", "valid"):
        raise ValueError(f"Unsupported pure experiment source: {ds}/{split}")


def prepared(ds, split, view):
    """Open an existing split directly. Legacy cache builders acquire writable locks."""
    check_source(ds, split)
    if ds in ("mosi", "sims"):
        directory = STAGE3A / ds / "prepare" / split
    else:
        directory = protocol.STAGE2_ROOT / ds / "prepare"
    manifest = protocol.read_json(directory / "manifest.json")
    if manifest.get("registered_sha256", manifest.get("raw_sha256")) != protocol.DATASETS[ds]["sha256"]:
        raise ValueError(f"Unregistered prepared corpus for {ds}")
    return Prepared(directory, split, view)


def probe_v1(ds, split):
    check_source(ds, split)
    directory = STAGE3A if ds in ("mosi", "sims") else protocol.STAGE2_ROOT
    return load_probe_rows(directory / ds / "probe", split)


def load_probe_rows(directory, split):
    if split not in ("train", "valid"):
        raise ValueError("Only train and valid probe rows are available")
    keys = ["ids", "probabilities", "presence", "quality"]
    if split == "train":
        keys.append("fold")
    with np.load(directory / (split + ".npz"), allow_pickle=False) as rows:
        return {k: rows[k] for k in keys}


def fit_role_statistics(source, indices):
    # The shared estimator also reads row zero to establish the channel widths.
    sequences = {m: Subset(rows, indices) for m, rows in source.sequences.items()}
    return fit_statistics(SimpleNamespace(sequences=sequences), range(len(indices)))


def grouped_plan(ids, *, inner_seed=3026):
    folds = grouped_folds(ids, seed=2026, folds=5)
    groups = np.array([sid.partition("$_$")[0] for sid in ids])
    plan = []
    for k in range(5):
        refit = np.flatnonzero(folds != k)
        sources = sorted(set(groups[refit]))
        order = np.random.default_rng(inner_seed + k).permutation(sources)
        stop = np.isin(groups[refit], order[:max(1, round(.2 * len(order)))])
        if stop.all():
            raise ValueError("Insufficient non-held source videos")
        plan.append(dict(fit=refit[~stop], early_stop=refit[stop], refit=refit,
                         outer_held=np.flatnonzero(folds == k)))
    return plan


def pooled_epoch(curves, sizes):
    values, weights = np.asarray(curves, float), np.asarray(sizes, float)
    if (values.ndim != 2 or not values.shape[1] or weights.shape != (len(values),)
            or not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("Expected complete, clip-weighted inner curves")
    return int(np.argmin(np.average(values, axis=0, weights=weights))) + 1


@contextmanager
def claim(path, *, blocking=False):
    """Kernel releases the GPFS lock on exit, including worker preemption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def datasets_arg(value):
    datasets = tuple(part.strip() for part in value.split(","))
    if len(set(datasets)) != len(datasets) or any(ds not in DATASETS for ds in datasets):
        raise ValueError(f"Expected distinct dataset names from {DATASETS}")
    return datasets
