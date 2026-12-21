"""Stage 2 task graph, checksummed publications and exclusive worker ownership."""
from contextlib import contextmanager
import json
from functools import lru_cache
import os
from pathlib import Path
import socket
import tempfile
import time

from ..runtime import file_hash, fingerprint
from . import protocol

DATASETS, SEEDS = protocol.DATASETS, protocol.SEEDS


def graph():
    deps = {}
    for ds in DATASETS:
        prep = f"{ds}/prepare"
        check = f"{ds}/preflight"
        probe = f"{ds}/probe"
        deps.update({prep: [], check: [prep], probe: [check]})
        held, deployments = [], {}
        for role in ("T", "G"):
            folds = [f"{ds}/oof/{role}/{k}" for k in range(3)]
            held.extend(folds)
            deps.update({k: [check] for k in folds})
            for seed in SEEDS:
                key = f"{ds}/deploy/{role}/{seed}"
                deps[key] = folds
                deployments.setdefault(seed, []).append(key)
        fits = f"{ds}/fits"
        deps[fits] = [probe, *held]
        for seed, parents in deployments.items():
            deps[f"{ds}/evaluation/valid/{seed}"] = [fits, *parents]
        deps[f"{ds}/costs"] = [fits, *(p for pair in deployments.values() for p in pair)]
        if ds == "simsv2":
            deps[f"{ds}/novelty"] = [prep]
    deps["summary"] = [k for k in deps if "/evaluation/valid/" in k or k.endswith(("/costs", "/novelty"))]
    for ds in DATASETS:
        labels = f"{ds}/release_labels"
        deps[labels] = ["summary"]
        for seed in SEEDS:
            deps[f"{ds}/evaluation/test/{seed}"] = [labels, f"{ds}/evaluation/valid/{seed}"]
    deps["summary_test"] = [k for k in deps if "/evaluation/test/" in k]
    deps["four_dataset"] = ["summary_test"]
    return deps


def phase_keys(phase, dataset=None):
    if dataset is not None and dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}")
    def matches(k):
        if dataset and not k.startswith(dataset + "/"):
            return False
        if phase == "prepare":
            return k.endswith("/prepare")
        if phase == "preflight":
            return k.endswith("/preflight")
        if phase == "valid":
            return ("/" in k and not k.endswith(("/prepare", "/release_labels"))
                    and "/evaluation/test/" not in k)
        if phase == "release-labels":
            return k.endswith("/release_labels")
        if phase == "test":
            return "/evaluation/test/" in k
        raise ValueError(f"Unknown worker phase {phase}")
    return [k for k in graph() if matches(k)]


def task_dir(root, key):
    if key not in graph():
        raise ValueError(f"Unknown Stage 2 task {key}")
    return root / "reports" / key if key in ("summary", "summary_test") else root / key


def _under(root, path):
    if root.is_symlink() or path.resolve() != path.absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe Stage 2 artifact {path}")
    return path


def receipt(root, key):
    return _under(root, task_dir(root, key) / "_receipt.json")


@lru_cache(maxsize=16384)
def _digest(path, identity):
    value = file_hash(path)
    if _identity(path) != identity:
        raise ValueError(f"Artifact changed during verification: {path}")
    return value


def _identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _files(directory):
    files = {}
    for p in sorted(directory.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink in task output {p}")
        if p.is_file() and p != directory / "_receipt.json":
            files[str(p.relative_to(directory))] = _digest(p, _identity(p))
    if not files:
        raise ValueError(f"Empty task output {directory}")
    return files


def verify(root, key, seen=None):
    """Digest each ancestor once per verification, including its actual data."""
    if seen is None:
        seen = {}
    if key in seen:
        return seen[key]
    path = receipt(root, key)
    record = protocol.read(path)
    if record.get("protocol") != root.name or record.get("key") != key:
        raise ValueError(f"Receipt identity mismatch for {key}")
    parents = {p: verify(root, p, seen) for p in graph()[key]}
    if parents != record.get("parents") or _files(path.parent) != record.get("files"):
        raise ValueError(f"Damaged or stale Stage 2 task {key}")
    seen[key] = fingerprint(record)
    return seen[key]


def require_release(root, ds, unlock_test):
    if not unlock_test or ds not in DATASETS:
        raise PermissionError("Explicit --unlock-test is required")
    verify(root, f"{ds}/release_labels")


def _high_memory_worker():
    per_node = int(os.environ.get("SLURM_MEM_PER_NODE", 0))
    per_cpu = int(os.environ.get("SLURM_MEM_PER_CPU", 0))
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    if max(per_node, per_cpu * cpus) < 64 * 1024:
        raise RuntimeError("Raw archive preparation requires a --mem=64G worker")


@contextmanager
def claim(root, key):
    """Cluster-wide atomic filesystem task ownership via O_CREAT|O_EXCL."""
    directory = _under(root, root / "claims")
    directory.mkdir(exist_ok=True)
    stem = key.replace("/", "--")
    metadata = _under(root, directory / (stem + ".json"))
    try:
        fd = os.open(metadata, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        yield False
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(key=key, pid=os.getpid(), host=socket.gethostname(),
                           job=os.environ.get('SLURM_JOB_ID', 'local')), stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        yield True
    finally:
        metadata.unlink(missing_ok=True)


def _aliases(root, key):
    directory = task_dir(root, key)
    aliases = [(directory / "_receipt.json", root / "receipts" / (key + ".json"))]
    if key in ("summary", "summary_test"):
        aliases.extend((directory / (key + suffix), root / (key + suffix)) for suffix in (".md", ".json"))
    for source, target in aliases:
        _under(root, target).parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except FileExistsError:
            if not target.samefile(source) and file_hash(target) != file_hash(source):
                raise ValueError(f"Conflicting published artifact {target}")


def _execute(root, key, out, unlock_test):
    if key in ("summary", "summary_test"):
        from .analysis import summary_task
        return summary_task(root, "test" if key == "summary_test" else "valid", out)
    if key == "four_dataset":
        if protocol.read(root / "protocol.json")["archive_receipts"] != protocol.archived_receipts():
            raise ValueError("Archived releases changed since the Stage 2 lock")
        from .analysis import four_dataset_task
        return four_dataset_task(root, out)
    ds, task, *args = key.split("/")
    if task == "prepare":
        _high_memory_worker()
    if task == "prepare":
        from .prepare import prepare_dataset
        return prepare_dataset(out, DATASETS[ds])
    if task == "release_labels":
        import numpy as np
        from .data import Prepared
        from .prepare import read_test_labels
        validation = protocol.read(task_dir(root, "summary") / "summary.json")
        if validation.get("complete") is not True or validation.get("protocol") != root.name:
            raise ValueError("Both validation grids must be sealed before label release")
        ids = Prepared(root / ds / "prepare", "test", "T").ids
        spec = DATASETS[ds]
        labels = read_test_labels(spec["path"], spec, ids, unlock_test=unlock_test)
        np.savez(out / "labels.npz", ids=np.asarray(ids, dtype=str), labels=labels)
        return
    if task == "novelty":
        from .novelty import novelty_task
        return novelty_task(root, out)
    if task == "probe":
        from .probe import probe_task
        return probe_task(root, ds, out)
    if task == "fits":
        from .readout import fit_task
        return fit_task(root, ds, out)
    if task == "costs":
        from .profile import profile_task
        return profile_task(root, ds, out)
    if task == "evaluation":
        from .evaluation import eval_task
        split, seed = args
        return eval_task(root, ds, int(seed), split, out, unlock_test=unlock_test)
    from . import experts
    if task == "preflight":
        return experts.preflight_task(root, ds, out)
    role, index = args
    func = experts.oof_task if task == "oof" else experts.deploy_task
    return func(root, ds, role, int(index), out)


def run_task(root, key, *, unlock_test=False):
    root = Path(root)
    if root.parent != protocol.ROOT or root.resolve() != root or root.parent.is_symlink():
        raise ValueError(f"Invalid Stage 2 protocol root {root}")
    manifest = protocol.read(_under(root, root / "protocol.json"))
    if fingerprint(manifest) != root.name or protocol.source_hashes() != manifest["sources"]:
        raise ValueError(f"Invalid Stage 2 protocol root {root}")
    parents = graph()[key]
    if (key.endswith("/release_labels") or "/evaluation/test/" in key
            or key in ("summary_test", "four_dataset")) and not unlock_test:
        raise PermissionError(f"{key} requires explicit --unlock-test")
    target = _under(root, task_dir(root, key))
    with claim(root, key) as owned:
        if not owned:
            return False
        if receipt(root, key).is_file():
            verify(root, key)
            _aliases(root, key)
            return True
        seen = {}
        dependencies = {p: verify(root, p, seen) for p in parents}
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".stage2-", dir=target.parent) as tmp:
            staging = Path(tmp) / "products"
            staging.mkdir()
            _execute(root, key, staging, unlock_test)
            task_type = key.split("/")[1] if "/" in key else key
            if task_type in {"preflight", "oof", "deploy", "costs", "probe", "evaluation"}:
                import torch
                if torch.cuda.is_initialized():
                    from .experts import host_memory
                    measured = host_memory()
                    if measured["process_max_rss_bytes"] >= measured["process_rss_target_bytes"]:
                        raise MemoryError(f"{key} exceeded its 12 GiB GPU-worker process RSS budget: {measured}")
                    protocol.write_json(staging / "worker_memory.json", measured)
            if protocol.source_hashes() != manifest["sources"]:
                raise ValueError(f"Code changed during {key}")
            record = dict(protocol=root.name, key=key, parents=dependencies, files=_files(staging))
            protocol.write_json(staging / "_receipt.json", record)
            if target.exists():
                raise ValueError(f"Unsealed existing task directory {target}")
            staging.rename(target)
        _aliases(root, key)
        return True


def drain(root, keys, *, unlock_test=False, poll=5.):
    """Wait only for other workers executing tasks within this phase."""
    pending = set(keys)
    if not pending:
        raise ValueError("No matching tasks")
    dag = graph()
    external = {p for key in pending for p in dag[key] if p not in pending}
    absent = sorted(k for k in external if not receipt(root, k).is_file())
    if absent:
        raise RuntimeError(f"Missing prerequisite task(s): {', '.join(absent)}")
    while pending:
        progressed = False
        for key in keys:
            if key in pending and all(receipt(root, p).is_file() for p in dag[key]):
                if run_task(root, key, unlock_test=unlock_test):
                    pending.remove(key)
                    progressed = True
        if not progressed:
            time.sleep(poll)
