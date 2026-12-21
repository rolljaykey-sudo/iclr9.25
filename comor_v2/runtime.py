"""Project-local artifact handling and deterministic experiment identities."""
import onepass_paths as paths
from contextlib import contextmanager
from pathlib import Path
import fcntl
import hashlib
import json
import os
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = paths.OUTPUT / "outputs"
DEFAULT_BACKBONE = paths.MODELS / "Qwen" / "Qwen2.5-7B"


def project_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT):
        raise ValueError(f"Output must be inside {PROJECT}: {path}")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def base_identity(path):
    path = Path(path).resolve()
    # Hash the exact configs/tokenizer/index. Identify large immutable local shards by stat.
    configs = {f.name: file_hash(f) for f in sorted(path.glob("*.json"))}
    shards = [(f.name, f.stat().st_size, f.stat().st_mtime_ns)
              for f in sorted(path.iterdir()) if f.suffix in {".safetensors", ".bin"}]
    if "config.json" not in configs or not shards:
        raise ValueError(f"Incomplete local backbone at {path}")
    return {"path": str(path), "files_sha256": configs, "weight_shards_stat": shards}


@contextmanager
def atomic_target(path):
    path = project_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_target(path) as dest:
        dest.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def run_lock(directory):
    directory = project_output(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
