"""Registered matrix, file identities, atomic publication, and split authorization.

Importing this module never opens a corpus, creates output directories or loads a backend.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
WORK = PROJECT.parent
OUTPUT = PROJECT / "outputs_stage3"
DATA_ROOT = WORK / "datasets/MSA/data"
STAGE2_ID = "c234d6e887186fe1f10021521f169903e9b9baa64c1a5bbf8a0db7270c1f1779"
STAGE2_ROOT = PROJECT / "outputs_stage2" / STAGE2_ID
SEEDS = (1111, 2222, 3333)
BACKBONES = {
    "qwen25_7b": {"path": str(WORK / "models/Qwen/Qwen2.5-7B"), "layers": 28, "hidden": 3584,
                   "transformers": "4.44.2", "start": 151643},
    "qwen18": {"path": str(WORK / "models/Qwen/Qwen-1_8B"), "layers": 24, "hidden": 2048,
               "transformers": "4.36.1", "start": 151644},
}
PYTHONS = {
    "qwen25_7b": str(WORK / "CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"),
    "qwen18": str(WORK / "MSE-Adapter/.venv-repro/bin/python"),
}
DATASETS = {
    "mosi": dict(path=str(DATA_ROOT / "CMU-MOSI/Processed/unaligned_50.pkl"), scale=3.,
                 audio_dim=5, vision_dim=20, profile="mosi",
                 sha256="78e0f8b5ef8ff71558e7307848fc1fa929ecb078203f565ab22b9daab2e02524"),
    "sims": dict(path=str(DATA_ROOT / "CH-SIMS/Processed/unaligned_39.pkl"), scale=1.,
                 audio_dim=33, vision_dim=709, profile="sims",
                 sha256="c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f"),
    "mosei": dict(path=str(DATA_ROOT / "CMU-MOSEI/Processed/unaligned_50.pkl"), scale=3.,
                  audio_dim=74, vision_dim=35, profile="mosi",
                  sha256="ad8b23d50557045e7d47959ce6c5b955d8d983f2979c7d9b7b9226f6dd6fec1f"),
    "simsv2": dict(path=str(DATA_ROOT / "SIMS_V2/ch-simsv2s.pkl"), scale=1.,
                   audio_dim=25, vision_dim=177, profile="sims",
                   sha256="f8fd9a1dd070588a714ff357b00f31d5bb93277b4e502cf2dc4ff718a95fc49b"),
}
PHASE_A = (
    ("mosi", "qwen25_7b", "Shared"), ("mosi", "qwen25_7b", "Split"),
    ("mosi", "qwen25_7b", "Full"), ("sims", "qwen25_7b", "Shared"),
    ("sims", "qwen25_7b", "Full"), ("mosi", "qwen18", "Full"), ("sims", "qwen18", "Full"),
)
PHASE_B = tuple((ds, bb, "Full") for ds in ("mosei", "simsv2") for bb in BACKBONES)
CELLS = PHASE_A + PHASE_B


def cell_dir(root, ds, backbone, variant):
    if (ds, backbone, variant) not in CELLS:
        raise ValueError(f"Unregistered Stage 3 cohort: {(ds, backbone, variant)}")
    return Path(root) / ds / backbone / variant


def fit_dir(root, ds, backbone, variant, kind, index):
    if kind not in ("oof", "deploy") or index not in (range(5) if kind == "oof" else SEEDS):
        raise ValueError(f"Invalid fit: {kind}/{index}")
    return cell_dir(root, ds, backbone, variant) / kind / str(index)


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def stamp(path):
    st = Path(path).stat()
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=16384)
def _sha(path, version):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 ** 2), b""):
            digest.update(block)
    if stamp(path) != version:
        raise RuntimeError(f"File changed while verifying: {path}")
    return digest.hexdigest()


def file_hash(path):
    path = Path(path)
    return _sha(path, stamp(path))


def manifest():
    """Only stat the sealed raw containers. Source hashes and selected model assets pin the run."""
    sources = sorted((PROJECT / "comor_v2").rglob("*.py"))
    sources.extend(PROJECT / "scripts" / name for name in ("run_s3.py", "job_s3_worker.slurm"))
    models = {}
    for bb, spec in BACKBONES.items():
        base = Path(spec["path"])
        assets = [p for p in base.iterdir() if p.is_file()
                  and p.suffix in {".json", ".txt", ".py", ".tiktoken", ".safetensors"}]
        models[bb] = {p.name: list(stamp(p)) if p.suffix == ".safetensors" else file_hash(p)
                      for p in sorted(assets)}
    return {"schema": "stage3-onepass-v1", "stage2": STAGE2_ID, "datasets": DATASETS,
            "raw_file_stats": {ds: list(stamp(cfg["path"])) for ds, cfg in DATASETS.items()},
            "backbones": BACKBONES, "model_files": models, "interpreters": PYTHONS,
            "sources": {str(p.relative_to(PROJECT)): file_hash(p) for p in sources},
            "phase3a": list(map(list, PHASE_A)), "phase3b": list(map(list, PHASE_B)),
            "train": {"outer_folds": 5, "group_seed": 2026, "deployment_seeds": list(SEEDS),
                      "epochs": 8, "patience": 2, "microbatch": 4, "accumulation": 8},
            "decision": {"primary": "R_anchor", "normalized_ni": .002, "latency_ratio": .8,
                         "paired_video_draws": 5000, "gate_permutations": 20}}


def initialize(expected=None):
    payload = manifest()
    identity = fingerprint(payload)
    if expected is not None and expected != identity:
        raise ValueError("Requested protocol differs from the installed Stage 3 source/inputs")
    root = OUTPUT / identity
    if root.resolve() != root:
        raise ValueError("Unsafe Stage 3 output location")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists():
        if read_json(path) != payload:
            raise RuntimeError("Damaged Stage 3 protocol")
    else:
        atomic_json(path, payload)
    return root


def check_split(root, split, unlock_test=False):
    if split in ("train", "valid"):
        return
    if split != "test":
        raise ValueError(f"Unknown split {split!r}")
    if unlock_test is not True:
        raise PermissionError("Stage 3 test requires an explicit --unlock-test")
    from .pipeline import verify_release
    verify_release(Path(root))
