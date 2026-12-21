"""Immutable experimental inputs and Stage 2 output namespace."""
import onepass_paths as paths
import importlib.metadata
import json
import os
import re
import tempfile
from pathlib import Path

from ..data import DATA_ROOT
from ..runtime import DEFAULT_BACKBONE, PROJECT, base_identity, file_hash, fingerprint

ROOT = paths.OUTPUT / "outputs_stage2"
BACKBONE = DEFAULT_BACKBONE
ARCHIVE_A = "1665aab924ec484d3c3d518e317f44ca0226b70713b4bd362ca9da25c633d0a5"
ARCHIVE_B = "9481f00a89def6948f6fcdceb92e2f067d9fd9cc26dc731207da2b89a561836a"
V1_METADATA = DATA_ROOT / "CH-SIMS" / "label.csv"
SEEDS = (1111, 2222, 3333)
DATASETS = {
    "mosei": dict(path=str(DATA_ROOT / "CMU-MOSEI/Processed/unaligned_50.pkl"),
                  sha256="ad8b23d50557045e7d47959ce6c5b955d8d983f2979c7d9b7b9226f6dd6fec1f",
                  scale=3., audio_dim=74, vision_dim=35, profile="mosi"),
    "simsv2": dict(path=str(DATA_ROOT / "SIMS_V2/ch-simsv2s.pkl"),
                   sha256="f8fd9a1dd070588a714ff357b00f31d5bb93277b4e502cf2dc4ff718a95fc49b",
                   scale=1., audio_dim=25, vision_dim=177, profile="sims"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def archive_identity():
    from ..stage16_io import source_protocol
    from ..stage16b.io import source_protocol as protocol_b
    if fingerprint(source_protocol()) != ARCHIVE_A or fingerprint(protocol_b()) != ARCHIVE_B:
        raise ValueError("Stage 1.6 archive identity differs from Round 11")
    return {"A": ARCHIVE_A, "B": ARCHIVE_B}


def archived_receipts():
    return {f"{archive}/{name}": file_hash(PROJECT / directory / archive / "receipts" / f"{name}.json")
            for directory, archive in (("outputs_stage16", ARCHIVE_A), ("outputs_stage16b", ARCHIVE_B))
            for name in ("summary", "summary_test")}


def _backbone(previous=None, cached_stats=None):
    identity = base_identity(BACKBONE)
    identity["tokenizer_merges_sha256"] = file_hash(BACKBONE / "merges.txt")
    # Stat hints are a local verification cache. Only content digests identify the model.
    before = {}
    for name, size, mtime in identity.pop("weight_shards_stat"):
        st = (BACKBONE / name).stat()
        before[name] = [st.st_dev, st.st_ino, size, mtime, st.st_ctime_ns]
    if previous is not None and cached_stats == before:
        digests = previous["weight_sha256"]
    else:
        digests = {name: file_hash(BACKBONE / name) for name in before}
        for name, expected in before.items():
            st = (BACKBONE / name).stat()
            if [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns] != expected:
                raise ValueError(f"Backbone shard changed during lock: {name}")
    return dict(identity, weight_sha256=digests), before


def source_hashes():
    package = PROJECT / "comor_v2"
    scripts = PROJECT / "scripts"
    files = [*package.glob("*.py"), *(package / "stage2").rglob("*.py"),
             *scripts.glob("*_s2.py")]
    return {str(p.relative_to(PROJECT)): file_hash(p) for p in sorted(files)}


def source_spec(evidence, backbone):
    # Store the label-blind evidence itself so release is reproducible on any worker.
    from .novelty import validate_evidence
    evidence = validate_evidence(evidence if evidence is not None else {})
    return {
        "version": "round11-stage2-v1", "archives": archive_identity(), "archive_receipts": archived_receipts(),
        "sources": source_hashes(), "datasets": DATASETS, "backbone": backbone,
        "libraries": {p: importlib.metadata.version(p) for p in
                      ("torch", "transformers", "safetensors", "numpy", "scipy", "scikit-learn")},
        "deployment_seeds": list(SEEDS), "group_seed": 2026, "probe_folds": 5, "outer_folds": 3,
        "inner_seed": "3026+k", "inner_video_fraction": .10, "microbatch": 4, "accumulation": 8,
        "epochs": 8, "patience": 2, "deployment_epoch": "median role-specific inner best",
        "primary": "dual_7b/plain/U_four", "comparators": ["single_7b/plain/G_cal", "dual_7b/plain/S_static"],
        "interval": {"seed": 2026, "draws": 5000, "unit": "source video", "weight": "clip"},
        "interventions": {"gate_shuffle": 20, "av_swap": 5},
        "v1_metadata_sha256": file_hash(V1_METADATA), "novelty_evidence": evidence,
    }


def open_protocol(expected=None, evidence=None):
    previous_backbone = None
    cached_stats = None
    if ROOT.is_symlink():
        raise ValueError("Stage 2 output root is a symlink")
    if expected is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("A full lowercase protocol SHA-256 is required")
        root = ROOT / expected
        if root.is_symlink() or (root / "protocol.json").is_symlink():
            raise ValueError("Invalid protocol path")
        saved = read(root / "protocol.json")
        if fingerprint(saved) != expected:
            raise ValueError("Damaged protocol manifest")
        evidence = saved["novelty_evidence"]
        previous_backbone = saved["backbone"]
        hints = root / "backbone_stat_cache.json"
        if hints.is_file() and not hints.is_symlink():
            cached_stats = read(hints)
    backbone, stats = _backbone(previous_backbone, cached_stats)
    spec = source_spec(evidence, backbone)
    digest = fingerprint(spec)
    if expected is not None and digest != expected:
        raise ValueError("Stage 2 code or inputs changed since lock")
    root = ROOT / digest
    if root.is_symlink():
        raise ValueError("Unexpected protocol root")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "protocol.json"
    if not manifest.exists():
        write_json(manifest, spec)
    if fingerprint(read(manifest)) != digest:
        raise ValueError("Persisted protocol identity mismatch")
    if stats != cached_stats:
        write_json(root / "backbone_stat_cache.json", stats)
    return root
