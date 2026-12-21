import os, tempfile
from pathlib import Path
import numpy as np
from onepass_paths import OUTPUT
from comor_v2.data import _native_labels
from comor_v2.stage2.prepare import CACHE_SCHEMA, _split
from comor_v2.stage3 import data as s3data, protocol
PREP_ROOT = OUTPUT / 'outputs_stage3_mid/prepared_4ds'

def prepare_test_split(ds: str) -> s3data._ReleasedPart:
    spec = protocol.DATASETS[ds]
    raw = Path(spec["path"]).resolve()
    if protocol.file_hash(raw) != spec["sha256"]:
        raise ValueError(f"Raw archive SHA256 mismatch for {ds}: {raw}")
    identity = {
        "dataset": ds,
        "split": "test",
        "raw_path": str(raw),
        "registered_sha256": spec["sha256"],
        "raw_stat": s3data._stat(raw),
        "schema": CACHE_SCHEMA,
    }
    dest = PREP_ROOT / ds / "prepare" / "test"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            staging = Path(td) / "bundle"
            staging.mkdir()
            with raw.open("rb", buffering=0) as stream:
                part = s3data._selected(stream, "test")
                labels = _native_labels(part, len(part["id"]), spec["scale"], "test")
                info = _split(staging / "test", part, "test", spec)
                np.save(staging / "test" / "M.npy", labels)
            meta = {
                "schema": CACHE_SCHEMA,
                "splits": {"test": info},
                "raw_path": str(raw),
                "audio_dim": spec["audio_dim"],
                "vision_dim": spec["vision_dim"],
                "scale": spec["scale"],
                "registered_sha256": spec["sha256"],
            }
            protocol.atomic_json(staging / "manifest.json", meta)
            note = {"identity": identity, "archive": None, "rows": info["rows"]}
            protocol.atomic_json(staging / "source.json", note)
            os.replace(staging, dest)
    return s3data._ReleasedPart(dest, "test", "G")


def open_test_view(ds: str, view: str) -> s3data._ReleasedPart:
    return s3data._ReleasedPart(PREP_ROOT / ds / "prepare" / "test", "test", view)


