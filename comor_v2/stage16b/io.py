"""Protocol identities, immutable receipts and exclusive GPFS task ownership."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
from time import monotonic, sleep

from ..runtime import PROJECT, file_hash, fingerprint, write_json
from ..stage16_io import DATASETS, SEEDS, read, source_protocol as archived_protocol

ROOT = PROJECT / "outputs_stage16b"
ARCHIVE = "1665aab924ec484d3c3d518e317f44ca0226b70713b4bd362ca9da25c633d0a5"
AUX = {"0": 0.0, "0.2": 0.2}


def aux_key(value):
    for key, number in AUX.items():
        if float(value) == number:
            return key
    raise ValueError("Choose --aux-vision-weight 0 or 0.2")


def checked(path):
    p = Path(path).resolve()
    if ROOT.is_symlink() or not ROOT.resolve().is_relative_to(PROJECT) or not p.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe Stage 1.6B output: {path}")
    return p


@contextmanager
def claim(path):
    path = checked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        yield False
        return
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(dict(host=socket.gethostname(),pid=os.getpid(),job=os.getenv("SLURM_JOB_ID")),f)
            f.flush()
            os.fsync(f.fileno())
        yield True
    finally:
        path.unlink()


def source_protocol():
    old = fingerprint(archived_protocol())
    if old != ARCHIVE:
        raise ValueError("Stage 1.6A archive fingerprint mismatch")
    files = sorted((PROJECT/"comor_v2"/"stage16b").rglob("*.py"))
    files += sorted((PROJECT/"scripts").glob("*_s16b.py"))
    files.append(PROJECT/"scripts"/"job_s16b_worker.slurm")
    return dict(archive=old, version="causal-dual-readout-1",
                sources={str(p.relative_to(PROJECT)):file_hash(p) for p in files},
                seeds=list(SEEDS),datasets=list(DATASETS),aux_weights=list(AUX.values()),
                folds=5,inner_stop="(k+1)%5",fold_seed="2026+k",
                selection="mean of native-unit text and multimodal validation MAEs",
                label_release="explicit after both complete validation grids and costs")


def open_protocol(expected=None):
    spec = source_protocol()
    digest = fingerprint(spec)
    if expected is not None and expected != digest:
        raise ValueError("Protocol differs from the requested digest")
    root = checked(ROOT/digest)
    dest = checked(root/"protocol.json")
    deadline = monotonic()+60
    while not dest.exists():
        with claim(root/"protocol.claim") as acquired:
            if acquired and not dest.exists():
                write_json(dest,spec)
        if not dest.exists():
            if monotonic()>deadline:
                raise TimeoutError(f"Inspect {root/'protocol.claim'}")
            sleep(.25)
    if read(dest)!=spec:
        raise ValueError("Mismatched persisted protocol")
    return root


def choice_path(root,ds):
    if ds not in DATASETS:
        raise ValueError(ds)
    return checked(root/"locks"/(ds+".json"))


def dependencies(root,key):
    if key in ("summary","summary_test"):
        part = "valid" if key=="summary" else "test"
        return [f"{d}/{part}/{s}" for d in DATASETS for s in SEEDS] + (
            [f"{d}/profile" for d in DATASETS] if part=="valid" else [])
    parts = key.split("/")
    if len(parts) not in (2,3) or parts[0] not in DATASETS:
        raise ValueError(f"Unknown work item {key}")
    ds,role = parts[:2]
    tail = parts[2] if len(parts)==3 else None
    if role=="preflight" and tail in AUX:
        return []
    if role=="pilot" and tail in AUX:
        return [f"{ds}/preflight/{tail}"]
    if role=="lock" and tail is None:
        key_aux = aux_key(read(choice_path(root,ds))["aux_vision_weight"])
        return [f"{ds}/pilot/{key_aux}"]
    if role in ("inner","refit") and tail in tuple(map(str,range(5))):
        return [f"{ds}/lock"] if role=="inner" else [f"{ds}/inner/{tail}"]
    if role=="deploy" and tail in ("2222","3333"):
        return [f"{ds}/lock"]
    if role=="merge" and tail is None:
        return [f"{ds}/refit/{k}" for k in range(5)]
    if role=="fit" and tail is None:
        return [f"{ds}/merge"]
    if role=="profile" and tail is None:
        return [f"{ds}/fit", f"{ds}/lock"]
    if role=="valid" and tail in tuple(map(str,SEEDS)):
        return [f"{ds}/fit", f"{ds}/lock" if tail=="1111" else f"{ds}/deploy/{tail}"]
    if role=="test" and tail in tuple(map(str,SEEDS)):
        return ["summary"]
    raise ValueError(f"Unknown work item {key}")


def receipt(root,key):
    path = Path(key)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(key)
    return checked(root/"receipts"/(key+".json"))


def seal(root,key,files):
    root = checked(root)
    paths = [checked(p) for p in files]
    if not paths or len(set(paths))!=len(paths):
        raise ValueError(f"Missing or duplicate outputs: {key}")
    obj = dict(key=key,protocol=root.name,
               files={str(p.relative_to(root)):file_hash(p) for p in paths},
               parents={k:file_hash(receipt(root,k)) for k in dependencies(root,key)})
    write_json(receipt(root,key), dict(obj,checksum=fingerprint(obj)))


def verify(root,key,seen=None):
    if seen is None:
        seen=set()
    if key in seen:
        return
    row=read(receipt(root,key))
    ch=row.pop("checksum")
    parents=dependencies(root,key)
    if (ch!=fingerprint(row) or row["protocol"]!=root.name or row["key"]!=key
            or not row["files"] or set(parents)!=set(row["parents"])):
        raise ValueError(f"Invalid receipt: {key}")
    for parent in parents:
        if file_hash(receipt(root,parent))!=row["parents"][parent]:
            raise ValueError(f"Changed prerequisite: {parent}")
        verify(root,parent,seen)
    for rel,sha in row["files"].items():
        p=checked(root/rel)
        if not p.is_relative_to(root) or file_hash(p)!=sha:
            raise ValueError(f"Changed artifact: {p}")
    seen.add(key)


def require_release(root,dataset,unlock_test=False):
    if unlock_test is not True or root is None or dataset not in DATASETS:
        raise PermissionError("A completed validation protocol and explicit --unlock-test are required")
    root=checked(root)
    spec=read(root/"protocol.json")
    if fingerprint(spec)!=root.name or spec!=source_protocol():
        raise ValueError("Validation protocol/code/archive identity changed")
    verify(root,"summary")
    if not read(root/"summary.json")["complete"]:
        raise ValueError("Incomplete validation summary")
