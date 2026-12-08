"""Immutable inputs, content-addressed run roots and hash-verified GPFS task receipts."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
from time import monotonic, sleep

from . import stage15_io as legacy
from .runtime import PROJECT, DEFAULT_OUTPUT, base_identity, file_hash, fingerprint, write_json

ROOT = PROJECT / "outputs_stage16"
DATASETS = ("mosi", "sims")
SEEDS = (1111, 2222, 3333)
PAIRED = dict(zip(SEEDS, (2222, 3333, 1111)))

def checked(path):
    p = Path(path).resolve()
    if ROOT.is_symlink() or not ROOT.resolve().is_relative_to(PROJECT) or not p.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe Stage 1.6 output path: {path}")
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
        with os.fdopen(fd, "w") as f:
            json.dump(dict(host=socket.gethostname(), pid=os.getpid(), slurm=os.getenv("SLURM_JOB_ID")), f)
            f.flush()
            os.fsync(f.fileno())
        yield True
    finally:
        path.unlink()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def source_protocol():
    """Bind immutable upstream files. Only official validation exports enter this inventory."""
    sources = sorted((PROJECT/"comor_v2").glob("*.py"))
    sources += sorted((PROJECT/"scripts").glob("*stage16*.py"))
    sources += [PROJECT/"scripts"/"job_stage16_worker.slurm"]
    files = {str(p.relative_to(PROJECT)): file_hash(p) for p in sources}
    for dataset in DATASETS:
        locked = legacy.require_confirmed(dataset)
        assets = [legacy.lock_path(dataset), DEFAULT_OUTPUT/"cache"/f"oof_cache_{dataset}.pt",
                  legacy.ROOT/"cache"/f"oof_7b_utility_{dataset}.pt"]
        for k in range(5):
            assets.append(legacy.ROOT/dataset/"teacher"/locked["recipe_key"]/f"fold_{k}"/"held_predictions.pt")
        for seed in SEEDS:
            for variant in ("G","T"):
                base = legacy.base_dir(dataset,locked["recipe"],seed,variant)
                done = legacy.check_base(dataset,locked["recipe"],seed,variant)
                if done["recipe_key"] != locked["recipe_key"]:
                    raise ValueError("Mismatched deployed expert")
                assets.extend([base/"complete.json", base/"valid"/"normal_predictions.csv"])
                files[str((base/"best_valid_mae.pt").relative_to(PROJECT))] = done["checkpoint_sha256"]
                if variant == "G":
                    ref = base/"valid"/"g_reference.csv"
                    if file_hash(ref) != done["reference_sha256"]:
                        raise ValueError(f"Damaged validation reference {ref}")
                    assets.append(ref)
        files.update({str(p.relative_to(PROJECT)): file_hash(p) for p in assets})
    encoders = {d:json.loads(json.dumps(base_identity(os.environ[f"STAGE16_TEXT_ENCODER_{d.upper()}"])))
                for d in DATASETS if os.getenv(f"STAGE16_TEXT_ENCODER_{d.upper()}")}
    return {"version": "stage16A-1", "files":files, "online_text_encoders":encoders,
            "datasets":list(DATASETS), "seeds":list(SEEDS),
            "inner_fold":"(k+1)%5", "T1_seed":"2026+k", "T2_seed":"12026+k", "G_oof":"stage15_valid_pilot",
            "tracks":["plain","safe"], "gate_permutations":20, "av_permutations":5,
            "profile":{"warmup":10,"repeats":50,"batches":[1,4]},
            "validation_goals":{"mosi":{"static_gain":.010,"shuffle_gain":.005},
                                "sims":{"static_gain":.005,"shuffle_gain":.003}}}

def open_protocol(expected=None):
    spec = source_protocol()
    digest = fingerprint(spec)
    if expected is not None and expected != digest:
        raise ValueError("Requested protocol differs from current input or code hashes")
    root = checked(ROOT/digest)
    path = checked(root/"protocol.json")
    deadline = monotonic() + 60
    while not path.is_file():
        with claim(root/"protocol.claim") as acquired:
            if acquired and not path.exists():
                write_json(path,spec)
        if not path.exists():
            if monotonic() >= deadline:
                raise TimeoutError(f"Protocol initialization stalled; inspect {root/'protocol.claim'}")
            sleep(.2)
    if read(path) != spec:
        raise ValueError("Protocol hash mismatch")
    return root

def dependencies(key):
    if key == "summary_test":
        return [f"{d}/test/{s}" for d in DATASETS for s in SEEDS]
    if key == "summary":
        return [f"{d}/valid/{s}" for d in DATASETS for s in SEEDS]+[f"{d}/profile" for d in DATASETS]
    parts = key.split("/")
    if len(parts)<2 or parts[0] not in DATASETS:
        raise ValueError(f"Unknown task {key}")
    d,k = parts[:2]
    if k in ("inner","T1","T2") and len(parts)==3 and parts[2] in tuple(map(str,range(5))):
        return [] if k=="inner" else [f"{d}/inner/{parts[2]}"]
    if k=="merge" and len(parts)==2:
        return [f"{d}/{v}/{i}" for i in range(5) for v in ("T1","T2")]
    if k=="fit" and len(parts)==2:
        return [f"{d}/merge"]
    if k=="profile" and len(parts)==2:
        return [f"{d}/fit"]
    if k in ("valid","test") and len(parts)==3 and parts[2] in tuple(map(str,SEEDS)):
        return [f"{d}/fit"] if k=="valid" else ["summary"]
    raise ValueError(f"Unknown task {key}")

def receipt(root,key):
    dependencies(key)
    return checked(root/"receipts"/(key+".json"))

def seal(root,key,outputs):
    if not outputs:
        raise ValueError(f"No outputs for {key}")
    root = checked(root)
    assets = {}
    for path in outputs:
        path = checked(path)
        name = str(path.relative_to(root))
        if not path.is_file() or name in assets:
            raise ValueError(f"Missing or duplicated output {name}")
        assets[name] = file_hash(path)
    value = {"key":key, "protocol":root.name, "files":assets,
             "parents":{k:file_hash(receipt(root,k)) for k in dependencies(key)}}
    value["checksum"] = fingerprint(value)
    write_json(receipt(root,key),value)

def verify(root,key,seen=None):
    seen = set() if seen is None else seen
    if key in seen:
        return
    obj = read(receipt(root,key))
    checksum = obj.pop("checksum")
    parents = dependencies(key)
    if (obj["key"]!=key or obj["protocol"]!=root.name or fingerprint(obj)!=checksum or not obj["files"]
            or set(obj["parents"])!=set(parents)):
        raise ValueError(f"Invalid completion record for {key}")
    for parent in parents:
        if file_hash(receipt(root,parent)) != obj["parents"][parent]:
            raise ValueError(f"Changed prerequisite {parent}")
        verify(root,parent,seen)
    for rel,digest in obj["files"].items():
        path = checked(root/rel)
        if not path.is_relative_to(root) or file_hash(path)!=digest:
            raise ValueError(f"Changed output {key}/{rel}")
    seen.add(key)

def require_release(root,dataset,unlock_test=False):
    if unlock_test is not True or dataset not in DATASETS or root is None:
        raise PermissionError("Explicit --unlock-test required")
    spec = read(checked(root/"protocol.json"))
    if fingerprint(spec)!=root.name or spec!=source_protocol():
        raise ValueError("Code or upstream files changed since validation")
    verify(root,"summary")
