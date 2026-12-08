"""Registered task DAG, exclusive GPFS claims and integrity-checked release."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from . import protocol as p


@dataclass(frozen=True)
class Task:
    key: str
    action: str
    phase: str
    ds: str = ""
    bb: str = ""
    variant: str = ""
    split: str = ""
    index: int = 0
    parents: tuple = ()


def graph():
    tasks = {}

    def add(key, action, phase, ds="", bb="", variant="", split="", index=0, parents=()):
        tasks[key] = Task(key, action, phase, ds, bb, variant, split, index, tuple(parents))
        return key

    for phase, cells in (("3a", p.PHASE_A), ("3b", p.PHASE_B)):
        decision = ("summary-valid/3a",) if phase == "3b" else ()
        terminals = []
        for ds in dict.fromkeys(cell[0] for cell in cells):
            train = add(f"{ds}/prepare/train", "prepare", phase, ds, split="train", parents=decision)
            valid = add(f"{ds}/prepare/valid", "prepare", phase, ds, split="valid", parents=decision)
            probe = add(f"{ds}/probe/train", "probe", phase, ds, split="train", parents=[train])
            add(f"{ds}/probe/valid", "probe", phase, ds, split="valid", parents=[valid, probe])
        for ds, bb, var in cells:
            key = f"{ds}/{bb}/{var}"
            args = phase, ds, bb, var
            pre = add(key + "/preflight", "preflight", *args, parents=decision)
            folds = [add(f"{key}/oof/{i}", "oof", *args, index=i, parents=[pre, f"{ds}/prepare/train"])
                     for i in range(5)]
            fits = add(key + "/readout", "readout", *args, parents=[f"{ds}/probe/train", *folds])
            deploys = []
            for seed in p.SEEDS:
                dep = add(f"{key}/deploy/{seed}", "deploy", *args, index=seed,
                          parents=[*folds, f"{ds}/prepare/valid"])
                deploys.append(dep)
                terminals.append(add(f"{key}/evaluate/valid/{seed}", "evaluate", *args, "valid", seed,
                                     [dep, fits, f"{ds}/probe/valid"]))
            if var == "Full":
                terminals.append(add(key + "/profile", "profile", *args,
                                     parents=[*deploys, fits, f"{ds}/probe/valid"]))
        add("summary-valid/" + phase, "summary", phase, split="valid", parents=[*decision, *terminals])
    tests = []
    for ds in p.DATASETS:
        prep = add(f"{ds}/prepare/test", "prepare", "release", ds, split="test", parents=["summary-valid/3b"])
        probe = add(f"{ds}/probe/test", "probe", "release", ds, split="test", parents=[prep, f"{ds}/probe/train"])
        for bb in p.BACKBONES:
            key = f"{ds}/{bb}/Full"
            for seed in p.SEEDS:
                tests.append(add(f"{key}/evaluate/test/{seed}", "evaluate", "release", ds, bb, "Full", "test",
                                 seed, [probe, f"{key}/deploy/{seed}", f"{key}/readout"]))
    add("summary-test", "summary", "release", split="test", parents=tests)
    return tasks


TASKS = graph()


def receipt_path(root, key):
    if key not in TASKS:
        raise ValueError(f"Unknown Stage 3 task {key!r}")
    return root / "receipts" / (key + ".json")


def artifacts(root, t):
    ds, split, a = t.ds, t.split, t.action
    if a == "prepare":
        return sorted(q for q in (root / ds / "prepare" / split).rglob("*") if q.is_file())
    if a == "probe":
        directory = root / ds / "probe"
        if split == "train":
            return [directory / name for name in ("train.npz", "manifest.json", "deploy.pt",
                                                  *(f"fold_{i}.pt" for i in range(5)))]
        return [directory / (split + ".npz")]
    if a == "summary":
        phase = "3b" if split == "test" else t.phase
        directory = root / "reports" / phase / split
        return [directory / "summary.json", directory / (split + ".md")]
    cell = p.cell_dir(root, ds, t.bb, t.variant)
    if a == "preflight":
        return [cell / "preflight.json"]
    if a in ("oof", "deploy"):
        directory = p.fit_dir(root, ds, t.bb, t.variant, a, t.index)
        return [directory / n for n in ("checkpoint.pt", "fit.json", "held.npz" if a == "oof" else "valid.npz")]
    if a == "readout":
        return [cell / "readouts" / "fits.json"]
    if a == "profile":
        return [cell / "costs" / "profile.json"]
    if a == "evaluate":
        directory = cell / "evaluation" / split / str(t.index)
        return [directory / "results.json", directory / "predictions.npz"]
    raise ValueError(a)


def artifact_record(root, path):
    if path.resolve() != path or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or unsafe Stage 3 output {path}")
    version = p.stamp(path)
    if not version[0]:
        raise ValueError(f"Empty Stage 3 output {path}")
    return {"sha256": p.file_hash(path), "stat": list(version)}


def verify(root, key, seen=None, *, deep=False):
    seen = {} if seen is None else seen
    if key in seen:
        return seen[key]
    t = TASKS[key]
    record = p.read_json(receipt_path(root, key))
    if record.get("protocol") != root.name or record.get("key") != key:
        raise ValueError(f"Receipt identity mismatch for {key}")
    if {k: verify(root, k, seen, deep=deep) for k in t.parents} != record.get("parents"):
        raise ValueError(f"Changed dependencies of {key}")
    expected = {str(q.relative_to(root)) for q in artifacts(root, t)}
    if not expected or expected != set(record["files"]):
        raise ValueError(f"Artifact set differs for {key}")
    for rel, ref in record["files"].items():
        q = root / rel
        if q.resolve() != q or list(p.stamp(q)) != ref["stat"]:
            raise ValueError(f"Changed artifact {q}")
        if deep and p.file_hash(q) != ref["sha256"]:
            raise ValueError(f"Checksum mismatch {q}")
    seen[key] = p.fingerprint(record)
    return seen[key]


def require_decision(root, phase):
    key = "summary-valid/" + phase
    if not receipt_path(root, key).is_file():
        raise PermissionError(f"Sealed {phase} validation summary required")
    verify(root, key)
    report = p.read_json(artifacts(root, TASKS[key])[0])
    if report.get("passed") is not True:
        raise PermissionError(f"{phase} validation gate did not pass")


def verify_release(root):
    if root.resolve() != root or root.parent != p.OUTPUT or not (root / "protocol.json").is_file():
        raise PermissionError("Explicit unlock requires a locked Stage 3 protocol")
    if p.fingerprint(p.read_json(root / "protocol.json")) != root.name:
        raise PermissionError("Invalid Stage 3 protocol digest")
    require_decision(root, "3b")


def _stale(owner):
    if owner["host"] == socket.gethostname():
        try:
            os.kill(int(owner["pid"]), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
    job = owner.get("job")
    if not job:
        return False
    try:
        proc = subprocess.run(["squeue", "-j", job, "-h"], capture_output=True, text=True,
                              check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode == 0:
        return not proc.stdout.strip()
    return "invalid job id" in proc.stderr.lower()


@contextmanager
def claim(root, key):
    """Hold the inode lock for the lifetime of a claim, including stale-owner replacement."""
    if key not in TASKS:
        raise ValueError(f"Unknown task {key}")
    directory = root / "claims"
    directory.mkdir(parents=True, exist_ok=True)
    stem = key.replace("/", "--")
    marker = directory / (stem + ".claim")
    job = os.getenv("SLURM_JOB_ID")
    owner = {"job": job, "host": socket.gethostname(), "pid": os.getpid(), "token": uuid.uuid4().hex}
    with (directory / (stem + ".lock")).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            if marker.is_file():
                old = p.read_json(marker)
                if not (job and old.get("job") == job) and not _stale(old):
                    yield False
                    return
            p.atomic_json(marker, owner)
            yield True
        finally:
            if marker.exists() and p.read_json(marker).get("token") == owner["token"]:
                marker.unlink()


def execute(root, t, unlock):
    a, ds, bb, var, i, split = t.action, t.ds, t.bb, t.variant, t.index, t.split
    if a == "prepare":
        from .data import prepare
        prepare(root, ds, split, unlock_test=unlock)
    elif a == "probe":
        from .probe import probe_train, probe_infer
        if split == "train":
            probe_train(root, ds)
        else:
            probe_infer(root, ds, split, unlock_test=unlock)
    elif a == "preflight":
        from .preflight import gpu_checks
        p.atomic_json(artifacts(root, t)[0], gpu_checks(bb, var, ds))
    elif a in ("oof", "deploy"):
        from .training import train_fit
        train_fit(root, ds, bb, var, a, i)
    elif a == "readout":
        from .readout import fit_readout
        fit_readout(root, ds, bb, var)
    elif a == "evaluate":
        from .evaluation import evaluate
        evaluate(root, ds, bb, var, i, split, unlock_test=unlock)
    elif a == "profile":
        from .analysis import profile
        profile(root, ds, bb, var)
    elif a == "summary":
        from .analysis import summary
        summary(root, "3b" if split == "test" else t.phase, split, unlock_test=unlock)
    else:
        raise ValueError(a)


def runtime_backbone():
    # Both executables may ultimately be symlinks to the same base Python.
    # The venv prefix, not the executable inode, selects the installed ABI.
    prefix = Path(sys.prefix).resolve()
    for name, exe in p.PYTHONS.items():
        if prefix == Path(exe).parent.parent.resolve():
            return name
    return None


def complete(root, task, unlock=False):
    if task.bb and task.action != "readout" and runtime_backbone() != task.bb:
        raise ValueError(f"{task.key} requires the {task.bb} interpreter")
    if task.phase == "release":
        p.check_split(root, "test", unlock)
    elif task.phase == "3b":
        require_decision(root, "3a")
    with claim(root, task.key) as acquired:
        if not acquired:
            return False
        if receipt_path(root, task.key).is_file():
            verify(root, task.key)
            return True
        seen = {}
        for k in task.parents:
            verify(root, k, seen, deep=task.action == "summary")
        print(f"Starting {task.key}", flush=True)
        execute(root, task, unlock)
        files = {str(q.relative_to(root)): artifact_record(root, q) for q in artifacts(root, task)}
        if not files:
            raise RuntimeError(f"Empty output for {task.key}")
        p.atomic_json(receipt_path(root, task.key), {"protocol": root.name, "key": task.key,
                      "parents": {k: seen[k] for k in task.parents}, "files": files})
        print(f"Published {task.key}", flush=True)
        return True


ACTIONS = {"preflight": {"preflight"}, "prepare-probe": {"prepare", "probe"}, "prepare": {"prepare"},
           "probe": {"probe"}, "train": {"oof", "deploy"}, "readout": {"readout"},
           "evaluate-valid": {"evaluate"}, "profile-latency": {"profile"},
           "summary-valid": {"summary"}, "summary-test": {"summary"}}
COMMANDS = ("lock", "plan", "worker", "phase3a", "phase3b", *ACTIONS, "unlock-test")


def selected(command, phase, backbone=None, dataset=None, variant=None):
    if command in ("phase3a", "phase3b"):
        phase = command[-2:]
    if command in ("unlock-test", "summary-test"):
        phase = "release"
    actions = ACTIONS.get(command)
    cells = p.PHASE_A if phase == "3a" else p.PHASE_B if phase == "3b" else [
        c for c in p.CELLS if c[2] == "Full"]
    matches = [c for c in cells if (not dataset or c[0] == dataset) and
               (not backbone or c[1] == backbone) and (not variant or c[2] == variant)]
    if not matches:
        raise ValueError("No registered cell matches the filters")
    result = []
    for task in TASKS.values():
        if task.phase != phase or actions and task.action not in actions:
            continue
        if task.action == "summary" and command not in ("summary-valid", "summary-test"):
            # Summaries are global operations; per-backbone workers finish independently.
            continue
        if task.bb and (task.ds, task.bb, task.variant) not in matches:
            continue
        if task.ds and task.ds not in {c[0] for c in matches}:
            continue
        result.append(task)
    if not result:
        raise ValueError("No tasks match the requested stage")
    return result


def configure_runtime(root):
    for key, name in (("HF_HOME", "hf"), ("HF_MODULES_CACHE", "hf/modules"), ("TRANSFORMERS_CACHE", "hf/hub"),
                      ("TORCH_HOME", "torch"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda"),
                      ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp")):
        path = root / ".runtime" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def work(root, tasks, unlock):
    remaining = {t.key: t for t in tasks}
    if any(t.phase == "release" for t in tasks):
        p.check_split(root, "test", unlock)
    if any(t.phase == "3b" for t in tasks):
        require_decision(root, "3a")
    while remaining:
        progress, busy = False, False
        seen = {}
        for key, task in list(remaining.items()):
            if receipt_path(root, key).is_file():
                verify(root, key, seen)
            elif not all(receipt_path(root, k).is_file() for k in task.parents):
                continue
            elif not complete(root, task, unlock):
                busy = True
                continue
            del remaining[key]
            progress = True
        if not progress:
            if busy:
                time.sleep(5)
            else:
                absent = sorted({k for t in remaining.values() for k in t.parents
                                 if k not in remaining and not receipt_path(root, k).is_file()})
                raise RuntimeError(f"Missing prerequisite receipts: {absent}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=COMMANDS, default="worker")
    parser.add_argument("--phase", choices=("3a", "3b"), default="3a")
    parser.add_argument("--backbone", choices=p.BACKBONES)
    parser.add_argument("--dataset", choices=p.DATASETS)
    parser.add_argument("--variant", choices=("Shared", "Split", "Full"))
    parser.add_argument("--cpu", action="store_true", help="synthetic CPU preflight, writes no run outputs")
    parser.add_argument("--protocol", help="require a specific protocol digest")
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args(argv)
    if args.unlock_test != (args.command in ("unlock-test", "summary-test")):
        parser.error("test release commands require --unlock-test; validation commands cannot accept it")
    if args.cpu:
        if args.command != "preflight":
            parser.error("--cpu requires preflight")
        with tempfile.TemporaryDirectory(prefix="comor-s3-cpu-") as tmp:
            configure_runtime(Path(tmp))
            from .preflight import cpu_checks
            print(json.dumps(cpu_checks(), indent=2))
        return 0
    if args.command == "plan":
        for t in selected("plan", args.phase, args.backbone, args.dataset, args.variant):
            print(t.key, "<-", ", ".join(t.parents))
        return 0

    def terminate(signum, frame):
        # Unwinding the claim context releases ownership; completed epochs are already durable.
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    backend = runtime_backbone()
    neutral = args.command in ("lock", "summary-valid", "summary-test", "readout", "prepare")
    if not neutral and (backend is None or args.backbone and args.backbone != backend):
        parser.error("this worker must run in the pinned interpreter of the selected backbone")
    root = p.initialize(args.protocol)
    print(f"Stage 3 protocol {root.name}", flush=True)
    if args.command != "lock":
        configure_runtime(root)
        jobs = selected(args.command, args.phase, args.backbone or (None if neutral else backend),
                        args.dataset, args.variant)
        work(root, jobs, args.unlock_test)
        # A single-backbone worker can be the last finisher in a shared graph.
        # Publish the global, backend-independent decision once its entire fan-in exists.
        if args.command in ("worker", "phase3a", "phase3b", "unlock-test"):
            phase = jobs[0].phase
            key = "summary-test" if phase == "release" else "summary-valid/" + phase
            terminal = TASKS[key]
            if all(receipt_path(root, k).is_file() for k in terminal.parents):
                complete(root, terminal, args.unlock_test)
    return 0
