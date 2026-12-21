"""Stage 1.5 artifact boundaries, exclusive filesystem claims and validation-only recipe selection."""
import onepass_paths as paths
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import socket

import torch

from .runtime import PROJECT, atomic_target, file_hash, fingerprint, write_json

ROOT = paths.OUTPUT / "outputs_stage15"
MODES = ("lora_full", "frozen", "lora_top8")
HEADS = ("scalar", "hl_gauss")
SEEDS = (1111, 2222, 3333)
DATASETS = ("mosi", "sims")


def checked(path):
    path = Path(path).resolve()
    if not ROOT.resolve().is_relative_to(PROJECT) or ROOT.is_symlink():
        raise ValueError("Unsafe Stage 1.5 output root")
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Output must be inside {ROOT}: {path}")
    return path


def atomic_save(path, obj):
    with atomic_target(checked(path)) as tmp:
        torch.save(obj, tmp)


@contextmanager
def claim(path):
    """One owner per path across nodes. A killed process leaves its owner record for recovery."""
    path = checked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        yield False
        return
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(),
                       "slurm_job": os.environ.get('SLURM_JOB_ID', 'local')}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        yield True
    finally:
        path.unlink()


def read(path):
    return json.loads(checked(path).read_text(encoding="utf-8"))


def base_dir(dataset, recipe, seed, variant="G"):
    if (dataset not in DATASETS or recipe["mode"] not in MODES or recipe["head"] not in HEADS
            or variant not in ("G", "T") or seed not in SEEDS):
        raise ValueError("Invalid Stage 1.5 run identity")
    return checked(ROOT / "step_a" / dataset / recipe["mode"] / recipe["head"] / variant / f"seed_{seed}")


def recipe_key(dataset, recipe, sources):
    return fingerprint({"dataset": dataset, "recipe": recipe, "sources": sources})


def check_base(dataset, recipe, seed, variant="G"):
    run = base_dir(dataset, recipe, seed, variant)
    obj = read(run / "complete.json")
    if ((obj["dataset"], obj["variant"], obj["seed"], obj["recipe"]) != (dataset, variant, seed, recipe)
            or obj["recipe_key"] != recipe_key(dataset, recipe, obj["sources"])
            or file_hash(run / "best_valid_mae.pt") != obj["checkpoint_sha256"]):
        raise ValueError(f"Invalid checkpoint or completion record in {run}")
    return obj


def lock_path(dataset):
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    return checked(ROOT / "locks" / f"{dataset}.json")


def locked_recipe(dataset):
    lock = read(lock_path(dataset))
    pilot = check_base(dataset, lock["recipe"], 1111)
    if (lock["dataset"] != dataset or lock["recipe_key"] != recipe_key(dataset, lock["recipe"], lock["sources"])
            or lock["recipe_key"] != pilot["recipe_key"] or lock["pilot_sha256"] != pilot["checkpoint_sha256"]
            or lock["teacher_epochs"] != pilot["best_epoch"]):
        raise ValueError("Locked recipe does not match pilot")
    return lock


def lock_winner(dataset):
    path = lock_path(dataset)
    with claim(path.with_suffix(".claim")) as acquired:
        if not acquired:
            raise RuntimeError("Recipe selection is in progress")
        if path.is_file():
            return locked_recipe(dataset)
        pilots = []
        for mode in MODES:
            for head in HEADS:
                directory = base_dir(dataset, {"mode":mode, "head":head}, 1111)
                info = read(directory / "complete.json")
                pilot = check_base(dataset, info["recipe"], 1111)
                if (pilot["recipe"]["mode"], pilot["recipe"]["head"]) != (mode, head):
                    raise ValueError("Pilot path disagrees with recipe")
                pilots.append(pilot)
        common = {fingerprint([p["sources"], {k:v for k,v in p["recipe"].items()
                                              if k not in ("mode", "head")}]) for p in pilots}
        if len(common) != 1 or not all(math.isfinite(p["best_valid_mae"]) for p in pilots):
            raise ValueError("Six finite validation scores from the same protocol are required")
        winner = min(pilots, key=lambda p: p["best_valid_mae"])
        lock = {k:winner[k] for k in ("dataset", "recipe", "recipe_key", "sources")}
        lock.update(pilot_sha256=winner["checkpoint_sha256"], teacher_epochs=winner["best_epoch"],
                    criterion="minimum unrounded validation MAE",
                    pilot_scores={p["recipe"]["mode"]+"/"+p["recipe"]["head"]: p["best_valid_mae"]
                                  for p in pilots})
        write_json(path, lock)
        return lock


def require_confirmed(dataset):
    lock = locked_recipe(dataset)
    for seed in SEEDS:
        run = check_base(dataset, lock["recipe"], seed)
        if run["recipe_key"] != lock["recipe_key"]:
            raise ValueError("Confirmation seed uses a different input or model protocol")
    return lock
