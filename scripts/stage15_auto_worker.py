"""Continuous multi-phase GPU worker for Stage 1.5 (valid-only firewall strictly preserved).

Claims and executes unfinished work in priority order without releasing the GPU between cells:
1. Unfinished Step A screening pilots (seed 1111) for unlocked datasets.
2. For explicitly locked datasets (outputs_stage15/locks/<dataset>.json exists):
   a) G* confirmation seeds (2222, 3333)
   b) 5-fold 7B OOF utility teacher folds (0..4) + automatic cache merge
   c) Paired T* text-only seeds (1111, 2222, 3333)
   d) Step B router fitting & valid-only evaluation (G_cal, P, C across seeds 1111, 2222, 3333)
Never unlocks or touches test labels.
"""
from _stage15_environment import local_runtime15

local_runtime15()

import argparse
import gc
import time
import torch

from comor_v2 import stage15_io as io
from comor_v2 import stage15_router as routing
from comor_v2 import stage15_teacher as teacher
from comor_v2.runtime import DEFAULT_BACKBONE
from comor_v2.stage15_run import Context, make_recipe, run_cell


def _free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_once(datasets, backbone):
    did_work = False
    saw_busy = False

    # 1. Step A screening pilots for datasets not yet locked
    for dataset in datasets:
        if io.lock_path(dataset).is_file():
            continue
        for mode in io.MODES:
            for head in io.HEADS:
                recipe = make_recipe(mode, head)
                directory = io.base_dir(dataset, recipe, 1111, "G")
                if (directory / "complete.json").is_file():
                    continue
                status = run_cell(dataset, recipe, 1111, "G", backbone=backbone)
                print(f"[auto] screen {dataset} {mode}/{head} s1111 -> {status}", flush=True)
                _free_cuda()
                if status == "trained":
                    did_work = True
                elif status == "busy":
                    saw_busy = True

    # 2. Confirmed base + 5-fold teacher + T* + Step B routers for locked datasets
    for dataset in datasets:
        if not io.lock_path(dataset).is_file():
            continue
        lock = io.locked_recipe(dataset)
        recipe = lock["recipe"]

        # 2a. G* confirmation seeds (2222, 3333)
        for seed in (2222, 3333):
            directory = io.base_dir(dataset, recipe, seed, "G")
            if (directory / "complete.json").is_file():
                continue
            status = run_cell(dataset, recipe, seed, "G", backbone=backbone)
            print(f"[auto] confirm G* {dataset} s{seed} -> {status}", flush=True)
            _free_cuda()
            if status == "trained":
                did_work = True
            elif status == "busy":
                saw_busy = True

        # 2b. 5-fold 7B OOF corner-utility teacher
        if not teacher.cache_path(dataset).is_file():
            ctx = Context(dataset, labels=("train",), backbone=backbone)
            for fold in range(teacher.FOLDS):
                fold_dir = teacher._directory(dataset, lock, fold)
                if (fold_dir / "held_predictions.pt").is_file():
                    continue
                status = teacher.build_fold(ctx, lock, fold)
                print(f"[auto] teacher {dataset} fold {fold} -> {status}", flush=True)
                _free_cuda()
                if status == "built":
                    did_work = True
                elif status == "claimed":
                    saw_busy = True
            merge_status = teacher.merge(ctx, lock, require=False)
            print(f"[auto] teacher merge {dataset} -> {merge_status}", flush=True)
            del ctx
            _free_cuda()
            if merge_status == "merged":
                did_work = True
            elif merge_status in ("pending", "claimed"):
                saw_busy = True

        # 2c. Paired T* text-only seeds (1111, 2222, 3333)
        for seed in io.SEEDS:
            directory = io.base_dir(dataset, recipe, seed, "T")
            if (directory / "complete.json").is_file():
                continue
            status = run_cell(dataset, recipe, seed, "T", backbone=backbone)
            print(f"[auto] text T* {dataset} s{seed} -> {status}", flush=True)
            _free_cuda()
            if status == "trained":
                did_work = True
            elif status == "busy":
                saw_busy = True

        # 2d. Step B routers (G_cal, P, C) on valid once G* (3 seeds) + OOF cache are ready
        g_ready = all(
            (io.base_dir(dataset, recipe, s, "G") / "complete.json").is_file()
            for s in io.SEEDS
        )
        if g_ready and teacher.cache_path(dataset).is_file():
            for joint_w in (0.0, 0.1):
                for seed in io.SEEDS:
                    done_seed = all(
                        (routing.run_dir(dataset, v, seed, joint_w) / "valid" / "report.json").is_file()
                        for v in routing.VARIANTS
                    )
                    if done_seed:
                        continue
                    try:
                        scores = routing.fit_and_validate(dataset, seed, joint_w, backbone=backbone)
                        c_mae = scores["C"]["normal"]["selection_mae"]
                        print(f"[auto] router {dataset} s{seed} joint={joint_w} -> C valid MAE={c_mae:.5f}", flush=True)
                        did_work = True
                    except RuntimeError as exc:
                        if "Another worker" in str(exc):
                            print(f"[auto] router {dataset} s{seed} joint={joint_w} -> busy", flush=True)
                            saw_busy = True
                        else:
                            raise
                    finally:
                        _free_cuda()

    return did_work, saw_busy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=io.DATASETS, help="Optional single-dataset filter")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--max-idle-polls", type=int, default=40,
                        help="How many 15s polls to wait on busy upstream dependencies before exiting")
    args = parser.parse_args(argv)
    datasets = (args.dataset,) if args.dataset else io.DATASETS

    idle_polls = 0
    while True:
        did_work, saw_busy = run_once(datasets, args.backbone)
        if did_work:
            idle_polls = 0
            continue
        if saw_busy and idle_polls < args.max_idle_polls:
            idle_polls += 1
            time.sleep(15)
            continue
        print("[auto] All claimable valid-phase tasks finished; exiting cleanly.", flush=True)
        break


if __name__ == "__main__":
    main()
