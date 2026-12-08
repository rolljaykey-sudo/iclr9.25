"""Run Step A pilots, lock a recipe, confirm matched seeds, or release the final test."""
from _stage15_environment import local_runtime15

local_runtime15()
import argparse

from comor_v2 import stage15_io as io
from comor_v2.runtime import DEFAULT_BACKBONE
from comor_v2.stage15_run import make_recipe, run_cell, unlock_base


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=io.DATASETS, help="Default: both datasets")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--phase", choices=("screen","confirm","text"), default="screen")
    actions.add_argument("--lock-recipe", action="store_true")
    actions.add_argument("--unlock-test", "--eval-test", action="store_true", dest="unlock_test",
                         help="Final evaluation of the locked recipe after all three G checkpoints exist")
    parser.add_argument("--seed", type=int, choices=io.SEEDS)
    parser.add_argument("--variant", choices=("G","T"), default="G", help="Final evaluation variant")
    parser.add_argument("--mode", choices=io.MODES, help="Optional screen filter")
    parser.add_argument("--head", choices=io.HEADS, help="Optional screen filter")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    args = parser.parse_args(argv)
    if (args.mode or args.head) and (args.phase!="screen" or args.unlock_test or args.lock_recipe):
        parser.error("--mode/--head only filter the screening matrix")
    if args.phase=="screen" and not (args.lock_recipe or args.unlock_test) and args.seed not in (None,1111):
        parser.error("The screening seed is 1111")
    if args.variant != "G" and not args.unlock_test:
        parser.error("Use --phase text to train T; --variant is for final evaluation")
    datasets = (args.dataset,) if args.dataset else io.DATASETS
    for dataset in datasets:
        if args.lock_recipe:
            print(dataset, io.lock_winner(dataset)["recipe"], flush=True)
        elif args.unlock_test:
            for seed in (args.seed,) if args.seed else io.SEEDS:
                print(dataset, seed, unlock_base(dataset, seed, args.variant, backbone=args.backbone), flush=True)
        elif args.phase == "screen":
            for mode in (args.mode,) if args.mode else io.MODES:
                for head in (args.head,) if args.head else io.HEADS:
                    result = run_cell(dataset, make_recipe(mode, head), 1111, backbone=args.backbone)
                    print(dataset, mode, head, 1111, result, flush=True)
        else:
            recipe = io.locked_recipe(dataset)["recipe"]
            variant = "T" if args.phase=="text" else "G"
            for seed in (args.seed,) if args.seed else io.SEEDS:
                print(dataset, variant, seed, run_cell(dataset, recipe, seed, variant,
                                                       backbone=args.backbone), flush=True)


if __name__ == "__main__":
    main()
