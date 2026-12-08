"""Print the 26 planned Stage 1 cells as TSV for the external job controller."""
import argparse
import csv
import sys


def cells(mode="lora"):
    for dataset in ("mosi", "sims"):
        for seed in (1111, 2222, 3333):
            for variant in ("T", "G", "P", "C"):
                yield dataset, variant, seed, mode
        yield dataset, "C_post", 1111, mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-mode", choices=("lora", "frozen"), default="lora")
    parser.add_argument("--index", type=int, choices=range(26), help="Print one zero-based row without a header")
    args = parser.parse_args()
    rows = list(cells(args.backbone_mode))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if args.index is None:
        writer.writerow(("DATASET", "VARIANT", "SEED", "BACKBONE_MODE"))
        writer.writerows(rows)
    else:
        writer.writerow(rows[args.index])
