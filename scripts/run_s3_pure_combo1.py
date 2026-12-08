#!/usr/bin/env python3
"""Verify the two probes and pure readouts on frozen Mid14+Split4 endpoints."""
import argparse
import os
from pathlib import Path
import sys


def main():
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from comor_v2.stage3_pure import datasets_arg
    from comor_v2.stage3_pure.eval_combo1 import run_combo1
    from comor_v2.stage3.training import _device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=datasets_arg, default="mosi,mosei,sims,simsv2")
    args = parser.parse_args()
    run_combo1(args.datasets, _device())


if __name__ == "__main__":
    main()
