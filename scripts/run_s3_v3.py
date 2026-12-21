#!/usr/bin/env python3
"""Claim grouped train and official validation tasks for CoMoR-OnePass v3."""
import argparse
import os
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import gc
    import torch
    from comor_v2.stage3.training import _device
    from comor_v2.stage3_v3 import datasets_arg
    from comor_v2.stage3_v3 import runner

    orig_run_task = runner._run_task

    def _clean_run_task(key, device):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return orig_run_task(key, device)
        finally:
            gc.collect()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

    runner._run_task = _clean_run_task

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=datasets_arg, default="mosi,sims,simsv2,mosei")
    args = parser.parse_args()
    runner.run_worker(args.datasets, _device())


if __name__ == "__main__":
    main()
