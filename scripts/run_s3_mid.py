#!/usr/bin/env python3
"""Path A (Mid-Stack 14..17 A/V Injection) CLI runner."""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("shared_mid14", "split14_mid14", "split4_mid14"), default="shared_mid14")
    parser.add_argument("--datasets", default="mosi,sims")
    args = parser.parse_args()
    from comor_v2.stage3_mid.runner import configure_mode, run_worker
    configure_mode(args.mode, tuple(d.strip() for d in args.datasets.split(",") if d.strip()))
    run_worker()
