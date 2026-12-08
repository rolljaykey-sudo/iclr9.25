#!/usr/bin/env python3
"""Rebuild conflict strata from an already completed CH-SIMS test export."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    from scripts._environment import local_runtime
    local_runtime()

from comor_v2.posthoc import report_sims


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run_dir/"evaluation.json").read_text())
    if meta["dataset"] != "sims":
        parser.error("Expected a completed CH-SIMS run")
    report_sims(args.data, args.run_dir/"test", meta["shuffles"])


if __name__ == "__main__":
    main()
