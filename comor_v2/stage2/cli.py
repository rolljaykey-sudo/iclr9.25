"""Command-line orchestration for the staged validation and explicit test release."""
import argparse
from pathlib import Path

from . import protocol
from .pipeline import drain, graph, phase_keys, receipt, run_task


def main(command, argv=None):
    parser = argparse.ArgumentParser(description=f"Round 11 Stage 2 {command}")
    if command == "lock":
        parser.add_argument("--novelty-evidence", type=Path, help="Optional provenance-only JSON crosswalk")
        args = parser.parse_args(argv)
        root = protocol.open_protocol(evidence=protocol.read(args.novelty_evidence) if args.novelty_evidence else None)
        (root / "logs").mkdir(exist_ok=True)
        print(root.name)
        return
    parser.add_argument("--protocol", required=True, help="Full Stage 2 SHA-256 from lock_s2.py")
    if command != "aggregate":
        parser.add_argument("--dataset", choices=protocol.DATASETS)
    parser.add_argument("--unlock-test", action="store_true")
    if command == "worker":
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--task", choices=graph())
        group.add_argument("--phase", choices=("prepare", "preflight", "valid", "release-labels", "test"))
    args = parser.parse_args(argv)
    root = protocol.open_protocol(args.protocol)
    if command == "aggregate":
        if args.unlock_test:
            drain(root, ["summary_test", "four_dataset"], unlock_test=True)
        else:
            drain(root, ["summary"])
        return
    if command == "prepare":
        phase = "release-labels" if args.unlock_test else "prepare"
    elif command == "eval":
        if not args.unlock_test:
            raise PermissionError("Use --unlock-test for the one-shot test release")
        # Release only the M vectors, once per dataset, before GPU evaluation.
        labels = phase_keys("release-labels", args.dataset)
        for key in labels:
            if not receipt(root, key).is_file():
                drain(root, [key], unlock_test=True)
        phase = "test"
    elif args.task:
        if args.dataset and not args.task.startswith(args.dataset + "/"):
            raise ValueError("Task differs from requested dataset")
        if not run_task(root, args.task, unlock_test=args.unlock_test):
            raise RuntimeError(f"Another worker owns {args.task}")
        return
    else:
        phase = args.phase
    drain(root, phase_keys(phase, args.dataset), unlock_test=args.unlock_test)
