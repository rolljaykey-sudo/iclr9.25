#!/usr/bin/env python3
"""Claim independent train/OOF/validation tasks on the local worker's GPU."""
import argparse
from contextlib import contextmanager
import errno
import fcntl
import os
from pathlib import Path
import sys


@contextmanager
def _cluster_claim(path, *, blocking=False):
    """POSIX F_SETLK byte-range lock propagated cluster-wide across GPFS nodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.lockf(lock.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except OSError as exc:
            if not blocking and exc.errno in (errno.EACCES, errno.EAGAIN):
                yield False
                return
            raise
        try:
            yield True
        finally:
            fcntl.lockf(lock.fileno(), fcntl.LOCK_UN)


def main():
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import comor_v2.stage3_pure as stage3_pure
    import comor_v2.stage3_pure.eval_combo1 as eval_combo1
    import comor_v2.stage3_pure.runner as runner
    stage3_pure.claim = _cluster_claim
    eval_combo1.claim = _cluster_claim
    runner.claim = _cluster_claim
    from comor_v2.stage3_pure import datasets_arg
    from comor_v2.stage3_pure.runner import run_worker
    from comor_v2.stage3.training import _device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=datasets_arg, default="mosi,sims,simsv2,mosei")
    args = parser.parse_args()
    run_worker(args.datasets, _device())


if __name__ == "__main__":
    main()
