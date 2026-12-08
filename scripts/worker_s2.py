"""Work on one Stage 2 task or drain a resource-specific queue."""
import signal

from _env_s2 import configure


def terminate(signum, frame):
    # Unwind TemporaryDirectory and claim finally blocks before the batch deadline.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    configure()
    from comor_v2.stage2.cli import main
    main("worker")
