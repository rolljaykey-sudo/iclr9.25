from _environment_stage16 import configure

if __name__ == "__main__":
    configure()
    import signal

    def stop(signum, frame):
        # Unwind outstanding O_EXCL claims before the Slurm allocation ends.
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    from comor_v2.stage16_cli import main
    main("worker")
