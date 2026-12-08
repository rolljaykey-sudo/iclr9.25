from _env_s16b import configure

if __name__=="__main__":
    configure()
    import signal

    def stop(signum, frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM,stop)
    from comor_v2.stage16b.cli import main
    main("worker")
