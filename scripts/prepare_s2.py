"""Stage 2 prepare entry point."""
from _env_s2 import configure

if __name__ == "__main__":
    configure()
    from comor_v2.stage2.cli import main
    main("prepare")
