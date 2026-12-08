"""Run Stage 2 CPU tests including the two real read-only fingerprint checks."""
import os
from pathlib import Path
import tempfile
import unittest

from _env_s2 import configure


if __name__ == "__main__":
    configure()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="comor-s2-test-") as tmp:
        for name in ("HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME"):
            os.environ[name] = str(Path(tmp) / name)
        folder = Path(__file__).resolve().parents[1] / "tests"
        suite = unittest.defaultTestLoader.discover(str(folder), pattern="test_s2_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() and result.testsRun else 1)
