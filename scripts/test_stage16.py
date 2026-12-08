"""Run legacy and new CPU tests in a private checkout, including installed probe-cache tests."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from _environment_stage16 import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    configure()
    project = Path(__file__).resolve().parents[1]
    runtime = project/"outputs_stage16"/".runtime"
    logfile = runtime/"unittest.log"
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        checkout = Path(tmp)/"CoMoR_v2"
        for tree in ("comor_v2","tests","scripts"):
            shutil.copytree(project/tree,checkout/tree,ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        cache = checkout/"outputs"/"cache"
        cache.mkdir(parents=True)
        for dataset in ("mosi","sims"):
            name = f"oof_cache_{dataset}.pt"
            shutil.copyfile(project/"outputs"/"cache"/name,cache/name)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(checkout))
        with logfile.open("w") as log:
            result = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                                    cwd=checkout,env=env,stdout=log,stderr=subprocess.STDOUT)
        print(logfile.read_text())
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
