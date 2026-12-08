"""Run the entire CPU suite in a disposable checkout under outputs_stage16b."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from _env_s16b import configure


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    configure()
    project=Path(__file__).resolve().parents[1]
    runtime=project/"outputs_stage16b"/".runtime"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        copy=Path(tmp)/"CoMoR_v2"
        for name in ("scripts","comor_v2","tests"):
            shutil.copytree(project/name,copy/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        cache=copy/"outputs"/"cache"
        cache.mkdir(parents=True)
        for d in ("mosi","sims"):
            filename=f"oof_cache_{d}.pt"
            shutil.copyfile(project/"outputs"/"cache"/filename,cache/filename)
        env["PYTHONPATH"]=str(copy)
        log=runtime/"unittest.log"
        with log.open("w") as stream:
            result=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                                  cwd=copy,env=env,stdout=stream,stderr=subprocess.STDOUT)
        print(log.read_text())
        if result.returncode:
            return result.returncode
    subprocess.run([sys.executable,"-B","-c",
        "from comor_v2.stage16_io import source_protocol; from comor_v2.runtime import fingerprint; "
        "assert fingerprint(source_protocol()) == '1665aab924ec484d3c3d518e317f44ca0226b70713b4bd362ca9da25c633d0a5'"],
        env=dict(env,PYTHONPATH=str(project)),cwd=project,check=True)
    print("Stage 1.6A sealed protocol fingerprint verified.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
