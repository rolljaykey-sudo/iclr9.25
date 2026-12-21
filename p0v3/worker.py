"""Finite work queue with one GPU per independent fit and nonblocking filesystem claims."""
import onepass_paths as paths
import sys
import os
import gc
import time
import traceback
import errno
import importlib
import subprocess
import socket
from pathlib import Path

if __name__=='__main__':
    output=paths.OUTPUT/'outputs_p0v3'
    if (output/'pause').exists() and (output/'verified.json').exists():
        print('All scoped P0 experiments are complete. Skipping GPU initialization.',flush=True)
        raise SystemExit(0)

import torch
from comor_v2.stage3.training import _device
from .common import *
from .fit import fit
from .scope import KEEP
DATA = KEEP


def jobs():
    if (ROOT/'assessment.ready').exists():
        for a in ARCH:
            for d in DATA:
                if all((folder((a,d,'deploy' if i in SEEDS else 'oof',i))/'fit.json').exists()
                       for i in (*SEEDS,*range(5))):
                    yield (a,d,'assess',0)
    for job in keys():
        if job[1] not in KEEP:
            continue
        if job[0].startswith('B') and not (ROOT/'ensemble.ready').exists():
            continue
        yield job


def run_claimed(job,device):
    for attempt in range(5):
        try:
            if job[2]=='assess':
                return importlib.import_module('p0v3.assess').run(job,device)
            return fit(job,device)
        except OSError as error:
            if error.errno!=errno.EDQUOT or attempt==4:
                raise
            print(time.ctime(),'quota reached, will resume',job,attempt+1,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(120)
        if (folder(job)/'fit.json').is_file():
            return


def once(device):
    for job in jobs():
        name='-'.join(map(str,job))
        path=folder(job)
        marker=path/'fit.json'
        failure=path/'failure.json'
        if marker.is_file() or failure.exists():
            continue
        with v3.claim(ROOT/'locks'/(name+'.lock')) as mine:
            if not mine or marker.exists() or failure.exists():
                continue
            print(time.ctime(),'start',name,flush=True)
            meta=dict(job=os.environ.get('SLURM_JOB_ID', 'local'),host=socket.gethostname(),started=time.time())
            save(path/'owner.json',meta)
            try:
                run_claimed(job,device)
                print(time.ctime(),'done',name,flush=True)
            except Exception:
                traceback.print_exc()
                save(failure,dict(**meta,error=traceback.format_exc()))
                return -1
            return 1
    return 0


def serve():
    check_base()
    dev=_device()
    assert dev.type=='cuda' and torch.cuda.device_count()==1
    print(time.ctime(),os.environ.get('SLURM_JOB_ID', 'local'),torch.cuda.get_device_name(dev),flush=True)
    bad=0
    while not (ROOT/'pause').exists():
        rc=once(dev)
        gc.collect()
        gc.collect()
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        if rc>=0:
            cmd=[sys.executable,'-B','-m','p0v3.report']
            subprocess.run(cmd,check=True)
        if rc==0:
            break
        bad=bad+1 if rc<0 else 0
        if bad>=2:
            sys.exit(2)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'ensemble.ready').touch()
    (ROOT/'assessment.ready').touch()
    serve()
