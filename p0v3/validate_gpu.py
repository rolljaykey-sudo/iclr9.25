"""One real MOSI fit per as-yet-untested GPU control family, with shared workset locks."""
import torch
import time,socket,gc,subprocess,sys
from comor_v2.stage3.training import _device
from .common import *
from .fit import fit

if __name__=='__main__':
    check_base()
    device=_device()
    assert torch.cuda.device_count()==1
    started=time.monotonic()
    for a in ('D3','B3'):
        if time.monotonic()-started>29*60:
            break
        job=(a,'mosi','deploy',1111)
        path=folder(job)
        with v3.claim(ROOT/'locks'/('-'.join(map(str,job))+'.lock')) as mine:
            if not mine or (path/'fit.json').is_file() or (path/'failure.json').is_file():
                continue
            save(path/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID', 'local'),host=socket.gethostname(),started=time.time()))
            print('GPU validation',job,torch.cuda.get_device_name(device),flush=True)
            fit(job,device)
            gc.collect()
            torch.cuda.empty_cache()
            subprocess.run([sys.executable,'-B','-m','p0v3.report'],check=True)
