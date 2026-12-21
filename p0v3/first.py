"""Run a single short MOSI deployment under the same lock as production."""
import torch
from comor_v2.stage3.training import _device
from .common import *
from .fit import fit
import time, socket
if __name__=='__main__':
    check_base()
    device=_device()
    assert torch.cuda.device_count()==1
    for a in ('C3','C2','C1','D3'):
        job=(a,'mosi','deploy',1111)
        path=folder(job)
        with v3.claim(ROOT/'locks'/('-'.join(map(str,job))+'.lock')) as mine:
            if mine and not (path/'fit.json').exists():
                save(path/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID', 'local'),host=socket.gethostname(),started=time.time()))
                print('first GPU fit',job,torch.cuda.get_device_name(device),flush=True)
                fit(job,device)
                break
