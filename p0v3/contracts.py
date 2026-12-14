"""Small CPU checks for execution/restart and equivalence. Uses no corpus examples or GPU."""
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from . import controls, fit, bench
from .common import *
from comor_v2.stage3 import training as tr
from comor_v2.stage3_v3 import training as vtr
t=runpy.run_path('tests/test_s3_v3.py')
clips=[t['clip'](i, 40+i) for i in range(16)]
tok=t['Tokenizer']()


def miniature(arm,device='cpu'):
    return controls.configure(t['tiny'](layers=4,checkpointing=True),arm).to(device)


def execute():
    data=SimpleNamespace(ids=[x['id'] for x in clips])
    def ld(src,stats,ix,*args,seed,labels,shuffle=False,**kwargs):
        subset=range(16) if ix is None else ix
        return torch.utils.data.DataLoader([clips[int(i)] for i in subset],batch_size=4,
            generator=torch.Generator().manual_seed(seed),shuffle=shuffle,collate_fn=t['collate'])
    original=dict(identity=dict(kind='deploy',dataset='mosi',index=1111,seed=1111,
        fit=pr.fingerprint(data.ids),code=sha(V3/'protocol.json'),clocks=[1,2],stop=None))
    with tempfile.TemporaryDirectory() as folder,patch.object(fit,'read',return_value=original),\
        patch.object(fit,'prepared',return_value=data),patch.object(fit.dat,'make_loader',side_effect=ld),\
        patch.object(fit,'fit_role_statistics',return_value={}),patch.object(fit.base,'load_tokenizer',return_value=tok),\
        patch.object(fit.controls,'model',side_effect=lambda ds,dev,a:miniature(a)),\
        patch.object(fit,'folder',side_effect=lambda key:Path(folder)/key[0]),\
        patch.object(torch.cuda,'reset_peak_memory_stats'),patch.object(torch.cuda,'get_device_name',return_value='TEST'),\
        patch.object(torch.cuda,'max_memory_allocated',return_value=0):
        for arm in ARCH:
            key=(arm,'mosi','deploy',1111)
            dest=Path(folder)/arm
            fit.fit(key,torch.device('cpu'))
            assert not (dest/'last.pt').exists()
            cp=tr._load(verified(dest,'checkpoint.pt'))
            tr._seed(1111)
            restore=miniature(arm)
            tr._restore(restore,cp['weights'])
            out=vtr.predict_rows(restore,ld(None,None,None,seed=1111,labels=False))
            orig=npz(verified(dest,'valid.npz'))
            for k in out:
                assert np.array_equal(out[k],orig[k]),(arm,k)
            if arm in ('D3','B4'):
                class Interrupted(Exception):
                    pass
                def stop(file,metadata):
                    if file.name=='progress.json':
                        raise Interrupted()
                try:
                    with patch.object(fit,'save',side_effect=stop):
                        fit.fit(key,torch.device('cpu'))
                except Interrupted:
                    assert (dest/'last.pt').exists()
                fit.fit(key,torch.device('cpu'))
                resumed=npz(verified(dest,'valid.npz'))
                assert all(np.array_equal(v,resumed[k]) for k,v in orig.items())
    print('CPU package tests passed')


if __name__=='__main__':
    execute()
    bench.check()
