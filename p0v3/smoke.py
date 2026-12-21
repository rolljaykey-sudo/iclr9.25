import sys
import runpy
import torch
from comor_v2.stage3_v3 import training
from . import controls,fit
from .common import *
t=runpy.run_path('tests/test_s3_v3.py')
if __name__=='__main__':
    check_base()
    assert len(set(keys()))==320
    b=t['collate']([t['clip'](i,n,a,v) for i,(n,a,v) in enumerate([(4,5,8),(38,7,6),(15,0,4),(9,3,0)])])
    for arm in sys.argv[1:]:
        torch.manual_seed(2026)
        m=controls.configure(t['tiny'](checkpointing=True),arm)
        clock=training._make_clocks(m,2,{'T':6,'M':12})
        ssd=torch.Generator().manual_seed(44)
        if arm in ('D1','D2','D3','V3'):
            d=fit.probe(m,[b],'mosi')[0]
            print('probe',d)
            assert (d['multi']>0)==(arm in ('D1','D3'))
        losses=[controls.step(m,[b],'mosi',clock,ssd,True)]
        if controls.eligible_freeze(arm):
            m.freeze_text()
        losses.append(controls.step(m,[b],'mosi',clock,ssd,not controls.eligible_freeze(arm)))
        m.eval()
        with torch.no_grad():
            y=m(b)
            yy=m(dict(b,vision=-b['vision']))
            if arm not in ('B1','B2','B3'):
                assert torch.equal(y['T']['score'],yy['T']['score'])
            if arm in ('C1','C2','C3','B4','B3','B1','B2'):
                assert not torch.equal(y['TA']['score'][:2],yy['TA']['score'][:2])
            else:
                assert torch.equal(y['TA']['score'],yy['TA']['score'])
            print(arm,losses,version(arm))
