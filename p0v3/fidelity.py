"""Compare calibrated predictions of packed and unpacked execution on complete validation rows."""
import gc
import numpy as np
import torch
from comor_v2.stage3_v3 import model as base, prepared
from comor_v2.stage3 import training as tr, data as dat
from comor_v2.stage2.data import PreparedDataset
from .common import *
from .bench import Benchmark,METHODS
from . import scoring as sc


@torch.no_grad()
def evaluate(ds,device):
    seed=SEEDS[0]
    bundle=tr._load(verified(V3/ds/'deploy'/str(seed),'checkpoint.pt'))
    model=base.build_model(ds,device).eval()
    tr._restore(model,bundle['weights'])
    src=prepared(ds,'valid')
    rows=PreparedDataset(src,bundle['statistics'],labels=False)
    col=base.make_collator(base.load_tokenizer(base.BACKBONE),pr.DATASETS[ds]['profile'])
    ctx=read(V3/ds/'readouts/fits.json')['preprocessing']
    weights=np.asarray(ctx['static_simplex'][3])
    rec=sc.archived(ds,'valid',seed)
    ix=np.flatnonzero(rec['presence'].all(1))
    ids=np.asarray(src.ids)[ix]
    assert np.array_equal(ids,rec['ids'][ix])
    blocks={k:[] for k in METHODS}
    for start in range(0,len(ix),8):
        data=col([rows[j] for j in ix[start:start+8]])
        task=Benchmark(model,data,device)
        for method in METHODS:
            out=task(method)
            heads=[out[r] if r in out else out['TAV'] for r in ROLES]
            a=torch.stack([torch.cat([v['score'][:,None],v['logits']],1) for v in heads],1).float().cpu().numpy()
            blocks[method].append(a)
        if start%400==0:
            print(ds,start,'/',len(ix),flush=True)
    pred={}
    scale=pr.DATASETS[ds]['scale']
    z=rec['z'][ix]*scale
    for k,x in blocks.items():
        x=np.concatenate(x)
        tab={'presence':rec['presence'][ix],'quality':np.ones((len(ix),2))}
        for j,r in enumerate(ROLES):
            tab[r]=x[:,j,0]
            tab['logits_'+r]=x[:,j,1:]
        y,_=sc.matrix(tab,ds,'V3',ctx)
        pred[k]=(y[:,-1] if k=='SingleTAV' else y@weights)*scale
    x=np.concatenate(blocks['OnePass'])
    for j,r in enumerate(ROLES):
        tab[r]=x[:,j,0]
        tab['logits_'+r]=x[:,j,1:]
    pred['PackedTAV']=sc.matrix(tab,ds,'V3',ctx)[0][:,-1]*scale
    dat.save_npz(ROOT/'efficiency'/ds/'fidelity.npz',ids=ids,z=z,**pred)
    metrics=[]
    for k in METHODS:
        y=pred[k]
        ref=pred['PackedTAV'] if k=='SingleTAV' else pred['OnePass']
        delta=abs(y-ref)
        valid=z!=0 if ds in ('mosi','mosei') else np.ones(len(z),bool)
        metrics.append(dict(dataset=ds,method=k,n=len(ids),mae=abs(y-z).mean(),reference_mae=abs(ref-z).mean(),
            delta_mae=(abs(y-z)-abs(ref-z)).mean(),mean_abs_shift=delta.mean(),
            p95_abs_shift=np.quantile(delta,.95),max_abs_shift=delta.max(),
            polarity_flip=float(np.mean((y[valid]>0)!=(ref[valid]>0)))))
    sc.putcsv(ROOT/'efficiency'/ds/'fidelity.csv',metrics)
    return metrics


if __name__=='__main__':
    check_base()
    dev=tr._device()
    assert torch.cuda.device_count()==1
    report=[]
    for ds in ('mosi', 'sims'):
        print(ds,torch.cuda.get_device_name(dev),flush=True)
        report+=evaluate(ds,dev)
        gc.collect()
        torch.cuda.empty_cache()
    sc.putcsv(ROOT/'selected_fidelity.csv',report)
