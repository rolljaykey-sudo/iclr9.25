"""V3 optimizers and restricted objectives for the two new training conditions."""
import torch
from comor_v2.stage3 import training as tr,protocol as pr
from comor_v2.stage3_v3 import training as vt,model as base
from p0v3.ensemble import ensemble_step


def caps(ds):
    return {'T':5,'M':6} if ds=='mosei' else {'T':6,'M':12}


def clocks(model,ds,steps,arm):
    if arm=='text':
        return {'T':vt._Clock(list(model.records()),steps,caps(ds)['T'])}
    return vt._make_clocks(model,steps,caps(ds))


def step(m,window,ds,roles,ssd,joint,arm):
    if arm=='single':
        return ensemble_step(m,window,ds,roles,ssd,True)
    if arm=='v3':
        return vt._window(m,window,ds,roles,ssd,joint)
    assert arm in ('pair','text') and (arm!='text' or joint)
    english=pr.DATASETS[ds]['profile']=='mosi'
    dev=next(m.parameters()).device
    n=sum(len(b['labels']) for b in window)
    valid=[b['labels'].reshape(-1)!=0 if english else torch.ones(len(b['labels']),dtype=torch.bool) for b in window]
    nt=sum(int(x.sum()) for x in valid)
    active=['T'] if joint else []
    acts=[None]*len(window)
    nm=nms=0
    if arm=='pair':
        active.append('M')
        acts=[vt.sample_ssd(len(b['labels']),ssd) for b in window]
        eligible=[base.effective_presence(b,a).any(-1) for b,a in zip(window,acts)]
        nm=sum(int(x.sum()) for x in eligible)
        nms=sum(int((x & v).sum()) for x,v in zip(eligible,valid))
    for r in active:
        roles[r].optimizer.zero_grad(set_to_none=True)
    total=0.
    for raw,act,ok in zip(window,acts,valid):
        b=tr._on_device(raw,dev)
        z=b['labels'].reshape(-1).float()/pr.DATASETS[ds]['scale']
        target=tr.histogram_targets(z)
        ok=ok.to(dev)
        if arm=='pair':
            both=base.effective_presence(raw,act).all(-1)
            if not joint and not bool(both.any()):
                continue
            out=m(b,ssd_actions=act.to(dev))
        else:
            out=m(b)
        loss=z.new_zeros(())
        if joint:
            val,pol=vt._endpoint_terms(out['T'],z,target,english)
            loss=.35*(val.sum()/n+pol[ok].sum()/max(1,nt))
        if arm=='pair' and bool(both.any()):
            keep=both.to(dev)
            # Leave TAV's original per-endpoint coefficient and window denominators
            # intact. The normalized soft minimum over one endpoint is its error.
            val,pol=vt._endpoint_terms(out['TAV'],z,target,english)
            err=(out['TAV']['score'].float()-z).abs()
            loss=loss+.65*((val[keep]/3+.1*err[keep]).sum()/nm+pol[keep & ok].sum()/(3*max(1,nms)))
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite objective')
        loss.backward()
        total+=float(loss.detach())
    for r in active:
        roles[r].step()
    return total,n,(n-nm if arm=='pair' else 0)
