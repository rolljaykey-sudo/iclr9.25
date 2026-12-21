"""Each job runs one independent single-GPU fit at a time."""
import onepass_paths as paths
from itertools import islice
from time import monotonic
import math
import numpy as np
import torch
from comor_v2.stage3 import training as tr,data as dat,protocol as pr
from comor_v2.stage3_v3 import training as vt,prepared,grouped_plan,fit_role_statistics
from . import models,loss,plan


def source(ds,arm,split):
    view='T' if arm=='text' else 'G'
    if split=='test':
        # Read the same immutable released features as the original V3 evaluation.
        return dat._ReleasedPart(paths.OUTPUT/'outputs_stage3_mid/prepared_4ds'/ds/'prepare/test','test',view)
    return prepared(ds,split,view)


def setup(k,version):
    bb,a,d,kind,i=k
    src=source(d,a,'train')
    ids=np.asarray(src.ids)
    held=stop=None
    if kind=='deploy':
        indices=np.arange(len(ids))
    else:
        split=grouped_plan(ids)[i]
        if kind=='pilot':
            indices,stop=split['fit'],split['early_stop']
        else:
            assert kind=='oof'
            indices,held=split['refit'],split['outer_held']
    ref=pr.read_json(plan.V3/d/kind/str(i)/'fit.json')['identity']
    assert ref['code']==pr.file_hash(plan.V3/'protocol.json')
    for name,ix in [('fit',indices),('held',held),('stop',stop)]:
        assert (None if ix is None else pr.fingerprint(ids[ix].tolist()))==ref[name]
    ident=dict(key=list(k),protocol=version,fit=ref['fit'],held=ref['held'],stop=ref['stop'],
               dataset_hash=pr.DATASETS[d]['sha256'],seed=ref['seed'])
    if kind=='pilot':
        kt=loss.caps(d)['T']
        km=None
    elif bb=='qwen' and a=='pair':
        kt,km=ref['clocks']
    else:
        prior=[]
        for parent in plan.TASKS[k]:
            receipt=plan.read(plan.path(parent)/'fit.json')
            assert receipt['identity']['key']==list(parent) and receipt['identity']['protocol']==version
            prior.append(receipt)
        kt=int(np.median([x['k_t'] for x in prior]))
        km=None if a=='text' else int(np.median([x['k_m'] for x in prior]))
    assert 1<=kt<=loss.caps(d)['T']
    if km is not None:
        assert kt<km<=loss.caps(d)['M']
    ident['budget']=[kt,km]
    return src,indices,held,stop,ident


@torch.inference_mode()
def predict(model,arm,loader):
    if arm!='text':
        out=vt.predict_rows(model,loader)
        if arm=='pair':
            # TA and TV are unsupervised slots, never expose their missing-input aliases.
            both=out['presence'].all(1)
            for stem in ('','logits_','polarity_'):
                out[stem+'TAV'][~both]=out[stem+'T'][~both]
                for name in ('TA','TV'):
                    del out[stem+name]
        return out
    model.eval()
    dev=next(model.parameters()).device
    ids=[]
    parts={'T':[],'logits_T':[],'polarity_T':[]}
    for b in loader:
        ids.extend(b['id'])
        out=model(tr._on_device(b,dev))['T']
        for name,key in zip(parts,('score','logits','polarity')):
            parts[name].append(out[key].float().cpu().numpy())
    ans={name:np.concatenate(x) for name,x in parts.items()}
    assert len(ids)==len(set(ids)) and all(np.isfinite(v).all() for v in ans.values())
    return dict(ids=np.asarray(ids),**ans)


def recompute(m,args):
    # Retain original effective batch and dropout streams on long clips.
    m.checkpointing=args[0]['input_ids'].shape[1]>108


def fit(k,device,version):
    bb,a,d,kind,i=k
    dest=plan.path(k)
    src,ix,held,stop,ident=setup(k,version)
    seed=ident['seed']
    kt,km=ident['budget']
    tokenizer=models.tokenizer(bb)
    stats=None if a=='text' else fit_role_statistics(src,ix)
    def loader(source,indices,labels=False,shuffle=False):
        return models.loader(bb,a,d,tokenizer,source,stats,indices,seed,labels,shuffle)
    train=loader(src,ix,True,True)
    inner=loader(src,stop,True,False) if stop is not None else None
    tr._seed(seed)
    m=models.build(bb,a,d,tokenizer,device)
    m.register_forward_pre_hook(recompute)
    params={name:p for name,p in m.named_parameters() if p.requires_grad}
    torch.cuda.reset_peak_memory_stats(device)
    print('prepared',k,len(ix),ident['budget'],'params',sum(p.numel() for p in params.values()),flush=True)
    files=[]
    resume=dest/'last.pt'
    if kind=='pilot' and a=='v3':
        # Original inner-loop selection rewinds M, both optimizers and RNG to the best T epoch.
        res=vt.fit_model(m,train,inner,ds=d,seed=seed,clocks=None,directory=dest,identity=ident)
        hist=res['history']
        kt,km=res['k_t'],res['k_m']
        seconds=res['elapsed_seconds']
    else:
        assert (inner is None) or a=='text'
        accum=8 if d=='mosei' else 4
        steps=math.ceil(len(train)/accum)
        clocks=loss.clocks(m,d,steps,a)
        ssd=torch.Generator().manual_seed(seed+104729)
        loaders={'fit':train}
        if inner is not None:
            loaders['inner']=inner
        hist=[]
        if resume.exists():
            state=tr._load(resume)
            assert state['identity']==ident
            for r,c in clocks.items():
                c.restore(state['states'][r])
            tr._restore_rng(state['rng'],device,loaders)
            ssd.set_state(state['ssd'])
            hist=state['history']
            del state
        limit=km or kt
        def freeze():
            clocks['T'].install_ema()
            clocks['T'].optimizer.zero_grad(set_to_none=True)
            m.freeze_text()
        if a in ('pair','v3') and len(hist)>=kt:
            freeze()
        for epoch in range(len(hist)+1,limit+1):
            start=monotonic()
            joint=epoch<=kt or a=='single'
            m.train()
            it=iter(train)
            total=0.
            n=empty=0
            while window:=list(islice(it,accum)):
                val,count,missing=loss.step(m,window,d,clocks,ssd,joint,a)
                n+=count
                empty+=missing
                total+=val*count
            assert n==len(ix)
            for role,c in clocks.items():
                expected=min(kt,epoch) if role=='T' and a!='single' else epoch
                assert c.scheduler.last_epoch==steps*expected
            if epoch==kt and a in ('v3','pair'):
                freeze()
            error=None
            if inner is not None:
                with clocks['T'].evaluating():
                    error=vt._inner_error(m,inner,d,'T')
            hist.append(dict(epoch=epoch,n=n,empty=empty,loss=total/n,inner_mae=error,seconds=monotonic()-start))
            dat.save_torch(resume,dict(identity=ident,history=hist,ssd=ssd.get_state(),
                rng=tr._rng(device,loaders),states={r:c.snapshot() for r,c in clocks.items()}))
            plan.save(dest/'progress.json',dict(identity=ident,history=hist))
            print(k,'epoch',epoch,'/',limit,hist[-1],flush=True)
        if kind=='pilot':
            kt=min(hist,key=lambda row:row['inner_mae'])['epoch']
        seconds=sum(h['seconds'] for h in hist)
        for c in clocks.values():
            c.install_ema()
        m.eval()
    if kind=='deploy':
        files.append(dest/'checkpoint.pt')
        dat.save_torch(files[-1],dict(identity=ident,statistics=stats,weights={n:p.detach().cpu() for n,p in params.items()}))
    if kind!='pilot':
        target=src if held is not None else source(d,a,'valid')
        predictions=predict(m,a,loader(target,held))
        assert np.array_equal(predictions['ids'],np.asarray(src.ids)[held] if held is not None else target.ids)
        files.append(dest/('held.npz' if held is not None else 'valid.npz'))
        dat.save_npz(files[-1],**predictions)
    plan.save(dest/'fit.json',dict(identity=ident,history=hist,k_t=kt,k_m=km,n_fit=len(ix),
              elapsed_seconds=seconds,trainable=sum(p.numel() for p in params.values()),
              gpu=torch.cuda.get_device_name(device),peak_bytes=torch.cuda.max_memory_allocated(device),
              sha256={p.name:pr.file_hash(p) for p in files}))
    resume.unlink(missing_ok=True)
    if kind=='pilot' and a=='v3':
        for tmp in (dest/'resume_v3').glob('*.pt'):
            tmp.unlink()
