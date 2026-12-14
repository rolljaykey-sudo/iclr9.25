"""Fixed horizon fits for the predeclared ablations, with atomic epoch recovery."""
from itertools import islice
from time import perf_counter
import math
import numpy as np
import torch
from comor_v2.stage3 import data as dat, training as tr
from comor_v2.stage3_v3 import model as base, training as train, prepared, grouped_plan, fit_role_statistics
from .common import ROOT, V3, ROLES, SEEDS, version, pr, read, save, sha, folder
from . import controls


def loader(tokenizer, ds, stats, source, seed, indices=None, learn=False):
    profile = pr.DATASETS[ds]['profile']
    return dat.make_loader(source, stats, indices, tokenizer, base.BACKBONE, profile,
        seed=seed, labels=learn, shuffle=learn, batch_size=4,
        collator=base.make_collator(tokenizer, profile))


def probe(m, batches, ds):
    """Fixed train-only diagnostic. Gradients on text LoRA from two endpoint losses."""
    from torch.nn.functional import cosine_similarity
    device = next(m.parameters()).device
    params = [p for r, cat, _, _, p in m.named_fit_parameters() if r=='T' and cat=='lora' and p.requires_grad]
    if not params:
        return []
    def vec(y):
        g = torch.autograd.grad(y, params, retain_graph=True, allow_unused=True)
        return torch.cat([(v if v is not None else torch.zeros_like(p)).flatten() for p,v in zip(params,g)])
    results=[]
    m.train()
    for raw in batches:
        out=m(tr._on_device(raw, device))
        z=raw['labels'].reshape(-1).float().to(device) / pr.DATASETS[ds]['scale']
        target=tr.histogram_targets(z)
        valid=(z!=0) if ds in ('mosi','mosei') else torch.ones_like(z,dtype=torch.bool)
        def terms(r):
            a,b=train._endpoint_terms(out[r],z,target,ds in ('mosi','mosei'))
            return a+valid*b
        t=vec(terms('T').mean())
        feasible=train._feasible(out['presence'])
        v=torch.stack([terms(r) for r in ROLES[1:]],dim=-1)
        mm=vec(((v*feasible).sum(1)/feasible.sum(1).clamp_min(1)).mean())
        results.append(dict(text=float(t.norm()),multi=float(mm.norm()),
                            cosine=float(cosine_similarity(t,mm,dim=0)) if float(mm.norm())>0 else None))
    return results


def fit(key, device):
    arm, ds, kind, index=key
    dest=folder(key)
    dest.mkdir(exist_ok=True,parents=True)
    original=read(V3/ds/kind/str(index)/'fit.json')['identity']
    assert original['code']==sha(V3/'protocol.json') and original['stop'] is None
    k_t,k_m=original['clocks']
    seed=original['seed']
    ident=dict(original,arm=arm,p0_version=version(arm))
    source=prepared(ds,'train')
    ids=np.asarray(source.ids)
    if kind=='oof':
        part=grouped_plan(ids)[index]
        fit_ix,held=part['refit'],part['outer_held']
        assert pr.fingerprint(ids[held].tolist())==ident['held']
    else:
        assert kind=='deploy' and index in SEEDS
        fit_ix,held=np.arange(len(ids)),None
    assert pr.fingerprint(ids[fit_ix].tolist())==ident['fit']
    stats=fit_role_statistics(source,fit_ix)
    tokenizer=base.load_tokenizer(base.BACKBONE)
    build=lambda src,ix=None,learn=False:loader(tokenizer,ds,stats,src,seed,ix,learn)
    tr._seed(seed)
    m=controls.model(ds,device,arm)
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    learn=build(source,fit_ix,True)
    accum=8 if ds=='mosei' else 4
    steps=math.ceil(len(learn)/accum)
    caps={'T':5,'M':6} if ds=='mosei' else {'T':6,'M':12}
    clocks=train._make_clocks(m,steps,caps)
    ssd=torch.Generator(device='cpu').manual_seed(seed+104729)
    resume=dest/'last.pt'
    hist=[]
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['identity']!=ident:
            raise ValueError('Mismatched recovery '+str(dest))
        for k,c in clocks.items():
            c.restore(state['clocks'][k])
        tr._restore_rng(state['rng'],device,dict(fit=learn))
        ssd.set_state(state['ssd'])
        hist=state['history']
        del state
    torch.cuda.reset_peak_memory_stats(device)
    freeze=controls.eligible_freeze(arm)
    if len(hist)>=k_t and freeze:
        clocks['T'].install_ema()
        m.freeze_text()
    for ep in range(len(hist)+1,k_m+1):
        start=perf_counter()
        joint=ep<=k_t or not freeze
        diag=[]
        if kind=='deploy' and arm.startswith('D') and joint and ep in (1,k_t,k_m):
            rng=tr._rng(device,dict(fit=learn))
            batch=[next(iter(dat.make_loader(source,stats,fit_ix[i:i+4],tokenizer,base.BACKBONE,
                pr.DATASETS[ds]['profile'],seed=seed,labels=True,batch_size=4,
                collator=base.make_collator(tokenizer,pr.DATASETS[ds]['profile'])))) for i in range(0,16,4)]
            m.checkpointing=True
            diag=probe(m,batch,ds)
            tr._restore_rng(rng,device,dict(fit=learn))
        m.train()
        it=iter(learn)
        count=empty=0
        loss=0.
        while raw:=list(islice(it,accum)):
            value,n,n00=controls.step(m,raw,ds,clocks,ssd,joint)
            count+=n
            empty+=n00
            loss+=n*value
        assert count==len(fit_ix)
        for r,clock in clocks.items():
            assert clock.scheduler.last_epoch==steps*(min(k_t,ep) if r=='T' and freeze else ep)
        if freeze and ep==k_t:
            clocks['T'].install_ema()
            clocks['T'].optimizer.zero_grad(set_to_none=True)
            m.freeze_text()
        valtext=None
        if arm.startswith('D') and kind=='deploy':
            rng=tr._rng(device,dict(fit=learn))
            with clocks['T'].evaluating():
                valid=prepared(ds,'valid')
                valid_loader=dat.make_loader(valid,stats,None,tokenizer,base.BACKBONE,
                    pr.DATASETS[ds]['profile'],seed=seed,labels=True,batch_size=4,
                    collator=base.make_collator(tokenizer,pr.DATASETS[ds]['profile']))
                valtext=train._inner_error(m, valid_loader, ds,'T')
            tr._restore_rng(rng,device,dict(fit=learn))
        entry=dict(epoch=ep,joint=joint,loss=loss/count,n=count,empty=empty,
                   grad=diag,text_valid_mae=valtext,seconds=perf_counter()-start)
        hist.append(entry)
        dat.save_torch(resume,dict(identity=ident,history=hist,ssd=ssd.get_state(),
            rng=tr._rng(device,dict(fit=learn)),clocks={r:c.snapshot() for r,c in clocks.items()}))
        save(dest/'progress.json',dict(identity=ident,history=hist))
        print(key,'epoch',ep,'/',k_m,'loss',loss/count,'t_valid',valtext,'s',round(entry['seconds']),flush=True)
    for c in clocks.values():
        c.install_ema()
    files=[]
    if kind=='deploy':
        files.append(dest/'checkpoint.pt')
        dat.save_torch(files[-1],dict(identity=ident,statistics=stats,
                       weights={n:p.detach().cpu() for n,p in params.items()}))
    target=source if kind=='oof' else prepared(ds,'valid')
    rows=train.predict_rows(m,build(target,held))
    assert np.array_equal(rows['ids'],ids[held] if kind=='oof' else target.ids)
    files.append(dest/('held.npz' if kind=='oof' else 'valid.npz'))
    dat.save_npz(files[-1],**rows)
    save(dest/'fit.json',dict(identity=ident,history=hist,n_fit=len(fit_ix),
                    trainable=sum(p.numel() for p in params.values()),gpu=torch.cuda.get_device_name(device),
                    peak_bytes=torch.cuda.max_memory_allocated(device),sha256={p.name:sha(p) for p in files}))
    resume.unlink(missing_ok=True)
