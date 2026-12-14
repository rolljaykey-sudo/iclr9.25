"""Fit static readouts with OOF only, audit validation, then evaluate locked checkpoints once."""
import gc
import time
import numpy as np
import torch
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3 import training as tr, data as dat
from comor_v2.stage3_v3 import prepared, training as train, model as base
from .common import *
from . import controls, fit, scoring as sc


def check_revision(identity,arm,ds,kind,index):
    if identity['p0_version']==version(arm):
        return
    # The first C3 deployment started before the RNG restoration argument fix.
    # Neither the D probes nor resume path was entered for this uninterrupted C3 fit.
    assert (arm,ds,kind,index)==('C3','mosi','deploy',1111)
    old=ROOT/'revisions'/'fit_before_rng_fix.py'
    assert sha(old)=='83f1719d13e6ba75e1b9b94945e39433c623f54a3d5c79ad202b920fa95eff84'
    assert (PKG/'fit.py').read_text()==old.read_text().replace("rng'],dict(fit=learn)","rng'],device,dict(fit=learn)").replace("_restore_rng(rng,dict","_restore_rng(rng,device,dict")
    expected=pr.fingerprint(dict(common=sha(PKG/'common.py'),controls=sha(PKG/'controls.py'),
                                 fit=sha(old),original=sha(V3/'protocol.json'),arm=arm))
    assert identity['p0_version']==expected


def status(ds,arm,dir_,split,tables,ctx,weights):
    ref=[]
    outputs=[]
    for seed in SEEDS:
        tab=tables[seed]
        rec=sc.archived(ds,split,seed)
        assert np.array_equal(tab['ids'],rec['ids']) and np.array_equal(tab['presence'],rec['presence'])
        scores,code=sc.matrix(tab,ds,arm,ctx)
        fused=(scores*weights[code]).sum(1)
        assert np.isfinite(fused).all()
        outputs.append(np.column_stack([scores,fused]))
        ref.append(np.column_stack([rec[k] for k in (*ROLES,'Static_Simplex')]))
    assert np.allclose(rec['z'],np.asarray((prepared(ds,split,'T') if split=='valid' else test_source(ds,'T')).labels).reshape(-1)/pr.DATASETS[ds]['scale'])
    pred=np.stack(outputs)
    original=np.stack(ref)
    ids,z=rec['ids'],rec['z']
    scale=pr.DATASETS[ds]['scale']
    err=np.abs(pred-z[None,:,None])*scale
    gain=err[:,:,-1]-np.abs(original[:,:,-1]-z)*scale
    lo,hi=sc.boot(ids,gain.mean(0))
    # For pure ensembles, reference T is always V3's frozen text prediction.
    rows=sc.correction(ds,split,ids,z,original[:,:,0],pred[:,:,-1],arm)
    if arm not in ('B1','B2','B3'):
        rows+=sc.correction(ds,split,ids,z,pred[:,:,0],pred[:,:,-1],arm+'_ownT')
    sc.putcsv(dir_/(split+'_correction.csv'),rows)
    dat.save_npz(dir_/(split+'_results.npz'),pred=pred,ids=ids,z=z,reference=original,
                 seeds=np.asarray(SEEDS),presence=rec['presence'])
    full=rec['presence'].all(1)
    corrs=[]
    for e in err[:,full,:4]:
        if np.min(e.std(0))>0:
            corrs.append(np.corrcoef(e.T))
    return dict(split=split,n=len(ids),mae=float(err[:,:,-1].mean()),columns_mae=err.mean((0,1)).tolist(),
        full_mae=err[:,full,-1].mean().item(),rho=np.mean(corrs,0).tolist() if corrs else None,
        mae_by_seed=err[:,:,-1].mean(1).tolist(),reference_mae=float((abs(original[:,:,-1]-z)*scale).mean()),
        equal_mae=float((abs(pred[:,:,:4].mean(-1)-z)*scale).mean()),
        reference_equal_mae=float((abs(original[:,:,:4].mean(-1)-z)*scale).mean()),
        v3_gain=float(gain.mean()),ci=[float(lo[0]),float(hi[0])],net=float(rows[0]['net']))


@torch.inference_mode()
def perturb(m,source,stats,tok,ds,arm,device,seed,ctx,weights,path):
    # Reuse V3's complete-case cross-video donor IDs with matched within-arm calls.
    old=npz(pr.WORK/'reports/comor_v3_check_20261213'/f'{ds}_{seed}.npz')
    ix,donor=old['ix'],old['donor']
    assert np.array_equal(np.asarray(source.ids)[ix],old['ids'])
    groups=np.array([s.partition('$_$')[0] for s in old['ids']])
    assert np.all(groups[donor]!=groups)
    data=PreparedDataset(source,stats,ix,labels=False)
    collate=base.make_collator(tok,pr.DATASETS[ds]['profile'])
    length=np.asarray([len(data[i]['raw_text']) for i in range(len(data))])
    order=np.argsort(length,kind='stable')
    out={}
    for mode in (['clean','A','V','AV'] if arm.startswith('C') else ['clean','AV']):
        blocks=[]
        for start in range(0,len(order),16):
            rows=[]
            for i in order[start:start+16]:
                row=data[i]
                if mode!='clean':
                    other=data[int(donor[i])]
                    for j,name in enumerate(('audio','vision')):
                        if 'AV'[j] in mode:
                            row[name]=other[name]
                            row[name+'_lengths']=other[name+'_lengths']
                            row['quality'][j]=other['quality'][j]
                rows.append(row)
            b=tr._on_device(collate(rows),device)
            h=m(b)
            blocks.append(torch.stack([torch.cat((h[k]['score'][:,None],h[k]['logits']),1) for k in ROLES],1).float().cpu().numpy())
        h=np.concatenate(blocks)[np.argsort(order)]
        tab=dict(presence=np.ones((len(ix),2),bool),quality=np.ones((len(ix),2)))
        for i,r in enumerate(ROLES):
            tab[r],tab['logits_'+r]=h[:,i,0],h[:,i,1:]
        x,code=sc.matrix(tab,ds,arm,ctx)
        out[mode]=np.column_stack([x,(x*weights[code]).sum(1)])*pr.DATASETS[ds]['scale']
    dat.save_npz(path,ids=old['ids'],donor=donor,y=old['y'],**out)
    ref=abs(out['clean']-old['y'][:,None])
    return {k:dict(delta_mae=(abs(x-old['y'][:,None])-ref).mean(0).tolist(),
                   shift=abs(x-out['clean']).mean(0).tolist(),
                   max_shift=abs(x-out['clean']).max(0).tolist()) for k,x in out.items() if k!='clean'}


def run(key,device):
    arm,ds,_,_=key
    dest=folder(key)
    dest.mkdir(parents=True,exist_ok=True)
    root=ROOT/arm
    check_base()
    sources={}
    for i in (*SEEDS,*range(5)):
        kind='deploy' if i in SEEDS else 'oof'
        f=root/ds/kind/str(i)/'fit.json'
        meta=read(f)
        check_revision(meta['identity'],arm,ds,kind,i)
        sources[str(i)]=sha(f)
    train_tab=sc.oof(root,ds)
    ctx=sc.fit_context(train_tab,ds,arm)
    x,c=sc.matrix(train_tab,ds,arm,ctx)
    weights=sc.fit_mix(x,c,train_tab['z'],(0,1,2,3),arm)
    save(dest/'readout.json',dict(preprocessing=ctx,weights=weights.tolist(),source=sources))
    val={s:npz(verified(root/ds/'deploy'/str(s),'valid.npz')) for s in SEEDS}
    valid=status(ds,arm,dest,'valid',val,ctx,weights)
    save(dest/'valid.json',valid)
    print(arm,ds,'valid',valid['mae'],flush=True)
    source=test_source(ds,'G')
    tok=base.load_tokenizer(base.BACKBONE)
    m=controls.model(ds,device,arm).eval()
    test={}
    swaps={}
    for seed in SEEDS:
        tr._seed(seed)
        cp=tr._load(verified(root/ds/'deploy'/str(seed),'checkpoint.pt'))
        check_revision(cp['identity'],arm,ds,'deploy',seed)
        tr._restore(m,cp['weights'])
        rows=train.predict_rows(m,fit.loader(tok,ds,cp['statistics'],source,seed))
        dat.save_npz(dest/f'test_{seed}.npz',**rows)
        test[seed]=rows
        if arm.startswith(('C','D')):
            swaps[seed]=perturb(m,source,cp['statistics'],tok,ds,arm,device,seed,ctx,weights,dest/f'swap_{seed}.npz')
        print(arm,ds,seed,'inferred',flush=True)
    test_metrics=status(ds,arm,dest,'test',test,ctx,weights)
    save(dest/'fit.json',dict(arm=arm,ds=ds,source=sources,valid=valid,test=test_metrics,swaps=swaps,
                             readout=sha(dest/'readout.json'),results=sha(dest/'test_results.npz'),
                             code={k:sha(PKG/(k+'.py')) for k in ['assess','scoring']}))
    print(arm,ds,'test',test_metrics['mae'],flush=True)
