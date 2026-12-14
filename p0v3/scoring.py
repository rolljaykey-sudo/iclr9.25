"""Static training-only calibration. Use canonical aliases on missing-input V3 examples."""
from itertools import combinations
import csv
import io
import numpy as np
from comor_v2.stage3_v3 import readout as rr, prepared, grouped_plan
from comor_v2.stage3.data import atomic_binary, release, _array
from .common import *

SUBSETS=[s for k in range(1,5) for s in combinations(range(4),k)]


def putcsv(path, rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    with atomic_binary(path) as stream:
        stream.write(buf.getvalue().encode())


def oof(root,ds):
    train=prepared(ds,'train','T')
    ids=np.asarray(train.ids)
    z=np.asarray(train.labels,dtype=float).reshape(-1)/pr.DATASETS[ds]['scale']
    pieces=[]
    for i,fold in enumerate(grouped_plan(ids)):
        x=npz(verified(root/ds/'oof'/str(i),'held.npz'))
        held=fold['outer_held']
        assert np.array_equal(x['ids'],ids[held])
        pieces.append(dict(**x,z=z[held]))
    tab={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    assert len(set(tab['ids']))==len(ids)==len(tab['ids'])
    return tab


def inputs(tab,ds,arm):
    if not arm.startswith('B'):
        return rr._rows(tab,ds)
    # B heads are all defined for every presence pattern, including 00.
    r=rr._rows(dict(tab,presence=np.ones_like(tab['presence'])),ds)
    r.presence[:]=tab['presence']
    r.code[:]=r.presence[:,0].astype(int)+2*r.presence[:,1].astype(int)
    return r


def fit_context(tab,ds,arm):
    rows=inputs(tab,ds,arm)
    if arm=='V3':
        return read(V3/ds/'readouts/fits.json')['preprocessing']
    y=tab['z']
    targets=rr.hl_targets(y)
    temps=[]
    for j in range(4):
        idx=rows.feasible[:,j]
        temps.append(float(rr.fit_temperature(rows.logits[idx,j],targets[idx])['temperature']) if idx.any() else 1.)
    _, med=rr._posteriors(rows,temps)
    return dict(temperatures=temps,kappa=float(rr._fit_kappa(rows.raw,med,y,rows.feasible)))


def matrix(tab,ds,arm,ctx):
    rows=inputs(tab,ds,arm)
    _,med=rr._posteriors(rows,ctx['temperatures'])
    reports=(1-ctx['kappa'])*rows.raw+ctx['kappa']*med
    scores=np.take_along_axis(reports,rows.canonical,axis=1)
    assert np.isfinite(scores).all()
    return scores,rows.code


def fit_mix(scores,code,z,subset,arm):
    weights=np.zeros((4,4))
    for c in range(4):
        # Collapse duplicate aliases to match V3 if an input is absent.
        active=sorted(set(j if arm.startswith('B') else (j&c) for j in subset))
        idx=(code==c)
        weights[c,active]=rr._simplex(scores[idx][:,active],z[idx]) if idx.any() else 1/len(active)
    assert np.allclose(weights.sum(1),1) and np.min(weights)>=0
    return weights


def boot(ids,diff):
    delta=np.asarray(diff).reshape(len(ids),-1)
    g=rr._groups(ids)
    sizes=np.bincount(g)
    count=len(sizes)
    acc=np.zeros((count,delta.shape[1]))
    np.add.at(acc,g,delta)
    rng=np.random.default_rng(20261213)
    results=[]
    for _ in range(50):
        take=rng.integers(count,size=(100,count))
        results.append(acc[take].sum(1)/sizes[take].sum(1)[:,None])
    return np.quantile(np.concatenate(results),[.025,.975],axis=0)


def archived(ds,split,seed):
    path=TEST/ds if split=='test' else V3/ds
    return npz(path/'readouts'/f'{split}_{seed}.npz')


def masks(ds,split,ids,z):
    masks={'all':np.ones(len(z),dtype=bool)}
    if ds in ('mosi','mosei'):
        masks['all']=z!=0
        return masks
    with open(pr.DATASETS[ds]['path'],'rb',buffering=0) as f:
        raw=release._field(f,release._Index(f).load(),split)
        def array(k):
            v=release._field(f,raw,k)
            if isinstance(v,(list,tuple)):
                return np.asarray([release._text(f,a,2**20) if k=='id' else release._number(f,a) for a in v])
            return np.asarray(_array(f,v)).reshape(-1)
        order={k:i for i,k in enumerate(array('id').astype(str))}
        ii=[order[s] for s in ids]
        m,t,a,v=[array('regression_labels'+s)[ii].astype(float) for s in ('','_T','_A','_V')]
    assert np.allclose(z,m) and np.isfinite([m,t,a,v]).all()
    masks['TA_opposed']=(t*a<0)
    masks['TV_opposed']=(t*v<0)
    masks['T_any_opposed']=(t*a<0)|(t*v<0)
    masks['T_vs_label']=(t*m<0)|(abs(t-m)>=.4)
    return masks


def correction(ds,split,ids,z,t,p,model):
    # Average seed-wise rates. Pool paired per-example indicators across seeds for net CIs.
    rows=[]
    truth=z[None,:]>0
    ok_t=(t>0)==truth
    ok_p=(p>0)==truth
    for group,mask in masks(ds,split,ids,z).items():
        a,b=ok_t[:,mask],ok_p[:,mask]
        fix=(~a&b).sum(1)
        harm=(a&~b).sum(1)
        delta=(b.astype(float)-a).mean(0)
        lo,hi=boot(ids[mask],delta)[:,0]
        def rate(x,d):
            return float(np.mean(x/d)) if (d>0).all() else None
        rows.append(dict(dataset=ds,split=split,model=model,stratum=group,n=int(mask.sum()),
            T_acc=a.mean(),model_acc=b.mean(),both_correct=(a&b).sum(1).mean(),
            fixed=fix.mean(),damaged=harm.mean(),both_wrong=(~a&~b).sum(1).mean(),
            correction=rate(fix,(~a).sum(1)),damage=rate(harm,a.sum(1)),net=delta.mean(),
            lo=lo,hi=hi,per_seed_fixed='|'.join(map(str,fix)),per_seed_damaged='|'.join(map(str,harm))))
    return rows


def original(ds):
    root=ROOT/'baseline'/ds
    train=oof(V3,ds)
    ctx=fit_context(train,ds,'V3')
    scores,code=matrix(train,ds,'V3',ctx)
    ws=np.stack([fit_mix(scores,code,train['z'],s,'V3') for s in SUBSETS])
    assert np.allclose(ws[-1],ctx['static_simplex'],atol=1e-6)
    names=['+'.join(ROLES[j] for j in s) for s in SUBSETS]
    save(root/'oof_weights.json',dict(order=list(ROLES),strata=['00','10','01','11'],
        weights={k:v.tolist() for k,v in zip(names,ws)},n_train=len(code),counts=np.bincount(code,minlength=4).tolist()))
    results=[]
    corrections=[]
    for split in ('valid','test'):
        allpred=[]
        for i,seed in enumerate(SEEDS):
            tab=archived(ds,split,seed)
            if i==0:
                ids,z,pres=tab['ids'],tab['z'],tab['presence']
            assert all(np.array_equal(v,tab[k]) for k,v in zip(('ids','z','presence'),(ids,z,pres)))
            x=np.column_stack([tab[r] for r in ROLES])
            flags=pres[:,0].astype(int)+2*pres[:,1].astype(int)
            preds=(ws[:,flags,:]*x[None,:,:]).sum(2)
            assert np.allclose(preds[-1],tab['Static_Simplex'],atol=1e-7)
            assert np.allclose(tab['R_CU'],tab['Static_Simplex'],atol=1e-9)
            allpred.append(preds)
        allpred=np.stack(allpred)
        err=np.abs(allpred-z)*pr.DATASETS[ds]['scale']
        corrections.extend(correction(ds,split,ids,z,allpred[:,0],allpred[:,-1],'V3'))
        for group,keep in [('all',np.ones(len(z),bool)),('complete',pres.all(1))]:
            e=err[:,:,keep]
            dif=e-e[:,[-1]]
            lo,hi=boot(ids[keep],dif.mean(axis=0).T)
            for j,name in enumerate(names):
                results.append(dict(dataset=ds,split=split,group=group,n=int(keep.sum()),subset=name,
                    mae=e[:,j].mean(),gain_full=dif[:,j].mean(),lo=lo[j],hi=hi[j],
                    **{f'MAE_{s}':e[i,j].mean() for i,s in enumerate(SEEDS)}))
    putcsv(root/'subsets.csv',results)
    putcsv(root/'correction.csv',corrections)
    return results,corrections


if __name__=='__main__':
    check_base()
    subs,corr=[],[]
    for ds in DATA:
        print('OOF',ds,flush=True)
        s,c=original(ds)
        subs+=s
        corr+=c
    putcsv(ROOT/'subsets.csv',subs)
    putcsv(ROOT/'correction.csv',corr)
    print(len(subs),len(corr),flush=True)
