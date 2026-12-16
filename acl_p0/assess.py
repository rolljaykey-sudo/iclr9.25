"""Freeze each cell's OOF readout, score validation, then open the test set."""
from types import SimpleNamespace
import numpy as np
import torch
from comor_v2.stage3 import training as tr,data as dat,protocol as pr,evaluation as ev
from comor_v2.stage3_v3 import readout as rr
from . import models,train,plan as p


def load(file):
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def extract(tab,d,names):
    x=np.column_stack([tab[r] for r in names]).astype(float)
    if d.startswith('sims'):
        x=x.clip(-1,1)
    y=np.stack([tab['logits_'+r] for r in names],axis=1).astype(float)
    ok=np.ones(x.shape,bool)
    if len(names)==2:
        ok[:,1]=tab['presence'].all(1)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x,y,ok


def medians(logits,temperatures):
    ptrs=np.broadcast_to(np.arange(logits.shape[1]),logits.shape[:2])
    return rr._posteriors(SimpleNamespace(logits=logits,canonical=ptrs),temperatures)[1]


def limited(tab,d,z,names):
    x,y,ok=extract(tab,d,names)
    target=rr.hl_targets(z)
    temps=[rr.fit_temperature(y[keep,j],target[keep])['temperature'] for j,keep in enumerate(ok.T)]
    med=medians(y,temps)
    k=rr._fit_kappa(x,med,z,ok)
    result=dict(names=names,temperatures=temps,kappa=float(k))
    if len(names)==2:
        both=ok[:,1]
        pair=(1-k)*x+k*med
        result['tav_weight']=rr._fit_kappa(pair[both,:1],pair[both,1:],z[both],ok[both,:1])
    return result


def calibrate(tab,d,arm,z):
    if arm=='single':
        return dict(single=limited(tab,d,z,['TAV']))
    ctx=dict(text=limited(tab,d,z,['T']))
    if arm in ('pair','v3'):
        ctx['two']=limited(tab,d,z,['T','TAV'])
    if arm=='v3':
        ctx['full']=rr._fit_preprocessing(rr._rows(tab,d),z)[0]
    return ctx


def apply(tab,d,ctx):
    result={}
    for key,params in ctx.items():
        if key=='full':
            rows=rr._rows(tab,d)
            x,_=rr._transform(rows,params)
            w=np.asarray(params['static_simplex'])[rows.code]
            result['full']=(x*w).sum(1)
            result['equal']=x.mean(1)
            result['weighted_raw']=(rows.raw*w).sum(1)
            for j,name in enumerate(rr.ROLES):
                result['head_'+name]=x[:,j]
        else:
            x,y,ok=extract(tab,d,params['names'])
            k=params['kappa']
            score=(1-k)*x+k*medians(y,params['temperatures'])
            if key=='two':
                w=params['tav_weight']
                result[key]=np.where(ok[:,1],score@np.array([1-w,w]),result['text'])
                result['two_raw']=np.where(ok[:,1],x@np.array([1-w,w]),x[:,0])
            else:
                result[key]=score[:,0]
                result[key+'_raw']=x[:,0]
    assert all(np.isfinite(x).all() for x in result.values())
    return result


def verify(k,version):
    rec=p.read(p.path(k)/'fit.json')
    assert rec['identity']['key']==list(k) and rec['identity']['protocol']==version
    for name,expected in rec['sha256'].items():
        assert pr.file_hash(p.path(k)/name)==expected
    return rec


def score(dest,d,split,src,tables,ctx):
    ids=np.asarray(src.ids)
    z=np.asarray(src.labels,dtype=float).reshape(-1)/pr.DATASETS[d]['scale']
    assert len(ids)==len(set(ids))==len(z)
    preds=[]
    for t in tables:
        np.testing.assert_array_equal(t['ids'],ids)
        preds.append(apply(t,d,ctx))
    out={k:np.stack([x[k] for x in preds]) for k in preds[0]}
    dat.save_npz(dest/(split+'.npz'),ids=ids,z=z,seeds=np.array(p.SEEDS),**out)
    metrics={k:[ev.scores(d,z,r) for r in v] for k,v in out.items()}
    p.save(dest/(split+'.json'),metrics)
    return {k:float(np.mean([r['native_mae'] for r in values])) for k,values in metrics.items()}


def evaluate(k,device,version):
    assert p.read(p.ROOT/'assess.ready')['assessment']==p.digest(p.HERE/'assess.py')
    bb,a,d,_,_=k
    dest=p.path(k)
    records={parent[-1]:verify(parent,version) for parent in p.TASKS[k]}
    deps={str(parent[-1]):p.digest(p.path(parent)/'fit.json') for parent in p.TASKS[k]}
    train_set=train.source(d,a,'train')
    ids=np.array(train_set.ids)
    pieces=[]
    labels=[]
    for i,fold in enumerate(train.grouped_plan(ids)):
        ix=fold['outer_held']
        tab=load(dest.parents[1]/'oof'/str(i)/'held.npz')
        np.testing.assert_array_equal(tab['ids'],ids[ix])
        pieces.append(tab)
        labels.append(np.asarray(train_set.labels,dtype=float).reshape(-1)[ix])
    oof={key:np.concatenate([t[key] for t in pieces]) for key in pieces[0]}
    assert len(oof['ids'])==len(ids) and set(oof['ids'])==set(ids)
    ctx=calibrate(oof,d,a,np.concatenate(labels)/pr.DATASETS[d]['scale'])
    p.save(dest/'readout.json',dict(sources=deps,context=ctx,assessment=p.digest(p.HERE/'assess.py')))
    valid_src=train.source(d,a,'valid')
    deploy=dest.parents[1]/'deploy'
    valid=score(dest,d,'valid',valid_src,[load(deploy/str(s)/'valid.npz') for s in p.SEEDS],ctx)
    print('validation',k,valid,flush=True)
    test_src=train.source(d,a,'test')
    assert not (set(ids)|set(valid_src.ids)).intersection(test_src.ids)
    tok=models.tokenizer(bb)
    m=models.build(bb,a,d,tok,device).eval()
    tables=[]
    for seed in p.SEEDS:
        tr._seed(seed)
        cp=tr._load(deploy/str(seed)/'checkpoint.pt')
        assert cp['identity']==records[seed]['identity']
        tr._restore(m,cp['weights'])
        loader=models.loader(bb,a,d,tok,test_src,cp['statistics'],None,seed)
        tab=train.predict(m,a,loader)
        dat.save_npz(dest/f'test_{seed}.npz',**tab)
        tables.append(tab)
        del cp
    test=score(dest,d,'test',test_src,tables,ctx)
    files=['readout.json','valid.npz','valid.json','test.npz','test.json']+[f'test_{s}.npz' for s in p.SEEDS]
    p.save(dest/'fit.json',dict(identity=dict(key=list(k),protocol=version),sources=deps,valid=valid,test=test,
                                 sha256={name:pr.file_hash(dest/name) for name in files}))
    print('test',k,test,flush=True)


def reference(ds,split):
    """Reuse frozen Qwen V3 and B1. Fit restricted T and T+TAV from train rows only."""
    raw=p.V3 if split=='valid' else p.V3.parent/'test_eval/onepass_v3'
    ctxfile=p.ROOT/'reference'/ds/'readout.json'
    if not ctxfile.exists():
        source=train.source(ds,'v3','train')
        ids=np.asarray(source.ids)
        parts=[]
        for i,fold in enumerate(train.grouped_plan(ids)):
            sub=p.V3/ds/'oof'/str(i)
            assert pr.file_hash(sub/'held.npz')==p.read(sub/'fit.json')['sha256']['held.npz']
            piece=load(sub/'held.npz')
            np.testing.assert_array_equal(piece['ids'],ids[fold['outer_held']])
            parts.append(piece)
        tab={name:np.concatenate([t[name] for t in parts]) for name in parts[0]}
        label=dict(zip(ids,np.asarray(source.labels,dtype=float).reshape(-1)/pr.DATASETS[ds]['scale']))
        z=np.array([label[s] for s in tab['ids']])
        ctx=calibrate(tab,ds,'pair',z)
        ctx['full']=p.read(p.V3/ds/'readouts/fits.json')['preprocessing']
        p.save(ctxfile,ctx)
    ctx=p.read(ctxfile)
    outputs=[]
    for s in p.SEEDS:
        a=load(raw/ds/'deploy'/str(s)/(split+'.npz'))
        b=load(raw/ds/'readouts'/f'{split}_{s}.npz')
        np.testing.assert_array_equal(a['ids'],b['ids'])
        if outputs:
            np.testing.assert_array_equal(ids,b['ids'])
            np.testing.assert_array_equal(z,b['z'])
        ids,z=b['ids'],b['z']
        out=apply(a,ds,ctx)
        np.testing.assert_allclose(out['full'],b['Static_Simplex'],atol=1e-9)
        outputs.append(out)
    results={name:np.stack([v[name] for v in outputs]) for name in outputs[0]}
    if ds in p.SMALL:
        b1=load(p.PROJ/'outputs_p0v3/B1'/ds/'assess/0'/(split+'_results.npz'))
        np.testing.assert_array_equal(b1['ids'],ids)
        np.testing.assert_allclose(b1['z'],z)
        np.testing.assert_array_equal(b1['seeds'],p.SEEDS)
        results['single']=b1['pred'][:,:,-1]
    dat.save_npz(ctxfile.parent/(split+'.npz'),ids=ids,z=z,seeds=np.array(p.SEEDS),**results)
    return {key:round(abs(v-z).mean()*pr.DATASETS[ds]['scale'],6) for key,v in results.items()}


if __name__=='__main__':
    import csv
    baseline=list(csv.DictReader((pr.WORK/'reports/onepass_v3_acl/text_baselines.csv').open()))
    for d in (*p.SMALL,'mosei','simsv2'):
        for split in ('valid','test'):
            scores=reference(d,split)
            print(d,split,scores,flush=True)
            for name,old in [('two','V3_T_TAV_refit'),('full','V3'),('text','V3_T_self')]:
                expected=next(row for row in baseline if row['ds']==d and row['split']==split and row['metric']==old)
                assert abs(scores[name]-float(expected['mae']))<1e-6
