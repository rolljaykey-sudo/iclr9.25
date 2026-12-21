"""V3 intervention study. One independent model per dataset/seed. Read-only source artifacts."""
from pathlib import Path
import time,sys
import numpy as np
import torch
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from onepass_paths import OUTPUT as project, REPORTS
out=REPORTS/'comor_v3_check_20261213'
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3.data import _ReleasedPart,save_npz
from comor_v2.stage3 import training as tr,protocol
from comor_v2.stage3_v3 import ROLES,runner,readout
from comor_v2.stage3_v3.model import build_model,make_collator,load_tokenizer,BACKBONE
test=runner.OUT.parent/'test_eval/onepass_v3'
def permutation(ids,seed):
    video=np.array([x.partition('$_$')[0] for x in ids])
    n=len(ids)
    rng=np.random.default_rng(seed)
    donor=rng.permutation(n)
    for i in np.flatnonzero(video[donor]==video):
        if video[i]==video[donor[i]]:
            j=rng.choice(np.flatnonzero((video[donor]!=video[i])&(video!=video[donor[i]])))
            donor[i],donor[j]=donor[j],donor[i]
    assert len(set(donor))==n and (video[donor]!=video).all()
    return donor
def feature_stats(x):
    x=torch.cat(x).flatten(1).double()
    unit=torch.nn.functional.normalize(x,dim=1)
    n=len(x)
    return [float((x-x.mean(0)).norm()/x.norm()),float((unit.sum(0).square().sum()-unit.square().sum())/(n*(n-1)))]
def evaluate(ds,seeds,repeat):
    device=tr._device()
    tic=time.monotonic()
    def log(*v):print(ds,round(time.monotonic()-tic,1),*v,flush=True)
    spec=protocol.DATASETS[ds]
    base=project/'outputs_stage3_mid/prepared_4ds'/ds/'prepare/test'
    assert protocol.read_json(base/'manifest.json')['registered_sha256']==spec['sha256']
    raw=_ReleasedPart(base,'test','G')
    ids=np.array(raw.ids)
    natural=np.column_stack([raw.sequences[m].index[:,2]>0 for m in ['audio','vision']])
    ix=np.flatnonzero(natural.all(1))
    donor=permutation(ids[ix],20261214 if repeat else 20261213)
    n=len(ix)
    tok=load_tokenizer(BACKBONE)
    collate=make_collator(tok,spec['profile'])
    lengths=np.array([len(t) for t in tok([raw.raw_text[i] for i in ix],add_special_tokens=False,truncation=True,max_length=128)['input_ids']])
    order=np.argsort(lengths,kind='stable')
    fitfile=runner.OUT/ds/'readouts/fits.json'
    fit=protocol.read_json(fitfile)
    log('complete',n,'of',len(ids),'alpha',fit['routers']['R_CU']['alpha'],'loading')
    model=build_model(ds,device).eval()
    log('loaded')
    for seed in seeds:
        dest=out/(('repeat_' if repeat else '')+f'{ds}_{seed}.npz')
        if dest.exists():raise FileExistsError(dest)
        path=runner._artifact(ds,'deploy',seed,'checkpoint.pt')
        ck=tr._load(path)
        assert ck['identity']['seed']==seed and ck['identity']['dataset']==ds
        assert ck['identity']['code']==protocol.file_hash(runner.OUT/'protocol.json')
        tr._restore(model,ck['weights'])
        dataset=PreparedDataset(raw,ck['statistics'],labels=False)
        rows=[dataset[i] for i in ix]
        with np.load(test/ds/f'readouts/test_{seed}.npz') as z:
            assert np.array_equal(ids,z['ids']) and np.array_equal(natural,z['presence'])
            assert np.allclose(raw.labels/spec['scale'],z['z'])
            archived=np.stack([z[k][ix] for k in (*ROLES,'R_CU')],1)
        result=dict(ids=ids[ix],ix=ix,donor=donor,y=np.array(raw.labels[ix],float),archived=archived*spec['scale'],
                    roles=[*ROLES,'R_CU'],seed=seed,ds=ds,
                    checkpoint=protocol.file_hash(path),fit_hash=protocol.file_hash(fitfile))
        for mode in (['AV'] if repeat else ['clean','AV','A','V']):
            blocks=[]
            acts=[[],[],[],[]]
            def capture(i):
                def hook(module,args,val):acts[i].append(val.detach().float().cpu())
                return hook
            hooks=[m.register_forward_hook(capture(i)) for i,m in enumerate([*model.encoders,*model.bank])] if mode=='clean' else []
            start=0
            with torch.inference_mode():
                while start<n:
                    size=40 if lengths[order[min(n-1,start+39)]]<=64 else 20
                    indices=order[start:start+size]
                    batchrows=[]
                    for i in indices:
                        row=dict(rows[i])
                        if mode!='clean':
                            other=rows[donor[i]]
                            row['quality']=row['quality'].clone()
                            for j,(letter,m) in enumerate([('A','audio'),('V','vision')]):
                                if letter in mode:
                                    row[m]=other[m]
                                    row[m+'_lengths']=other[m+'_lengths']
                                    row['quality'][j]=other['quality'][j]
                        batchrows.append(row)
                    b=tr._on_device(collate(batchrows),device)
                    o=model(b)
                    blocks.append(torch.stack([torch.cat([o[k]['score'][:,None],o[k]['logits']],1) for k in ROLES],1).float().cpu().numpy())
                    if start==0 or start//40%40==39 and size==40:log(seed,mode,start+len(indices),torch.cuda.max_memory_allocated()/1e9)
                    start+=size
            for hook in hooks:hook.remove()
            if hooks:result['feature_stats']=np.array([feature_stats(xs) for xs in acts])
            a=np.concatenate(blocks)[np.argsort(order)]
            t=dict(presence=natural[ix],quality=np.array(raw.quality[ix]))
            if mode!='clean':
                for j,l in enumerate('AV'):
                    if l in mode:t['quality'][:,j]=raw.quality[ix[donor],j]
            for j,r in enumerate(ROLES):t[r]=a[:,j,0];t['logits_'+r]=a[:,j,1:]
            pred,w=readout.predict_readout(fit,t)
            p=np.stack([pred[k] for k in (*ROLES,'R_CU')],1)*spec['scale']
            assert np.isfinite(p).all() and np.array_equal(pred['R_CU'],pred[readout.STATIC])
            result[mode]=p
            if mode=='clean':
                result['weights']=w['R_CU'][0]
                assert np.all(w['R_CU']==result['weights'])
                log('archive mean abs diff',np.abs(result['archived']-p).mean(0))
            elif not repeat:log('branch mean shift',np.abs(result['clean']-p).mean(0))
            log(seed,mode,'MAE',np.abs(p-result['y'][:,None]).mean(0))
        result['T']=result['AV'][np.argsort(donor)]
        log(seed,'T MAE',np.abs(result['T']-result['y'][:,None]).mean(0))
        save_npz(dest,**result)
        log('saved',dest)
        del rows,ck
if __name__=='__main__':
    import gc
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-mode',choices=['primary','repeat'],default='primary')
    parser.add_argument('tasks',nargs='+',help='dataset or dataset,seed,...')
    args=parser.parse_args()
    out.mkdir(parents=True,exist_ok=True)
    for task in args.tasks:
        ds,*seeds=task.split(',')
        evaluate(ds,list(map(int,seeds)) or protocol.SEEDS,args.seed_mode=="repeat")
        gc.collect();torch.cuda.empty_cache()
