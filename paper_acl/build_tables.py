"""Rebuild manuscript estimates from read-only experiment records."""
import csv, json, re, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE.parent / 'outputs'
T = HERE / 'tables'
SEEDS = (1111,1113,1115)
DS = dict(mosi='CMU-MOSI',mosei='CMU-MOSEI',sims='CH-SIMS',simsv2='CH-SIMS v2')
SPECS = dict(mosi=(1284,229,686,5,20),mosei=(16326,1871,4659,74,35),
             sims=(1368,456,457,33,709),simsv2=(2722,647,1034,25,177))
CONTROLS=dict(full='CoMoR',uniform='Fixed gates',global_='Learned constants',
    no_conflict='Without conflict',no_uncertainty='Without entropy',no_cu='Without both',
    cosine_conflict='Cosine distance',js_conflict='JS divergence',independent_heads='Separate heads',
    feature_router='Feature routing',qr='Token rotation',d0_full='No channel dropout')
CONTROLS={k.rstrip('_'):v for k,v in CONTROLS.items()}
MSE=['chatglm3-mosi-sims/mosi','mosei-repro-GLM3','chatglm3-mosi-sims/sims','chatglm3-simsv2/simsv2']
BASE=['MSE-Adapter','SentiLLM (1.8B)','SentiLLM (7B)']
REPS, RANDOM = 20000, 20261213
COLS=['text','swap_A','swap_V','swap_AV','shuffle','mean_gate']
# MAE, Pearson, binary accuracy and weighted F1 (%) in DS order.
# First 4 rows use MMSA result-stat.md, except Chinese MISA (reported in SentiLLM).
# ALMT--CACR transcribed from the verified comparison table. Missing cells stay missing.
# MGSI Tables 1/2, ChatGLM3 variant. CICA Table 2, complete modalities.
PUBLISHED="""TFN tfn .947 .673 79.08 79.11 .573 .714 81.89 81.74 .432 .591 78.38 78.62 .303 .707 80.14 80.14
MulT mult .880 .702 80.98 80.95 .559 .733 84.63 84.52 .453 .564 78.56 79.66 .291 .738 80.68 80.73
MISA misa .777 .778 83.54 83.58 .558 .752 84.67 84.66 .447 .563 76.50 76.60 .342 .671 78.20 78.30
Self-MM selfmm .708 .796 85.46 85.43 .531 .765 85.15 84.90 .425 .595 80.04 80.44 .311 .695 79.69 79.76
ALMT almt .683 .805 86.43 86.47 .526 .779 86.79 86.86 .404 .619 81.19 81.57
CLGSI clgsi .703 .790 86.43 86.25 .532 .763 86.32 86.18 .408 .634 81.18 80.59
DLF dlf .731 .781 85.06 85.04 .536 .764 85.42 85.27
MDF mdf .692 .810 85.82 85.90 .525 .788 86.61 86.41
DBR dbr .681 .811 86.87 86.83 .526 .788 86.73 86.78
MISR misr .671 .819 88.11 88.15 .513 .789 87.51 87.55 .425 .597 81.53 81.91
CACR cacr .710 - 87.04 86.90 .532 - 85.37 85.36 .423 .596 81.62 80.99
MGSI mgsi .603 - - - .509 - - - .359 - 82.67 81.81 .267 - 83.37 83.23
CICA cica .630 .855 90.24 90.23 .489 .856 90.18 90.16 .378 .754 86.00 85.68 .245 .842 85.98 85.89"""
pub={}
for line in PUBLISHED.splitlines():
    name,key,*raw=line.split()
    provenance={'CICA':'Table 2, right binary pair for English','MGSI':'Tables 1 and 2, ChatGLM3. English binary convention not explicit, omitted.',
        'MISA':'MMSA English, SentiLLM Chinese comparison','TFN':'MMSA result-stat','MulT':'MMSA result-stat','Self-MM':'MMSA result-stat'}
    pub[name]=dict(cite=key,source=provenance.get(name,'Local source comparison, Table 1'),values=[float(v) if v!='-' else None for v in raw]+[None]*(16-len(raw)))

def read(p):
    return json.loads(p.read_text())

def measures(x,english,kind):
    def get(k):
        return x[k+'_unrounded' if kind=='ours' else k]
    senti=kind=='senti'
    if english:
        names=['Non0_Acc2','Non0_F1','Has0_Acc2','Has0_F1'] if senti else ['Non0_acc_2','Non0_F1_score','Has0_acc_2','Has0_F1_score']
    else:
        names=['Acc2','F1'] if senti else ['Mult_acc_2','F1_score']
    return [get('MAE'),get('Corr')]+[100*get(k) for k in names]

def params(ds,v):
    a,b=SPECS[ds][-2:]
    head=4096*256+256+256*31+31
    return dict(encoder=sum(64*(d+1)+64*(3*64+1)+4*64+64*(192+1)+128 for d in (a,b)),
        projector=8*64*4096,mix=3*(2*4096+1),head=head*(4 if v=='independent_heads' else 1),
        router={'uniform':0,'global':2,'feature_router':7772}.get(v,18))

def boot(matrix,groups,family):
    # Each row is a clip. Resample sources, retaining all clips and all paired seeds.
    rng=np.random.default_rng(RANDOM)
    keys,idx,n=np.unique(groups,return_inverse=True,return_counts=True)
    k=len(keys)
    sums=np.zeros((k,matrix.shape[1]))
    np.add.at(sums,idx.reshape(-1),matrix)
    draws=[]
    for _ in range(REPS//500):
        picks=rng.integers(k,size=(500,k))+np.arange(500)[:,None]*k
        w=np.bincount(picks.ravel(),minlength=500*k).reshape(500,k).astype(float)
        draws.append(w@sums/(w@n)[:,None])
    q=2.5/family
    return np.percentile(np.concatenate(draws),[2.5,97.5,q,100-q],axis=0).T

def estimates(x,groups,family):
    # seed x clip x contrast
    ci=boot(x.mean(0),groups,family)
    return [dict(delta=v.mean(),seeds=v.tolist(),ci=c[:2].tolist(),adjusted=c[2:].tolist())
            for v,c in zip(x.mean(1).T,ci)]

def records(path):
    with path.open() as stream:
        reader=csv.reader(stream)
        keys=next(reader)
        raw=dict(zip(keys,zip(*reader)))
    arr={k:np.array(v) if k in ('split','id','donor_id') else np.asarray(v,np.float32).astype(float)
         for k,v in raw.items()}
    return {s:{k:v[arr['split']==s] for k,v in arr.items()} for s in ('valid','test')}

def source(ids):
    return np.array([i.split('$_$')[0] for i in ids])

def evaluate(ds,v,seed,ref):
    folder='v22_qr_full' if v=='qr' else 'v22_log_'+v
    path=OUT/ds/folder/f'seed_{seed}'
    r,a,h=[read(path/(k+'.json')) for k in ('result','audit','history')]
    cfg=r['config']
    assert r['status']=='complete' and r['selection_split']=='valid'
    assert cfg['dataset']==ds and cfg['seed']==seed and cfg['arch']=='v2_2'
    expected=dict(diag_loss='hybrid',projector='independent',router_lr=.001,
                  microbatch=4,accum=4,lr=.0003,epochs=25,patience=6)
    assert all(cfg[k]==val for k,val in expected.items()),path
    assert cfg['av_dropout']==0 and cfg['sensor_dropout']==(0 if v=='d0_full' else .2)
    assert cfg['gate_mode']==('qr' if v=='qr' else 'log')
    assert cfg.get('control','none')==(v if v in ('feature_router','independent_heads','js_conflict','cosine_conflict') else 'none')
    assert cfg['variant']==(v if v in ('global','uniform','no_cu','no_conflict','no_uncertainty') else 'full')
    assert all('test' not in e for e in h)
    curve=[e['valid']['metrics']['MAE_unrounded'] for e in h]
    assert np.argmin(curve)+1==r['best_epoch'] and min(curve)==r['best_valid_mae']==r['valid']['MAE_unrounded']
    rows=records(path/'predictions.csv')
    for s,y in rows.items():
        assert r[s]==a[s]['metrics']
        assert all(np.isfinite(col).all() for col in y.values() if col.dtype.kind=='f')
        assert np.all(np.isin(y['split'],(s,)))
        assert a[s]['n']==len(y['id'])
        for key in ('g_A','g_V'):
            assert np.all((0<=y[key])&(y[key]<=1))
        assert len(set(y['id']))==len(y['id'])==SPECS[ds][1 if s=='valid' else 2]
        if ref:
            for k in ('id','label'):
                np.testing.assert_array_equal(ref[s][k],y[k])
        assert set(y['donor_id'])==set(y['id']) and np.all(source(y['donor_id'])!=source(y['id']))
        err=lambda k:abs(y[k]-y['label'])
        base=err('prediction')
        assert abs(base.mean()-r[s]['MAE_unrounded'])<1e-7
        assert abs(np.corrcoef(y['label'],y['prediction'])[0,1]-r[s]['Corr_unrounded'])<1e-6
        include=(y['label']!=0) if ds.startswith('m') else np.ones(len(base),bool)
        truth,pred=(y[key][include]>0 for key in ('label','prediction'))
        weighted=0.
        for sign in [True,False]:
            true,called=truth==sign,pred==sign
            weighted+=true.mean()*2*(true&called).sum()/max(1,true.sum()+called.sum())
        np.testing.assert_allclose(measures(r[s],ds.startswith('m'),'ours')[2:4],
                                   [100*(truth==pred).mean(),100*weighted],atol=1e-6)
        sh=np.mean([err(f'shuffle_{RANDOM+i}') for i in range(10)],0)
        y['changes']=np.stack([err('score_T'),err('swap_A'),err('swap_V'),err('swap_AV'),sh,err('mean_gate')],1)-base[:,None]
        np.testing.assert_allclose(y['changes'].mean(0)[1:],
            [a[s]['swaps'][k]['delta_mae'] for k in ('A','V','AV')]+[a[s]['shuffled']['shuffle_delta_mae'],a[s]['mean_gate']['delta_mae']],atol=2e-6)
    return dict(seed=seed,epoch=r['best_epoch'],valid=min(curve),test=r['test'],config=cfg,
                scores=measures(r['test'],ds.startswith('m'),'ours')),rows

def summary(runs):
    scores=np.array([r['scores'] for r in runs])
    return dict(mean=scores.mean(0).tolist(),sd=scores.std(0,ddof=1).tolist(),runs=runs)

def adapter_count(ds,folder,record):
    """Count the two LSTMs, text mixer, three branches, integrator and token projections."""
    hp=record['hyperparameters']
    total=4097*256 + sum(257*h+(h+1)*256 for h in (512,128,256))
    total+=4+257*4096+2*hp['pseudo_tokens']
    for key,width in zip(('a','v'),SPECS[ds][-2:]):
        h=hp[key+'_lstm_hidden_size']
        assert hp[key+'_lstm_layers']==1
        total+=4*h*(width+h+2)+(h+1)*256
    # The archive keeps the frozen 32-element FP16 rotary buffer and the FP32 adapter.
    # Check storage sizes without deserializing model objects.
    with zipfile.ZipFile(next((folder/'models').glob('*.pth'))) as z:
        sizes=[f.file_size for f in z.infolist() if '/data/' in f.filename]
        assert len(sizes)==33 and sizes[0]==64 and sum(sizes[1:])==4*total, (ds,total,sum(sizes))
    return total

def baseline(ds):
    en=ds.startswith('m')
    result={}
    for i,name in enumerate(BASE):
        runs=[]
        for s in ([1111,2222,3333] if i else [1111,2222,3333,4444,5555]):
            if i:
                root=ROOT/'SentiLLM_repro/audit_outputs'/('qwen18' if i==1 else 'qwen25_7b')/(ds+'_unaligned' if en else ds)
            else:
                root=ROOT/'MSE-Adapter/outputs'/MSE[list(DS).index(ds)]
            record=read(root/f'seed_{s}/result.json')
            assert int(record['seed'])==s
            met=record['valid_mae_selected']['test'] if i else record['metrics']
            runs.append(dict(seed=s,scores=measures(met,en,'senti' if i else 'mse'),
                params=record['trainable_params'] if i else adapter_count(ds,root/f'seed_{s}',record),
                peak=record.get('peak_allocated_bytes',record.get('peak_gpu_memory_bytes'))))
        result[name]=summary(runs)
    return result

def analyse():
    data=dict(published=pub,datasets={},specs=SPECS,bootstrap=dict(seed=RANDOM,replicates=REPS,
        families=dict(controls=22,interventions=24)),intervention_columns=COLS)
    all_sims=set()
    for ds in DS:
        print('Checking',ds,flush=True)
        d=data['datasets'][ds]=dict(baselines=baseline(ds),models={})
        ref=None
        errors={}
        for v in (CONTROLS if ds in ('mosi','sims') else ['full']):
            runs=[]; es=[]; views=[]
            for seed in SEEDS:
                r,y=evaluate(ds,v,seed,ref)
                if not ref: ref=y
                runs.append(r)
                es.append(abs(y['test']['prediction']-y['test']['label']))
                if v=='full':views.append(y)
            errors[v]=np.stack(es)
            d['models'][v]=dict(**summary(runs),params=params(ds,v))
            if v=='full':full=views
        ids=ref['test']['id']; groups=source(ids)
        d['sources']=len(set(groups))
        # Same evaluation order and labels. Seeds differ between methods.
        d['vs_senti']={}
        for i,model in enumerate(['qwen18','qwen25_7b'],1):
            base=[]
            for run in d['baselines'][BASE[i]]['runs']:
                src=ROOT/'SentiLLM_repro/audit_outputs'/model/(ds+'_unaligned' if ds.startswith('m') else ds)
                with np.load(src/f"seed_{run['seed']}/best_valid_mae_predictions.npz") as ar:
                    pred=ar['test_preds'].ravel().astype(float)
                    lab=ar['test_labels'].ravel().astype(float)
                np.testing.assert_array_equal(lab,ref['test']['label'])
                if not ds.startswith('m'):pred=pred.clip(-1,1)
                base.append(abs(pred-lab))
                assert abs(base[-1].mean()-run['scores'][0])<2e-6
            diff=errors['full'].mean(0)-np.mean(base,0)
            limits=boot(diff[:,None],groups,8)[0]
            d['vs_senti'][BASE[i]]=dict(delta=diff.mean(),ci=limits[:2].tolist(),adjusted=limits[2:].tolist())
        ctr=list(errors)
        mat=np.stack([errors['full']-errors[v] for v in ctr],2)
        d['paired']=dict(zip(ctr,estimates(mat,groups,22)))
        x=np.stack([y['test']['changes'] for y in full])
        d['interventions']=estimates(x,groups,24)
        if ds=='sims':
            all_sims=set(ids)
            conflict=lambda s:np.mean([(y[s]['C_TA']+y[s]['C_TV'])/2 for y in full],axis=0)
            med=np.median(conflict('valid'))
            d['threshold']=med
            hi=conflict('test')>=med
            for split,mask in [('lower',~hi),('higher',hi)]:
                d[split]=dict(n=int(mask.sum()),interventions=estimates(x[:,mask],groups[mask],12))
            cases=data['cases']={}
            assert ids[np.argmax(x[-1,:,-1])]=='video_0023$_$0043'
            for name,i in [('example',np.where(ids=='video_0023$_$0043')[0][0]),('failure',np.argmin(x[-1,:,-1]))]:
                fields='label score_T score_A score_V U_T U_A U_V C_TA C_TV C_AV g_A g_V prediction mean_gate swap_AV'.split()
                cases[name]=dict(id=ids[i],runs=[{k:y['test'][k][i] for k in fields} for y in full])
        if ds=='simsv2':
            new=np.array([i not in all_sims for i in ids])
            assert new.sum()==577
            d['overlap']={}
            for tag,mask in [('shared',~new),('additional',new)]:
                runs=[]
                for y in full:
                    t=y['test']; label,p=[t[k][mask] for k in ('label','prediction')]
                    runs.append(dict(scores=[abs(label-p).mean(),np.corrcoef(label,p)[0,1]]))
                d['overlap'][tag]=dict(n=int(mask.sum()),sources=len(set(groups[mask])),**summary(runs))
    with (ROOT/'datasets/MSA/data/CH-SIMS/label.csv').open(encoding='utf-8-sig') as stream:
        lookup={r[0]+'$_$'+r[1]:r[2] for r in csv.reader(stream)}
    for c in data['cases'].values(): c['text']=lookup[c['id']]
    assert data['cases']['example']['text']=='你试试啊'
    assert all(sum(data['datasets'][d]['models']['full']['params'].values())==n
               for d,n in zip(DS,(3230452,3235828,3276340,3241780)))
    log=(HERE.parent/'logs/v22-pf-s3a-3364300.out').read_text()
    data['preflight']=dict(zip(re.findall(r'"dataset": "(\w+)"',log),map(int,re.findall(r'"peak_gpu_bytes": (\d+)',log))))
    return data

if __name__=='__main__':
    data=analyse()
    from typeset import make_tables
    data["prose"]=make_tables(data)
    (HERE/"data_summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
