"""Recompute paper cells from native per-clip predictions and measured timings."""
import argparse
import csv
import json
import os
from pathlib import Path
from functools import lru_cache

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np
import external_replay

if not __debug__:
    raise RuntimeError('Run this audit without -O')
HERE = Path(__file__).resolve().parent
ART = HERE / 'artifacts'
OUT = HERE / 'replay_outputs'
REF = json.loads((ART/'reference_numbers.json').read_text())
CELLS = json.loads((ART/'paper_cells.json').read_text())
DS = dict(mosi='MOSI', mosei='MOSEI', sims='CH-SIMS', simsv2='CH-SIMS v2')
SEEDS = (1111, 2222, 3333)
PAIR = ('mosi','sims')
CROSS, WITHIN, ZERO, DELETE = ('cross_source','within_source','fixed_zeros','availability_removal')
CASES = [('qwen',d) for d in DS] + [('llama',d) for d in PAIR]
results = {}
streams = {}
av = {}
movement = {}

def read(name):
    with np.load(ART/(name+'.npz'), allow_pickle=False) as f:
        return dict(f)

def close(x,y,tol=1e-12):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0, equal_nan=False)

def check(table,row,col,values):
    actual = CELLS[table][row][col:col+len(values)]
    assert values == actual, (table,row,col,values,actual)
    results.setdefault(table,{}).setdefault(row,{})[col] = values

def source(ids):
    return np.array([s.split('$_$')[0] for s in ids])

@lru_cache(maxsize=4)
def multiplicities(n):
    # Draw whole sources with replacement. Reuse the same draws across contrasts.
    rng = np.random.default_rng(20261213)
    counts = np.empty((5000,n))
    for i in range(0,5000,100):
        draw = rng.integers(n,size=(100,n)) + n*np.arange(100)[:,None]
        counts[i:i+100] = np.bincount(draw.ravel(),minlength=100*n).reshape(100,n)
    return counts

def ci(ids,x,reference=None):
    _,g = np.unique(source(ids),return_inverse=True)
    assert x.shape == (3,len(ids)) and np.isfinite(x).all()
    draws = multiplicities(g.max()+1)
    means = (draws @ np.bincount(g,weights=x.mean(0))) / (draws @ np.bincount(g))
    lo,hi = np.quantile(means,[.025,.975])
    r = dict(mean=float(x.mean()),lo=float(lo),hi=float(hi))
    if reference is not None:
        close(list(r.values()),[reference[k] for k in r])
    return r

def interval(r,n=5):
    return f"${r['mean']:+.{n}f}$ $[{r['lo']:.{n}f}, {r['hi']:.{n}f}]$"

def sci(x):
    if x == 0: return '0'
    if x >= .001: return f'{x:.5f}'
    v,e = f'{x:.2e}'.split('e')
    return '$'+v+r'\times10^{'+str(int(e))+'}$'

def metric(d,y,p):
    y,p = y.astype('f'),p.astype('f')
    a,b = (y>=0,p>=0) if d.startswith('mo') else (y>0,p>0)
    f1 = 0.
    for label in (False,True):
        n = (a==label).sum()
        f1 += n*2*((a==label)&(b==label)).sum()/max(1,n+(b==label).sum())/len(y)
    scores = np.array([np.corrcoef(y,p)[0,1],(a==b).mean(),f1])
    return scores.round(4) if d.startswith('mo') else scores

def matched(index,key,d,z):
    ids,y = z['ids'],z['y']
    np.testing.assert_array_equal(z['seeds'],SEEDS)
    ref = REF['matched'][key]
    assert len(set(ids))==len(ids)==ref['n']
    losses = {k:abs(z[k]-y) for k in ('T','B1','A','B','C')}
    winner = min(losses,key=lambda k:losses[k].mean())
    cells,contrasts = [],[]
    for i,(k,loss) in enumerate(losses.items()):
        mae,sd = loss.mean(),loss.mean(1).std(ddof=1)
        r = ref['mae'][k]
        close([mae,sd,*loss.mean(1)],[r['mean'],r['sd'],*[r[str(s)] for s in SEEDS]])
        corr,acc,f1 = np.mean([metric(d,y,p) for p in z[k]],0)
        stats = REF['native_metrics'][key][k]
        names = ['Corr']+(['Has0','Has0_F1'] if d.startswith('mo') else ['Acc2','F1'])
        close([corr,100*acc,100*f1],[stats[m]['mean'] for m in names])
        v = f'{mae:.4f}'
        cells.append(r'\textbf{'+v+'}' if k==winner else v)
        last = 'Reference'
        if k!='C':
            q = ci(ids,loss-losses['C'],ref['minus_onepass'][k])
            last = interval(q)
            contrasts.append(f"${q['mean']:+.4f}$"+(r'$^{*}$' if q['lo']*q['hi']>0 else ''))
        check('app_paired_extended',1+index*5+i,2,
              [v+r'$\pm$'+f'{sd:.4f}',f'{corr:.4f}',f'{acc*100:.2f}',f'{f1*100:.2f}',last])
    check('tab_prediction_main',10+index,2,cells+contrasts[:2])

def partition(t,p,y):
    good,bad = t*y>0,t*y<0
    masks = [good&(p*y>0),good&(p*y<0),bad&(p*y<0),bad&(p*y>0),np.broadcast_to(y==0,t.shape)]
    assert (np.sum(masks,axis=0)==1).all()
    gain = abs(t-y)-abs(p-y)
    terms = [gain*m for m in masks]
    close(sum(terms),gain)
    return gain,terms,masks[2]

def pct(x):
    return '--' if x is None else f'{100*x:.1f}'+r'\%'

def gains(i,key,z,conflict=False):
    ids,t,p,y = (z[k] for k in ('ids','T','C','y'))
    ref = REF['v5_unrestricted'][key]
    if conflict:
        m = (z['t_y']*z['a_y']<0)|(z['t_y']*z['v_y']<0)
        assert np.array_equal(m,z['conflict']) and m.sum()==83
        ids,t,p,y = ids[m],t[:,m],p[:,m],y[m]
    gain,parts,wk = partition(t,p,y)
    r = ref['conflict']['independent_text'] if conflict else ref['full_test']
    free = ci(ids,gain,r['G_free'])
    fraction = lambda v: pct(v/gain.mean() if free['lo']>0 else None)
    for k,a in zip(('R_keep','R_dmg','W_keep','W_flip','Z'),parts):
        close(a.mean(),r[k]['mean'])
    check('app_unrestricted',1+i,1,[f"${x.mean():+.5f}$" for x in [gain,*parts]]+[fraction(parts[2].mean())])
    if conflict:
        assert (wk.sum(),wk.any(0).sum(),len(set(source(ids[wk.any(0)]))))==(50,21,14)
        return
    locked = np.sign(t)*abs(p)
    retained = (abs(t-y)-abs(locked-y)).mean()
    close((abs(t-y)-abs(p-y)).mean(),sum(x.mean() for x in parts))
    # Refit the nonnegative MAE slope on each validation run by weighted median.
    scale = []
    for row in z['valid_text']:
        nz = row!=0
        ratio = z['valid_y'][nz]/row[nz]
        order = np.argsort(ratio,kind='stable')
        cum = np.cumsum(abs(row[nz])[order])
        scale.append(max(0,ratio[order[np.searchsorted(cum,cum[-1]/2)]]))
    linear = t*np.array(scale)[:,None]
    if 'sims' in key: linear = np.clip(linear,-1,1)
    close(linear,z['rescaled'])
    pol = REF['v3_polarity'][key]['full_test']
    diff = ci(ids,abs(linear-y)-abs(locked-y),pol['contrasts']['lin_scale_clipped-C_locked'])
    close(free['mean'],pol['mae']['anchor']-pol['mae']['C'])
    close(retained,pol['mae']['anchor']-pol['mae']['C_locked'])
    check('app_unrestricted',9+i,1,[f'{len(ids):,}',f"${gain.mean():+.5f}$",f"${retained:+.5f}$",fraction(retained),interval(diff,4)])
    def contributions(f):
        a = partition(t,f,y)[1]
        return a[2],a[2]+a[3]
    b = z['B1']
    mix = ref['architecture']['contrasts']['50:50 - B1']
    diffs = [ci(ids,a-h,mix[k]) for a,h,k in zip(contributions((t+b)/2),contributions(b),('W_keep','W'))]
    check('app_unrestricted',16+i,1,[interval(x) for x in [ci(ids,parts[2],r['W_keep']),*diffs]])

def unseen(z):
    ids,y = z['ids'],z['y']
    group = source(ids)
    seen = np.isin(group,z['train_sources'])
    shared = np.isin(ids,read('full/qwen_sims')['ids'])
    assert seen[shared].all() and len(set(group[~seen]))==15
    for i,k in enumerate(('T','B1','A','B3','B4','C3','B','C')):
        e = abs(z[k]-y)
        diff = e-abs(z['C']-y)
        q = ci(ids[~seen],diff[:,~seen])
        wins = sum(diff[:,group==g].mean()>0 for g in set(group[~seen]))
        check('app_unseen_overlap',1+i,1,
              [f'{e[:,m].mean():.5f}' for m in (shared,seen&~shared,~seen,seen|~seen)]+
              ([interval(q),str(wins)] if k!='C' else ['Reference','--']))

def ablations(d,z):
    ids,y = z['ids'],z['y']
    loss = lambda k: abs(z[k]-y)
    ref = loss('C')
    def pair(k,n):
        return [f'{loss(k).mean():.5f}',interval(ci(ids,loss(k)-ref),n) if k!='C' else 'Reference']
    if d in PAIR:
        for i,k in enumerate(('C','B3','B4','C3','NoRefresh','Scalar_L1','NoPolarity','NoSoftmin',
                              'Direct','B1_Large_NoSSD','B1_Direct_NoSSD')):
            check('app_ablations',i+1,1+2*PAIR.index(d),pair(k,4))
        a,b,c,h = map(loss,('B1','C','B1_NoSSD','OP_NoSSD'))
        check('app_ablations',13+PAIR.index(d),1,[f'{x.mean():.5f}' for x in (a,b,c,h)]+[interval(ci(ids,(a-b)-(c-h)))])
    check('app_ablations',16+list(DS).index(d),1,pair('validation',5)+pair('kappa0',5))

def profiles():
    with (ART/'profile_clean.json').open() as f:
        groups = json.load(f)
    methods = ('B1','OnePass','Batch4','SharedKV')
    observed = {}
    for r in groups:
        key = DS[r['dataset']],r['bucket'].replace('tokens_','').replace('_','--'),r['batch']
        observed[key] = np.array([np.median(r['ms'][m]) for m in methods])
    assert len(observed)==24
    with (ART/'profile_clean.csv').open() as f:
        for r in csv.DictReader(f):
            if r['method'] in methods:
                key = DS[r['dataset']],r['bucket'].replace('tokens_','').replace('_','--'),int(r['batch'])
                close(observed[key][methods.index(r['method'])],float(r['median_ms']))
    for i,(d,b,*_) in enumerate(CELLS['app_profile'][1:],1):
        a = np.stack([observed[d,b,n] for n in (1,4,8)])
        check('app_profile',i,2,[' / '.join(f'{v:.1f}' for v in col) for col in a.T])
    for i,(m,col) in enumerate(zip(methods,np.stack([a/a[1] for a in observed.values()]).T),1):
        check('tab_cost_summary',i,0,['Joint-1' if m == 'B1' else m,'1' if m=='B1' else '4',
                                      f'{np.median(col):.2f}'+r'$\times$',f'{col.min():.2f}--{col.max():.2f}'])

def cross(groups,seed):
    rng = np.random.default_rng(seed)
    donor = rng.permutation(len(groups))
    for i,g in enumerate(groups):
        if groups[donor[i]]==g:
            j = rng.choice(np.flatnonzero((groups!=g)&(groups[donor]!=g)))
            donor[[i,j]] = donor[[j,i]]
    assert (groups!=groups[donor]).all() and (np.bincount(donor)==1).all()
    return donor

def cycle(groups,seed):
    rng = np.random.default_rng(20261213+seed)
    donor = np.empty(len(groups),int)
    for g in np.unique(groups):
        ix = rng.permutation(np.where(groups==g)[0])
        donor[ix] = np.roll(ix,1)
    assert (groups==groups[donor]).all() and (donor!=np.arange(len(groups))).all()
    assert (np.bincount(donor)==1).all()
    return donor

def collate(blocks,matched=False):
    def stack(k):
        return np.stack([b[k][b['paired']] if matched else b[k] for b in blocks])
    for k in ('ids','y'):
        assert (stack(k)==stack(k)[0]).all()
    ids,y = stack('ids')[0],stack('y')[0]
    assert len(ids)==len(set(ids))
    modes = ['clean','A','V','AV']
    p = {k:stack(k) for k in modes}
    w = np.stack([b['weights'] for b in blocks])
    for i,k in enumerate(modes):
        a = w[:,i] if matched else w
        assert (a>=0).all()
        close(a.sum(1),1)
        close((p[k][:,:,:4]*a[:,None,:]).sum(2),p[k][:,:,4])
    mixed = p['clean']-p['A']-p['V']+p['AV']
    if matched:
        w = w[:,0]
    residual = abs(mixed[:,:,4]-w[:,3,None]*mixed[:,:,3]).max()
    return ids,y,p,w,mixed,residual

def components(name,ids,y,p,ref):
    f = p['clean'][:,:,4]
    streams[name] = {}
    def costs(a):
        m = abs(abs(a)-abs(y))
        s = 2*np.minimum(abs(a),abs(y))*(a*y<0)
        close(m+s,abs(a-y))
        return np.stack([m,s])
    for k in ('A','V'):
        shifts = costs(p[k][:,:,4])-costs(f)
        streams[name][k] = {m:ci(ids,x,ref[k][m]) for m,x in zip(('delta_M','delta_S'),shifts)}

def audit():
    row,path = 1,12
    for family,label,sets in [('primary','OnePass',DS),('llama','Llama',PAIR),('direct','Direct',PAIR),('nossd','No SSD',PAIR)]:
        for d in sets:
            key = ('llama_' if family=='llama' else 'qwen_')+d
            full = read('full/'+key)
            ix = np.flatnonzero(full['presence'].all(1))
            blocks = [read(f'{family}/{d}_{s}') for s in SEEDS]
            ids,y,p,w,mix,res = collate(blocks)
            groups = source(ids)
            for z,seed in zip(blocks,SEEDS):
                np.testing.assert_array_equal(z['ix'],ix)
                np.testing.assert_array_equal(z['ids'],full['ids'][ix])
                close(z['y'],full['y'][ix],1e-7)
                np.testing.assert_array_equal(z['donor'],cross(groups,20261213))
                if family=='primary':
                    repeat = read(f'repeat/{d}_{seed}')
                    for k in ('ids','ix','y'): np.testing.assert_array_equal(z[k],repeat[k])
                    np.testing.assert_array_equal(repeat['donor'],cross(groups,20261214))
                    close(repeat['AV'][:,:4]@z['weights'],repeat['AV'][:,4])
                    z['AV2'] = repeat['AV']
            if family=='primary': p['AV2'] = np.stack([z['AV2'] for z in blocks])
            f = p['clean']
            losses = []
            for mode in list(p)[1:]:
                cols = [j for j,r in enumerate(('T','TA','TV','TAV')) if set(r).isdisjoint(mode)]
                assert abs(p[mode][:,:,cols]-f[:,:,cols]).max()==0
                losses.append(f"{(abs(p[mode][:,:,4]-y)-abs(f[:,:,4]-y)).mean():+.5f}")
            for left,right,j in [('clean','A',1),('V','AV',1),('clean','V',2),('A','AV',2)]:
                delta = p[left]-p[right]
                assert (delta[:,:,[0,3-j]]==0).all()
                close(delta[:,:,4],w[:,j,None]*delta[:,:,j]+w[:,3,None]*delta[:,:,3])
            assert res<1.37e-15
            check('app_audit_all',row,0,[label,DS[d],str(len(ids)),*['$'+x+'$' for x in losses]]+
                  ([] if len(losses)==4 else ['n/a'])+[f'{w[:,3].mean():.5f}','0',sci(res)])
            row += 1
            if family in ('primary','llama'):
                components(key,ids,y,p,REF['v3_polarity'][key]['streams'])
            if family!='primary': continue
            for j,k in enumerate('AV',1):
                if not np.all(w[:,j]>0): continue
                dx = f-p[k]
                x,h = [dx[:,:,r]*w[:,r,None] for r in (j,3)]
                df = dx[:,:,4]
                close(x+h,df)
                opp = x*h<0
                cancel = 2*np.minimum(abs(x),abs(h))*opp
                close(abs(x)+abs(h)-abs(df),cancel)
                corr = np.corrcoef(x.ravel(),h.ravel())[0,1]
                share = cancel.sum()/(abs(x).sum()+abs(h).sum())
                check('app_audit_all',path,0,[DS[d],k,*[f'{abs(a).mean():.5f}' for a in (x,h,df)],
                      f'{100*opp.mean():.1f}',f'{100*share:.1f}',f'{corr:.3f}'])
                if d=='mosi':
                    # The prose adds the displayed five-decimal components.
                    printed = round(float(abs(x).mean()),5)+round(float(abs(h).mean()),5)
                    assert f'{printed:.5f}'=='0.08966'
                    close(abs(x).mean()+abs(h).mean(),0.08966551774692777)
                path += 1
    assert row==11 and path==18

def polarity_contrast(d,ids,losses,signs):
    """Resample recipient videos jointly across policies, retaining all seeds."""
    groups,g=np.unique(source(ids),return_inverse=True)
    weights=np.vstack([np.ones(len(groups)),multiplicities(len(groups))])
    def cell(c,k):
        ix=np.nonzero(signs[c]==k)
        group=g[ix[1]]
        count=weights@np.bincount(group,minlength=len(groups))
        total=weights@np.bincount(group,weights=losses[c][ix],minlength=len(groups))
        assert np.all(count>0)
        return count,total/count
    if d=='mosi':
        key='mosi_standardized'
        expected='+0.00954 [0.00068, 0.01894]'
        counts=[]
        gaps=[]
        for k in (-1,0,1):
            nc,c=cell(CROSS,k)
            nw,w=cell(WITHIN,k)
            counts.append(nc+nw)
            gaps.append(c-w)
        values=np.average(gaps,axis=0,weights=counts)
    else:
        key='sims_within_opp_minus_same'
        expected='+0.11774 [0.06963, 0.16642]'
        values=cell(WITHIN,-1)[1]-cell(WITHIN,1)[1]
    lo,hi=np.quantile(values[1:],[.025,.975])
    answer=dict(mean=values[0],lo=lo,hi=hi,groups=len(groups))
    ref=REF['track_y']['sign_effects'][key]
    for name,value in answer.items(): close(value,ref[name])
    assert interval(answer).replace('$','')==expected
    print(key,expected)
    return key,answer

def check_fields(actual, reference, path):
    """Reject missing or extra fields as well as numerical drift."""
    if isinstance(actual, dict):
        assert actual.keys() == reference.keys(), (path, actual.keys() ^ reference.keys())
        for k, value in actual.items():
            check_fields(value, reference[k], f'{path}.{k}')
    else:
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12,
                                   equal_nan=False, err_msg=path)

def direct_reliance(d, primary):
    """Table 9A uses complete recipients, including CH-SIMS singleton sources."""
    direct = [read(f'direct/{d}_{s}') for s in SEEDS]
    for blocks in (primary, direct):
        for b in blocks:
            for k in ('ids', 'ix', 'donor', 'y'):
                np.testing.assert_array_equal(b[k], primary[0][k])
    ids = primary[0]['ids']
    result = dict(n=len(ids))
    costs = {}
    for name, blocks in [('OnePass', primary), ('Direct', direct)]:
        _, y, p, w, mixed, residual = collate(blocks)
        assert residual < 1e-12 and (w == w[:1]).all()
        costs[name] = abs(p['AV'][:,:,4] - y) - abs(p['clean'][:,:,4] - y)
        result[name] = dict(delta_mae=float(costs[name].mean()), w_TAV=float(w[0,3]),
                            mean_abs_I_TAV=float(abs(mixed[:,:,3]).mean()),
                            mean_abs_I_F=float(abs(mixed[:,:,4]).mean()))
    # Pair the two changes in error before averaging seeds and resampling sources.
    gap = ci(ids, costs['Direct'] - costs['OnePass'])
    gap['groups'] = len(np.unique(source(ids)))
    result['direct_minus_onepass'] = gap
    return result

def reconstruct(d,blocks,p,cross_mixed):
    """Use the four clean scores with each fallback, including inactive weights."""
    w=np.stack([b['weights'] for b in blocks])
    assert np.all(w==w[:1])
    heads=p['clean'][:,:,:4]
    shifts=[]
    for i,key in enumerate(('clean','A','V','AV')):
        for j,inputs in enumerate(('T','TA','TV','TAV')):
            if set(inputs).isdisjoint(key):
                shifts.append(abs(p[key][:,:,j]-heads[:,:,j]).max())
            else:
                assert (w[:,i,j]==0).all()
    actual=np.stack([p[k][:,:,4] for k in ('clean','A','V','AV')],axis=1)
    pred=np.sum(w[:,:,None,:]*heads[:,None,:,:],axis=-1)
    def mixed(x):
        return x[:,0]-x[:,1]-x[:,2]+x[:,3]
    result=dict(max_surviving_shift=max(shifts),max_score_residual=abs(pred-actual).max(),
                max_mixed_residual=abs(mixed(pred)-mixed(actual)).max(),
                mean_abs_mixed=abs(mixed(pred)).mean(),ta_full=w[0,0,1],ta_without_vision=w[0,2,1])
    assert max(shifts)==0
    assert result['max_score_residual']<1e-12 and result['max_mixed_residual']<1e-12
    assert round(result['mean_abs_mixed'],5)==dict(mosi=.15567,sims=.10601)[d]
    if d=='mosi':
        assert w[0,0,1]==0 and w[0,2,1]==1
        # Restrict the full-input simplex by availability, even when the
        # deployed fallback assigns zero to an otherwise feasible head.
        feasible=np.array([[set(path).isdisjoint(removed) for path in ('T','TA','TV','TAV')]
                           for removed in ('','A','V','AV')])
        restricted=w[:,:1,:]*feasible
        mass=restricted.sum(axis=2,keepdims=True)
        assert (mass>0).all() and cross_mixed>0
        corners=(restricted/mass) @ heads.transpose(0,2,1)
        close(corners[:,0],actual[:,0])
        close(corners[:,2],corners[:,3])
        value=float(abs(mixed(corners)).mean())
        result['renormalized']=dict(mean_abs_mixed=value,over_cross=float(value/cross_mixed))
    ref=REF['track_y']['deletion'][d]
    assert result.keys()==ref.keys()
    for k,value in result.items():
        if k=='renormalized':
            check_fields(value,ref[k],'deletion.mosi.renormalized')
            print(f"MOSI renormalized deletion |I| {value['mean_abs_mixed']:.5f} "
                  f"({value['over_cross']:.1f}x cross-source)")
        else:
            close(value,ref[k],0 if k!='mean_abs_mixed' else 1e-12)
    print(f"{DS[d]} fallback deletion |I| {result['mean_abs_mixed']:.5f}, "
          f"max reconstruction error {result['max_score_residual']:.3g}")
    return result

def interventions():
    checks=dict(deletion={},sign_effects={},restored_changes={},direct_reliance={})
    table = 'tab_interventions_main'
    panel_a,panel_b=external_replay.table4_panels((ART/(table+'.tex')).read_text())
    assert panel_a+panel_b==CELLS[table]
    index={r[0]:i for i,r in enumerate(panel_a)}
    check(table,1,0,panel_a[1])
    for label,i in index.items():
        if i>=2: check(table,i,0,[label])
    with (ART/'interventions.csv').open() as f:
        refs = {(r['model'],r['dataset'],r['condition'],r['mode']):r for r in csv.DictReader(f)}
    for col,d in enumerate(PAIR):
        primary = [read(f'primary/{d}_{s}') for s in SEEDS]
        checks['direct_reliance'][d] = direct_reliance(d, primary)
        all_ids = primary[0]['ids']
        _,groups,counts = np.unique(source(all_ids),return_inverse=True,return_counts=True)
        keep = counts[groups]>1
        ids = all_ids[keep]
        assert len(ids)==(685,452)[col]
        group=r'\multicolumn{3}{c}{'+DS[d]+f' ($n={len(ids)}$)'+'}'
        check(table,0,col+1,[group])
        overlap = set(all_ids[primary[0]['donor'][keep]]) & set(ids)
        assert (len(overlap),len(ids)-len(overlap))==((685,0),(447,5))[col]
        movement[d],av[d],losses,interaction = {},{},{},{}
        signs={}
        for model in (['OnePass','C3'] if d=='sims' else ['OnePass']):
            for i,c in enumerate((CROSS,WITHIN,ZERO,DELETE)):
                if model=='C3' and c==DELETE: continue
                blocks = [read(f'interventions/{model}/{d}/{c}/{s}') for s in SEEDS]
                for s,b,z in zip(SEEDS,blocks,primary):
                    np.testing.assert_array_equal(b['codes'],[3,2,1,0] if c==DELETE else [3]*4)
                    if c!=DELETE: close(b['weights'],np.tile(b['weights'][0],(4,1)))
                    if c==CROSS:
                        np.testing.assert_array_equal(b['donor'],z['donor'])
                        np.testing.assert_array_equal(b['paired'],keep)
                        if model=='OnePass':
                            for k in ('clean','A','V','AV'): np.testing.assert_array_equal(b[k],z[k])
                    if c==WITHIN:
                        np.testing.assert_array_equal(b['donor'],cycle(source(ids),s))
                recipients,y,p,w,mix,res = collate(blocks,True)
                np.testing.assert_array_equal(ids,recipients)
                close(y,primary[0]['y'][keep])
                f = p['clean']
                if c==CROSS: baseline=f
                np.testing.assert_array_equal(f,baseline)
                magnitude = abs(mix[:,:,4]).mean()
                for mode in ('A','V','AV'):
                    r = refs[model,d,c,mode]
                    x = p[mode]
                    err = abs(x[:,:,4]-y)-abs(f[:,:,4]-y)
                    q = ci(ids,err)
                    close(list(q.values()),[float(r['delta_mae'+s]) for s in ('','_low','_high')])
                    cols = [j for j,t in enumerate(('T','TA','TV')) if set(t).isdisjoint(mode)]
                    excluded = abs(x[:,:,cols]-f[:,:,cols]).max()
                    close(excluded,float(r['max_excluded_shift']))
                    if model=='OnePass': assert excluded==0
                    if c!=DELETE:
                        assert res==float(r['R_I']) and (res<1e-13)==(model=='OnePass')
                    close(magnitude,float(r['mean_abs_I_F'] or r['mean_abs_removal_mixed']))
                if model=='OnePass':
                    av[d][c],losses[c],interaction[c] = q,err,magnitude
                    if c in (CROSS,WITHIN):
                        # Cross-source donors can be singletons outside the recipient cohort.
                        targets=np.stack([b['y'][b['donor'][b['paired']]] for b in blocks])
                        signs[c]=np.sign(targets*y)
                    if c==DELETE:
                        checks['deletion'][d]=reconstruct(d,blocks,p,interaction[CROSS])
                    movement[d][c] = float(abs(p['AV'][:,:,4]-f[:,:,4]).mean())
                    label={CROSS:'Cross-source',WITHIN:'Within-source',ZERO:'Fixed zeroing',DELETE:'Availability deletion'}[c]
                    check(table,index[label],1+3*col,[f'{magnitude:.5f}',sci(res) if c!=DELETE else '--',interval(q)])
                    if c==WITHIN:
                        ref = REF['track_y']['sims_within'] if d=='sims' else json.loads((ART/'mosi_within.json').read_text())
                        components(d+'_within',ids,y,p,ref)
                        if d=='sims':
                            assert not np.any(w[:,1])
                            contexts=checks['audio_context']={}
                            for key,l,r in [('donor','V','AV'),('recipient','clean','A')]:
                                delta=p[l]-p[r]
                                assert not np.any(delta[:,:,[0,2]])
                                target=REF['track_y']['audio_context'][key]
                                stats=ci(ids,abs(delta[:,:,4]),target)
                                err=float(abs(delta[:,:,4]-w[:,3,None]*delta[:,:,3]).max())
                                assert err==target['max_residual'] and err<1e-13
                                contexts[key]=dict(**stats,max_residual=err)
                            print('CH-SIMS audio shifts, zero TA contribution:',contexts)
                        assert round(movement[d][c],3)==(.055,.176)[col]
                if d=='sims' and c in (CROSS,WITHIN):
                    x,t = p['A'][:,:,2],f[:,:,2]
                    _,j = np.nonzero(x*t<0)
                    count = len(j),len(set(j)),len(set(source(ids[j])))
                    assert count==((0,0,0) if model=='OnePass' else [(51,43,27),(43,37,25)][i])
                    flip_ref = REF['track_y']['audio_to_TV'][model][c]
                    assert (w[:,1]==0).all() and (w[:,2]>0).all()
                    # Hold the clean TV term fixed and change only the joint term.
                    swapped=p['A'][:,:,4]
                    restored=f[:,:,4]+w[:,3,None]*(p['A'][:,:,3]-f[:,:,3])
                    close(restored,swapped+w[:,2,None]*(t-x))
                    if model=='OnePass': close(restored,swapped)
                    changes=int(np.count_nonzero(restored*swapped<0))
                    assert changes==flip_ref['restored_changes']==(
                        {CROSS:23,WITHIN:16}[c] if model=='C3' else 0)
                    checks['restored_changes'].setdefault(model,{})[c]=changes
                    print('OpenBank' if model=='C3' else model,c,'TV restoration fused sign changes',changes,'/',t.size)
                    close([abs(x-t).mean(),np.median(abs(x-t)),abs(x-t).max()],
                          [flip_ref[k] for k in ('mean','median','max')])
                    if c==CROSS:
                        z = read('full/qwen_sims')
                        k,offset = ('C',2) if model=='OnePass' else ('C3',1)
                        u,v = z['OP_heads' if k=='C' else 'C3_heads'].transpose(2,0,1)
                        a,b = z['a_y'],z['v_y']
                        g = (abs(u-b)+abs(v-a)-abs(u-a)-abs(v-b)).mean()/2
                        mae = abs(z[k]-z['y']).mean()
                        vals = [f'{mae:.5f}',f'{g:.5f}',sci(abs(x-t).max()),sci(res),f'{len(j)}/{t.size:,}',f'{changes}/{t.size:,}']
                        for row,val in enumerate(vals,1): check('tab_leakage_hook',row,offset,[val])
        assert round(interaction[DELETE]/interaction[CROSS],1)==(9.,2.5)[col]
        key,answer=polarity_contrast(d,ids,losses,signs)
        checks['sign_effects'][key]=answer
        contrast = ci(ids,losses[CROSS]-losses[WITHIN],REF['track_y']['cross_minus_within'][d])
        check(table,index['Cross $-$ within'],1+3*col,['','',interval(contrast)])
        print(DS[d],'cross minus within',interval(contrast).replace('$',''))
    check_fields(checks['direct_reliance'], REF['track_y']['direct_reliance'], 'direct_reliance')
    for d, row in checks['direct_reliance'].items():
        gap = row['direct_minus_onepass']
        print(f"{DS[d]} cross-source AV cost, Direct minus OnePass "
              f"(n={row['n']}, {gap['groups']} sources): {interval(gap).replace('$','')}")
    return checks

def records():
    # Recompute rendered schedules from the independent CSV, and verify recorded
    # parameter totals and literature entries at their original precision.
    with (ART/'training.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    for i,(d,row) in enumerate(zip(DS,rows,strict=True),1):
        assert d==row[0]
        values=list(map(float,row[1:]))
        cfg=REF['calibration'][d]
        schedule=REF['training'][d]
        close(values,[*schedule['epochs'],*schedule['hours'],cfg['kappa'],*cfg['static_simplex'][3]])
        check('app_training',i,0,[DS[d],*row[1:3],*[f'{x:.2f}' for x in values[2:5]],
                                  *[f'{x:.3f}' for x in values[5:]]])
        check('tab_prediction_main',7,i,[format(REF['local_sentillm'][d],'.4f')])
        z=read('full/qwen_'+d)
        check('tab_prediction_main',8,i,[r'\textbf{'+format(abs(z['C']-z['y']).mean(),'.4f')+'}'])
    param_keys = {'Joint-1': 'B1', 'Large Joint-1 (no SSD)': 'B1_Large_NoSSD',
                  'Direct Joint-1 (no SSD)': 'B1_Direct_NoSSD'}
    for i in range(6,14):
        name=CELLS['app_training'][i][0].replace(r'\_','_')
        key = param_keys.get(name, name)
        check('app_training',i,1,[str(REF['params'][key][d]) for d in PAIR])
    for i in range(1,7):
        name=CELLS['tab_prediction_main'][i][0].split()[0]
        check('tab_prediction_main',i,1,[REF['reported_mae'][name][d] for d in DS])

def external():
    def full(d):
        a=read('full/qwen_'+d)
        return a['ids'],a['y']
    def load(model,d,seed,ids):
        a=read(f'external/{model}/{d}_{seed}')
        assert all(x.dtype.kind in 'biuf' for x in a.values())
        return a
    def donors(d,p,seed):
        return read(f'interventions/OnePass/{d}/{p}/{seed}')
    sent=json.loads((ART/'external/sentillm_check.json').read_text())
    out=external_replay.verify(sent,load,full,donors,REF['external_audits'],check)
    table='tab_interventions_main'
    panel_a,panel_b=external_replay.table4_panels((ART/(table+'.tex')).read_text())
    expected=external_replay.main_rows(out)
    assert panel_b==expected
    for i,row in enumerate(expected,len(panel_a)):
        check(table,i,0,row)
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',action='store_true')
    args = parser.parse_args()
    for i,(b,d) in enumerate(CASES):
        key = b+'_'+d
        z = read('full/'+key)
        matched(i,key,d,z)
        gains(i,key,z)
        if b=='qwen': ablations(d,z)
        if key=='qwen_sims': gains(6,key,z,True)
        if d=='simsv2': unseen(z)
    print('Tables 2B, 6–8 and 11 passed. 30 matched rows, 24 source intervals, 15 unseen sources.')
    check('tab_leakage_hook',0,0,['CH-SIMS','OpenBank','OnePass'])
    for row,name in enumerate(['Joint-4','Text+3Joint','OpenBank'],2):
        label=CELLS['app_ablations'][row][0]
        assert label.split()[0]==name
        check('app_ablations',row,0,[label])
    profiles()
    print('Tables 3 and 10 passed. 24 measured latency configurations.')
    audit()
    checks=interventions()
    assert len(streams)==8
    print('Tables 1, 4A and 9 passed. 10 isolation audits, 6 dual paths, 32 single-stream intervals.')
    records()
    ext=external()
    assert set(results)==set(CELLS) and len(results)==12
    print('Tables 2A, 4B, 5 and 12 passed. All 12 tables checked, including 9 external records and the CPU probe.')
    OUT.mkdir(exist_ok=True)
    report = dict(checked_cells=results,streams=streams,movement=movement,paired=av,interventions=checks,external=ext)
    (OUT/'recomputed.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.figures:
        from figures import render
        render(report)
        print('Vector Figure 2 written to replay_outputs/fig2_auditing.pdf')

if __name__=='__main__':
    main()
