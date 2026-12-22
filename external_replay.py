"""Independent replay of Tables 4B and 12 from the CPU probe receipt and nine numeric records."""
import re
import numpy as np

C,W,I,R='cross_source','within_source','input_zero','repr_zero'
POLICIES=(C,W,I,R)
DATASETS=(('mse_adapter','mosi'),('mse_adapter','sims'),('mtfn','sims'))
DONORS=(1111,2222,3333)
SEEDS={'mse_adapter':DONORS,'mtfn':(1111,1112,1113)}
NAMES={'mosi':'MOSI','sims':'CH-SIMS'}

def same(x,ref):
    if isinstance(x,dict):
        assert x.keys()==ref.keys(), (x.keys(),ref.keys())
        for k,v in x.items():
            same(v,ref[k])
    elif x is None or isinstance(x,str):
        assert x==ref
    else:
        np.testing.assert_allclose(x,ref,atol=1e-12,rtol=0,equal_nan=False)

def validate_clean(z,mt,d,ref):
    # Reproduce native clean scoring. Clipping is never applied to intervention scores.
    x=z['clean'][:,3] if mt else z['clean']
    y=z['y'].astype('f')
    x=x.astype('f')
    if d=='sims':
        x=x.clip(-1,1)
    values=dict(MAE=float(abs(x-y).mean()),Corr=float(np.corrcoef(x,y)[0,1]))
    if mt:
        pred,truth=x>0,y>0
        values['Mult_acc_2']=float((pred==truth).mean())
        values['F1_score']=sum((truth==b).mean()*2*((truth==b)&(pred==b)).sum()/
                               ((truth==b).sum()+(pred==b).sum()) for b in (True,False))
    if mt or d=='mosi':
        values={k:round(float(v),4) for k,v in values.items()}
        if not mt:
            values['MAE']=float(np.float32(values['MAE']))
    same(values,ref['observed'])
    same(z['archive'],[ref['archive'][k] for k in values])
    diff={k:abs(x-v) for (k,x),v in zip(values.items(),z['archive'],strict=True)}
    same(diff,ref['absolute_error'])
    assert max(diff.values())<3e-8
    return float(max(diff.values()))

def verify_alignment(units,ids,labels,donor_map,d):
    for z,seed in zip(units,DONORS,strict=True):
        assert z['donor_seed']==seed
        same(z['y'],labels)
        for p in (C,W):
            base=donor_map(d,p,seed)
            rows=base['ix']
            np.testing.assert_array_equal(base['ids'],ids[rows])
            np.testing.assert_array_equal(rows[base['paired']],z['matched'])
            np.testing.assert_array_equal(np.sort(base['donor']),np.arange(len(rows)))
            expected=np.arange(len(ids))
            expected[rows]=rows[base['donor']]
            np.testing.assert_array_equal(expected,z[p+'_donor'])
            j=z['matched']
            assert len(set(expected[j])-set(j))==(5 if p==C and d=='sims' else 0)

def estimate(model,d,units,ids,ref):
    mt=model=='mtfn'
    keys=[f'{d}_{s}' for s in SEEDS[model]]
    err=max(validate_clean(z,mt,d,ref['clean'][k]) for z,k in zip(units,keys,strict=True))
    j=units[0]['matched']
    y=units[0]['y'][j]
    src=[s.split('$_$')[0] for s in ids[j]]
    groups,index=np.unique(src,return_inverse=True)
    n=len(groups)
    assert (len(j),n)==((685,31) if d=='mosi' else (452,54))
    draws=np.random.default_rng(20261213).integers(n,size=(5000,n))
    # Each resampled video contributes all its matched clips, including repeats.
    def total(v):
        sums=np.bincount(index,weights=v,minlength=n)
        return np.r_[sums.sum(),sums[draws].sum(axis=1)]
    sizes=total(np.ones(len(j)))
    def interval(v):
        lo,hi=np.percentile(v[1:],[2.5,97.5])
        return dict(mean=float(v[0]),lo=float(lo),hi=float(hi),groups=n)
    def ci(v):
        return interval(total(v.mean(axis=0))/sizes)
    def stack(name):
        return np.stack([z[name][j] for z in units]).astype(float)
    res=dict(max_error=err,n=len(j),groups=n,AV={})
    clean=stack('clean')
    if mt:
        def corr(x,t):
            return None if np.ptp(x)==0 or np.ptp(t)==0 else float(np.corrcoef(x,t)[0,1])
        res.update(auxiliary={},excluded_max={},by_policy={},zero_comparison={})
        labels=stack('aux_labels')
        for i,k in enumerate(keys):
            heads=res['auxiliary'][k]={}
            for h,name in enumerate('TAV'):
                x=clean[i,:,h]
                heads[name]=dict(variance=float(x.var()),corr_unimodal=corr(x,labels[i,:,h]),
                                 corr_multimodal=corr(x,y))
            z=units[i]
            assert (z['zero_encoder_l2'][1]>0 and
                    np.all((z['zero_encoder_l2']>0)==(z['zero_encoder_active_dims']>0)) and
                    np.all(z['zero_encoder_active_dims']<=z['zero_encoder_dims']))
        base=clean[:,:,3]
        mixed={}
        pred={}
        for p in POLICIES:
            shifts=res['excluded_max'][p]={}
            corners={}
            for c in ('A','V','AV'):
                a=stack(p+'_'+c)
                shifts[c]={name:float(abs(a[:,:,h]-clean[:,:,h]).max())
                           for h,name in enumerate('TAV') if name not in c}
                assert max(shifts[c].values())==0
                score=pred[p,c]=a[:,:,3]
                loss=abs(score-y)-abs(base-y)
                corners[c]=dict(utility=ci(loss),sensitivity=ci(abs(score-base)),
                                utility_per_seed=dict(zip(keys,loss.mean(1).tolist())))
            mixed[p]=abs((pred[p,'AV']-pred[p,'V'])-(pred[p,'A']-base))
            res['by_policy'][p]=dict(mean_abs_I=ci(mixed[p]),corners=corners)
        res['abs_I_difference']=ci(mixed[I]-mixed[R])
        for c in ('A','V','AV'):
            a,b=pred[I,c],pred[R,c]
            flips=a*b<0
            res['zero_comparison'][c]=dict(polarity_flips=int(flips.sum()),pairs=flips.size,
                flip_rate=ci(flips),abs_shift=ci(abs(a-b)),signed_shift=ci(a-b),
                mae_difference=ci(abs(a-y)-abs(b-y)))
            if c=='V':
                res['flips_by_seed']=flips.sum(1).tolist()
        swapped={p:pred[p,'AV'] for p in (C,W)}
    else:
        base=clean
        swapped={p:stack(p) for p in (C,W)}
        res['unchanged']={p:int(stack(p+'_equal').sum()) for p in (C,W)}
        res['rates']={}
        for p in ('clean',C,W):
            fail,zero=stack(p+'_failed'),stack(p)==0
            res['rates'][p]=dict(failures=int(fail.sum()),zeros=int(zero.sum()),pairs=zero.size,
                                 failure_rate=float(fail.mean()),exact_zero_rate=float(zero.mean()))
    loss={}
    cells={}
    av=res['AV']
    for p,f in swapped.items():
        move=abs(f-base)
        loss[p]=abs(f-y)-abs(base-y)
        # Donors are full-test indices, even for singleton sources outside j.
        sign=np.stack([np.sign(y*z['y'][z[p+'_donor'][j]]) for z in units])
        strata={}
        for k,key in ((1,'same'),(-1,'opposite'),(0,'neutral')):
            take=sign==k
            strata[key]=dict(n=int(take.sum()),sensitivity=float(move[take].mean()),
                             utility=float(loss[p][take].mean()))
            mass=total(take.sum(0))
            assert np.all(mass>0)
            cells[p,k]=(mass,total((take*loss[p]).sum(0))/mass)
        av[p]=dict(sensitivity=ci(move),utility=ci(loss[p]),strata=strata)
    av['cross_minus_within']=ci(loss[C]-loss[W])
    if d=='mosi':
        effect=sum((cells[C,k][0]+cells[W,k][0])*(cells[C,k][1]-cells[W,k][1])
                   for k in (-1,0,1))/(2*len(units)*sizes)
        av['sign_standardized_cross_minus_within']=interval(effect)
    else:
        av['within_opposite_minus_same']=interval(cells[W,-1][1]-cells[W,1][1])
    same(res,{k:v for k,v in ref.items() if k!='clean'})
    return res

def scientific(x):
    if not x:
        return '0'
    a,e=f'{x:.2e}'.split('e')
    return '$' + a + r'\times10^{' + str(int(e)) + '}$'

def ci_text(v):
    return f"${v['mean']:+.5f}$ $[{v['lo']:.5f}, {v['hi']:.5f}]$"

def table4_panels(tex):
    """Parse each ruled grid separately. A row in B cannot stand in for a contrast in A."""
    grids=re.findall(r'\\begin\{tabular\*\}(.*?)\\end\{tabular\*\}',tex,re.S)
    assert len(grids)==2
    def rows(grid,title):
        heading=r'\textbf{'+title+'}'
        assert grid.count(heading)==1
        return [line[:-2].rstrip().split(' & ') for line in grid.splitlines()
                if ' & ' in line and line.endswith(r'\\')]
    a=rows(grids[0],'A. OnePass interventions')
    b=rows(grids[1],'B. External audits of published architectures')
    assert len(a)==7 and len(b)==3 and all(len(r)==3 for r in b)
    assert a[1]==['Condition',*([r'$|I|$',r'$R_I$',r'$\Delta$MAE [95\% CI]']*2)]
    assert [r[0] for r in a[2:]]==['Cross-source','Within-source','Fixed zeroing',
                                   'Availability deletion','Cross $-$ within']
    assert all(len(r)==7 for r in a[1:])
    return a,b

def main_rows(results):
    """Format Table 4B directly from replayed outcomes, independently of Table 12."""
    sent=results['sentillm']
    u,v=sent['mosi'],sent['sims']
    for h in (u,v):
        assert h['focus_out_max_shift']==h['focus_replacement_state_max_shift']==0
        assert h['nonzero_grad_tensors']==0 and h['disconnected_grad_tensors']==h['parameter_tensors']
        assert f"{h['query_control_state_max_shift']:.3f}"==f"{u['query_control_state_max_shift']:.3f}"
    attention=f"{u['internal_attention_max_shift']:.3f}/{v['internal_attention_max_shift']:.3f}"
    mt=results['mtfn']['sims']
    stats=mt['zero_comparison']['V']
    counts=mt['flips_by_seed']
    assert sum(counts)==stats['polarity_flips']
    mse=results['mse_adapter']['mosi']
    cross,within=[f"{mse['unchanged'][p]:,}/{mse['n']*len(SEEDS['mse_adapter']):,}" for p in (C,W)]
    return [
        [f"SentiLLM (rev. {sent['git_head'][:7]}, {u['heads']}/{v['heads']} heads)",
         'Replace focus context',
         f"Attention {attention}, focus and state {u['focus_out_max_shift']:g} "
         f"({u['nonzero_grad_tensors']}/{u['parameter_tensors']} grads), query control {u['query_control_state_max_shift']:.3f}"],
        ['MTFN (CH-SIMS)','Zero visual input vs. vector',
         f"{sum(counts)}/{mt['n']*len(SEEDS['mtfn']):,} opposite signs ({', '.join(map(str,counts))} by seed), "
         +r'visual $\Delta$MAE '+f"${stats['mae_difference']['mean']:+.5f}$"],
        ['MSE-Adapter (MOSI)','Swap audio and vision',f'{cross} cross and {within} within unchanged']]

def verify(sent,load,full,donors,reference,check):
    """Read only observations and design maps for computation. References are assertions."""
    same(sent,reference['sentillm'])
    assert sent['status']=='PASS' and sent['git_head'].startswith('9042843')
    out={'sentillm':sent}
    def row(i,values):
        check('app_external',i,0,values)
    for i,d in enumerate(('mosi','sims'),1):
        h=sent[d]
        assert h['heads']==4*i and h['layernorm_eps']==1e-5
        assert h['disconnected_grad_tensors']==h['parameter_tensors']==4
        assert h['nonzero_grad_tensors']==h['focus_out_max_shift']==h['focus_replacement_state_max_shift']==0
        assert min(h[k+'_max_shift'] for k in ('internal_attention','query_control_state','ambient_gate'))>0
        row(i,[str(h['heads']),format(h['internal_attention_max_shift'],'.3f'),'0','0','0/4',
               format(h['query_control_state_max_shift'],'.3f'),format(h['ambient_gate_max_shift'],'.3f'),
               scientific(h['ambient_state_max_shift'])])
    for i,(model,d) in enumerate(DATASETS):
        ids,labels=full(d)
        units=[load(model,d,seed,ids) for seed in SEEDS[model]]
        verify_alignment(units,ids,labels,donors,d)
        rec=estimate(model,d,units,ids,reference[model][d])
        out.setdefault(model,{})[d]=rec
        av=rec['AV']
        if model=='mse_adapter':
            for k,(p,label) in enumerate(((C,'Cross'),(W,'Within'))):
                r=rec['rates'][p]
                assert r['failures']==rec['rates']['clean']['failures']==0
                row(4+2*i+k,[NAMES[d],label,scientific(rec['max_error']),r'0.0\%',
                             f"{rec['unchanged'][p]:,}/{r['pairs']:,}",
                             ci_text(av[p]['sensitivity']),ci_text(av[p]['utility'])])
        else:
            for k,(p,label) in enumerate(zip(POLICIES,['Cross','Within','Input zero','Vector zero'])):
                a=rec['by_policy'][p]
                u=a['corners']
                row(9+k,[label,format(a['mean_abs_I']['mean'],'.5f'),
                         *[f"${u[h]['utility']['mean']:+.5f}$" for h in 'AV'],ci_text(u['AV']['utility'])])
            v=rec['zero_comparison']['V']
            row(18,['Vision only',f"{v['polarity_flips']}/{v['pairs']:,}",
                    ', '.join(map(str,rec['flips_by_seed'])),ci_text(v['mae_difference'])])
        key='within_opposite_minus_same' if d=='sims' else 'sign_standardized_cross_minus_within'
        row(14+i,['MTFN' if model=='mtfn' else 'MSE-Adapter',NAMES[d],'Cross minus within',
                  ci_text(av['cross_minus_within']),'Opp. minus same' if d=='sims' else 'Standardized',
                  ci_text(av[key])])
    return out
