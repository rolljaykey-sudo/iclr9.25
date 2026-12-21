"""Run the production geometry, decoder, refresh and calibration on tiny CPU inputs."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',USE_TF='0',USE_FLAX='0')
from fractions import Fraction as Q
import numpy as np
import torch
from comor_v2.stage3_v3 import model
from p0v3 import controls, scoring
from acl_suppl_zero import interventions as iv
from no_ssd_ablation.contracts import tiny, clip, collate, synthetic_table
from scripts.run_cross_swaps import permutation

if not __debug__:
    raise RuntimeError('Run without -O')
torch.set_num_threads(1)

def donors(ids):
    groups = np.array([k.partition('$_$')[0] for k in ids])
    for seed in (20261213,20261214):
        perm = permutation(ids,seed)
        np.testing.assert_array_equal(perm,permutation(ids,seed))
        assert (np.bincount(perm,minlength=len(ids))==1).all()
        assert (groups[perm]!=groups).all()
    for seed in (1111,2222,3333):
        p = iv.derangement(ids,seed)
        assert (p!=np.arange(len(p))).all() and (groups[p]==groups).all()
        assert (np.bincount(p,minlength=len(ids))==1).all()
        for g in np.unique(groups):
            ix = np.where(groups==g)[0]
            j = ix[0]
            visited = set()
            while j not in visited:
                visited.add(j)
                j = p[j]
            assert visited==set(ix)
    print('Donors passed both cross-source draws and three within-source cycles.')
    return iv.derangement(ids,1111)

def geometry(batch):
    mask,pos = model.build_geometry(batch,batch['presence'])
    opened,p = controls.geometry('C3',batch,batch['presence'])
    c = batch['clean_width']
    expected = mask.clone()
    expected[:,:,c+9:c+13,c+1:c+9] = True
    assert torch.equal(pos,p) and torch.equal(expected,opened)
    assert (opened!=mask).sum()==16*len(pos)
    for i,(n,r,t) in enumerate(zip(batch['n_words'],batch['n_replay'],batch['t_idx'])):
        assert pos[i,c+1:c+9].tolist()==list(range(1,9))
        assert pos[i,c+9:c+13].tolist()==[int(t)+9,int(t)+10]*2
        assert pos[i,c+13:c+13+r].tolist()==list(range(9+int(n-r),9+int(n)))
        assert pos[i,-2:].tolist()==[int(n)+9,int(n)+10]

@torch.no_grad()
def decoder():
    torch.manual_seed(471)
    rows = [clip(i,8+i*5) for i in range(9)]
    ids = np.array([f'v{i//3}$_${i%3}' for i in range(len(rows))])
    for row,key in zip(rows,ids): row['id']=str(key)
    d = donors(ids)
    geometry(collate(rows))
    net = tiny().eval()
    refresh = [m for m in net.modules() if isinstance(m,model.SiteRefresh)]
    calls = []
    for m in refresh:
        m.register_forward_hook(lambda module,args,out: calls.append(module))
    # Fit actual temperatures, median mixing and simplex on a separate fixture.
    train = synthetic_table()
    ctx = scoring.fit_context(train,'mosi','fixture')
    scores,code = scoring.matrix(train,'mosi','fixture',ctx)
    fitted = scoring.fit_mix(scores,code,train['z'],range(4),'fixture')
    assert (fitted>=0).all() and np.allclose(fitted.sum(1),1)
    assert 0<=ctx['kappa']<=1 and min(ctx['temperatures'])>0
    # Use a fixed interior point to expose every path even if an optimum is sparse.
    weights = fitted.copy()
    weights[3] = [.1,.2,.3,.4]
    ctx['static_simplex'] = weights
    def run(batch):
        return iv.forward(net,batch,[np.arange(len(rows))],collate,'mosi',ctx,'cpu')
    for arm in ('OnePass','C3'):
        if arm=='C3': controls.configure(net,arm)
        clean,codes = run(rows)
        assert (codes==3).all()
        p = iv.simulate(run,rows,clean,iv.WITHIN,np.ones(len(ids),bool),d)
        iv.validate(dict(p,ids=ids),arm,iv.WITHIN,weights)
        deltas = {k:abs(p[k]-clean).max(0) for k in ('A','V','AV')}
        for k,v in deltas.items():
            assert v[0]==0.0 and v[3]>0
            if arm=='OnePass':
                assert all((v[j]>0)==(m in k) for j,m in enumerate('AV',1))
            print(arm,k,'max |shift| [T TA TV TAV]',v[:4])
        mix = iv.differences(p)
        residual = abs(mix[:,4]-weights[3,3]*mix[:,3]).max()
        if arm=='OnePass':
            assert residual<1e-13
        else:
            assert deltas['A'][2]>0 and residual>1e-10
        print(arm,'interaction residual',residual)
    assert refresh and calls==refresh*8

def algebra():
    def mixed(f):
        return f(1,1)-f(0,1)-f(1,0)+f(0,0)
    assert mixed(lambda a,v:a*v)==1
    polarity = lambda a,v: Q(a-v,2)
    assert mixed(polarity)==0 and mixed(lambda a,v:abs(polarity(a,v)))==-1
    def additive(i,j,remove):
        a,v = Q(i,2),Q(j,2)
        w = (1,i,j,3*i*j) if remove else (1,1,1,3)
        return sum(k*x for k,x in zip(w,(0,a,v,a+v)))/sum(w)
    assert mixed(lambda i,j:additive(i,j,True))==Q(1,6)
    assert mixed(lambda i,j:additive(i,j,False))==0
    for t in (-2,1):
        for y in range(-3,4):
            for p in (-3,-1,1,2):
                M = abs(abs(p)-abs(y))
                S = 2*min(abs(p),abs(y))*(p*y<0)
                assert abs(p-y)==M+S
                masks = (t*y>0 and p*y>0,t*y>0 and p*y<0,t*y<0 and p*y<0,t*y<0 and p*y>0,y==0)
                gain = abs(t-y)-abs(p-y)
                assert sum(masks)==1 and sum(m*gain for m in masks)==gain
                assert abs(p)+abs(y)-abs(p+y)==2*min(abs(p),abs(y))*(p*y<0)
    print('Exact routing, polarity and deletion examples passed. MAE, five-way partition and cancellation passed.')

if __name__=='__main__':
    algebra()
    decoder()
    if os.getenv('ONEPASS_CHECK_IMPORTS')=='1':
        import scripts.check_imports
