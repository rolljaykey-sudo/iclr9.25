"""B controls. Four output column names are storage slots only in these controls."""
from functools import partial
from types import MethodType
from copy import deepcopy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from comor_v2.stage3_v3 import ROLES, model as base, training as tr
from .controls import connected


def setup(m):
    # All queries read the same multimodal replay. No cross-query attention.
    m.nq = {'B1':1,'B2':1,'B3':4,'B4':3}[m.arm]
    if m.arm=='B1':
        for r in ROLES[:-1]:
            del m.outputs[r]
    if m.nq==1:
        m.cues=nn.Parameter(m.cues[-1:].detach().clone())
    if m.nq==4:
        m.cues=nn.Parameter(torch.cat([m.cues[:1],m.cues]).detach().clone())
    for layer in m.layers:
        att=layer.self_attn
        if m.arm!='B4':
            att.forward=MethodType(connected,att)
        for proj in [att.q_proj,att.v_proj]:
            if 'TA' in proj.adapters:
                if m.nq==4:
                    proj.adapters['Q4']=deepcopy(proj.adapters['TAV'])
                    nn.init.kaiming_uniform_(proj.adapters['Q4'].down.weight,a=5**.5)
                if m.nq==1:
                    for r in ('TA','TV'):
                        del proj.adapters[r]
                proj.nq=m.nq
                proj.forward=MethodType(project,proj)
    for site in m.refresh:
        if m.nq==1:
            site.queries=nn.Parameter(site.queries[-1:].detach().clone())
            site.gains=nn.Parameter(site.gains[-1:].detach().clone())
            del site.ta_proj,site.tv_proj
        if m.nq==4:
            site.queries=nn.Parameter(torch.cat([site.queries[:1],site.queries]).detach().clone())
            site.gains=nn.Parameter(torch.cat([site.gains[:1],site.gains]).detach().clone())
    m._fit_names=frozenset(k for k,p in m.named_parameters() if p.requires_grad)
    m.forward=MethodType(full,m)


def project(self, hidden):
    c,frozen=base._block_context.get()
    start=hidden.shape[1]-self.nq*2
    segments=[('T',0,c),('Mbank',c,c+9),('TAV',c+9,start)]
    segments.extend((r,start+i*2,start+i*2+2)
                    for i,r in enumerate(('Q4','TA','TV','TAV')[-self.nq:]))
    return self.base(hidden)+torch.cat([self.adapters[r](hidden[:,a:b]) for r,a,b in segments],dim=1)


def refresh(site,x,slots,present,n):
    # Same key/value transforms and learned projection budget as V3 for the private queries.
    q=x[:,-2*n+1::2]
    dt=q.dtype
    mag=(q.float().square().mean(-1,keepdim=True)+1e-6).sqrt()
    unit=(q.float()/mag).to(dt)
    q=torch.bmm(unit.transpose(0,1),site.queries.to(dt).transpose(1,2)).transpose(0,1)
    def linear(l,u):
        return torch.nn.functional.linear(u,l.weight.to(dt))
    def bank(j,k,v,proj,alt):
        sl=slots[j].to(dt)
        a=((q@linear(k,sl).transpose(1,2)).float()/8.).softmax(-1).to(dt)@linear(v,sl)
        y=linear(proj,a)
        if n>1:
            choose=torch.arange(n,device=q.device)==n-3+j
            y=torch.where(choose[None,:,None],linear(alt,a),y)
        return y*present[:,j,None,None]
    a=bank(0,site.a_key,site.a_val,site.tav_a_proj,getattr(site,'ta_proj',None))
    v=bank(1,site.v_key,site.v_val,site.tav_v_proj,getattr(site,'tv_proj',None))
    update=(a+v).float()/present.sum(-1).clamp_min(1).sqrt()[:,None,None]
    delta=site.gains[None,:,None]*mag.detach()*update
    out=x.clone()
    out[:,-2*n+1::2]=x[:,-2*n+1::2]+delta.to(dt)
    return out


def full(self,batch,ssd_actions=None):
    present=base.effective_presence(batch,ssd_actions)
    c=batch['clean_width']
    b=len(present)
    dev=present.device
    n=self.nq
    # Reuse the original text, bank and replay layout. Drop the two early cue pairs.
    emb=self.backend.embed(batch['input_ids'])
    banks,slots=[],[]
    for j,name in enumerate(base.MODALITIES):
        length=batch[name+'_lengths'].to(dev).masked_fill(~present[:,j],0)
        sl=self.encoders[j](batch[name],length)
        slots.append(sl)
        banks.append((self.bank[j](sl)*self.embedding_rms).to(emb.dtype))
    x=torch.cat([emb[:,:c+1],*banks,emb[:,c+13:-2],self.cues.reshape(1,2*n,-1).expand(b,-1,-1).to(emb.dtype)],1)
    length=x.shape[1]
    start=length-n*2
    ix=torch.arange(length,device=dev)
    r=batch['n_replay']
    early=batch['n_words']-r
    clean=ix[:c]<=batch['t_idx'][:,None]
    allowed=torch.eye(length,device=dev,dtype=torch.bool).expand(b,length,length).clone()
    pos=torch.zeros((b,length),device=dev,dtype=torch.long)
    allowed[:,:c,:c]|=(clean[:,:,None]&clean[:,None,:]).tril()
    pos[:,:c]=(ix[:c]+8)*clean
    for j in range(2):
        seg=slice(c+1+4*j,c+5+4*j)
        live=present[:,j]
        allowed[:,seg,c]|=live[:,None]
        allowed[:,seg,seg]|=live[:,None,None]&torch.ones((4,4),device=dev,dtype=torch.bool).tril()
        pos[:,seg]=(ix[seg]-c)*live[:,None]
        allowed[:,c+9:,seg]|=live[:,None,None]
    allowed[:,c+9:,1:c]|=(ix[None,1:c]<=early[:,None])[:,None,:]
    allowed[:,c+9:,c]=True
    use=(ix[None,c+9:start]-(c+9))<r[:,None]
    allowed[:,c+9:,c+9:start]|=(ix[c+9:,None]>=ix[None,c+9:start])&use[:,None,:]
    pos[:,c+9:start]=(ix[None,c+9:start]-c+early[:,None])*use
    for i in range(n):
        cue=slice(start+i*2,start+i*2+2)
        allowed[:,cue,cue]|=torch.ones((2,2),device=dev,dtype=torch.bool).tril()
        pos[:,cue]=batch['n_words'][:,None]+torch.arange(9,11,device=dev)
    mask=allowed[:,None]
    for i,layer in enumerate(self.layers):
        if self.refresh_at<=i<self.refresh_at+len(self.refresh):
            x=refresh(self.refresh[i-self.refresh_at],x,slots,present,n)
        block=partial(self._block,layer,mask,pos,c)
        x=checkpoint(block,x,use_reentrant=False) if self.training and self.checkpointing else block(x)
    states=list(x[:,start+1::2].unbind(1))
    if self.arm=='B4':
        states.insert(0,x[torch.arange(b,device=dev),batch['t_idx']])
    if self.arm=='B2':
        states=states*4
    heads={r:self.outputs[r](self.backend.norm(t)) for r,t in zip(self.outputs,states)}
    if self.arm=='B1':
        heads={r:heads['TAV'] for r in ROLES}
    return dict(heads,presence=present)


def ensemble_step(m,window,ds,clocks,ssd,joint):
    device=next(m.parameters()).device
    english=ds in ('mosi','mosei')
    actions=[tr.sample_ssd(len(b['labels']),ssd) for b in window]
    n=sum(len(b['labels']) for b in window)
    nt=sum(int((b['labels']!=0).sum()) for b in window) if english else n
    active=('T','M') if joint else ('M',)
    for r in active:
        clocks[r].optimizer.zero_grad(set_to_none=True)
    total=0.
    empty=0
    for raw,action in zip(window,actions):
        batch=tr._on_device(raw,device)
        y=batch['labels'].reshape(-1).float()/tr.DATASETS[ds]['scale']
        target=tr.histogram_targets(y)
        out=m(batch,ssd_actions=action.to(device))
        empty+=int((~out['presence'].any(-1)).sum())
        keep=y!=0 if english else torch.ones_like(y,dtype=torch.bool)
        def endpoint(r):
            val,pol=tr._endpoint_terms(out[r],y,target,english)
            return val.sum()/n+pol[keep].sum()/max(1,nt)
        roles={'B1':ROLES[-1:],'B4':ROLES[1:]}.get(m.arm,ROLES)
        loss=torch.stack([endpoint(r) for r in roles]).mean()
        if len(roles)>1:
            e=torch.stack([(out[r]['score'].float()-y).abs() for r in roles],-1)
            loss=loss-.005*(torch.logsumexp(-e/.05,-1)-base.math.log(len(roles))).sum()/n
        if m.arm=='B4':
            loss=.65*loss+(.35*endpoint('T') if joint else 0.)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        total+=float(loss.detach())
    for r in active:
        clocks[r].step()
    return total,n,empty
