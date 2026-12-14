"""Controlled V3 inference benchmark. Exact same trained projections, masks and token positions."""
from time import perf_counter
from functools import partial
import gc
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from comor_v2.stage3_v3 import model as base, prepared
from comor_v2.stage2.data import PreparedDataset
from comor_v2.stage3 import training as tr
from .common import *
from . import scoring as sc

METHODS=('OnePass','SingleTAV','Sequential','Batch4','SharedKV')


class Flops(TorchDispatchMode):
    """Dense executed multiply-add count, 2 FLOPs/MAC. Includes masked/padded products."""
    def __init__(self):
        super().__init__()
        self.total=0
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        name=func._schema.name
        if name in ('aten::mm','aten::bmm','aten::addmm','aten::baddbmm','aten::linear','aten::matmul'):
            self.total+=2*out.numel()*args[int('add' in name)].shape[-1]
        if name=='aten::convolution':
            self.total+=2*out.numel()*args[1][0].numel()
        return out


def refresh_one(site,x,slots,j):
    dt=x.dtype
    mag=(x.float().square().mean(-1,keepdim=True)+1e-6).sqrt()
    q=F.linear((x.float()/mag).to(dt),site.queries[j].to(dt))
    def fc(l,z):
        return F.linear(z,l.weight.to(dt))
    def part(z,k,v,proj):
        z=z.to(dt)
        w=((q[:,None]@fc(k,z).transpose(1,2)).float()/8.).softmax(-1).to(dt)
        return fc(proj,(w@fc(v,z))[:,0])
    if j!=1:
        a=part(slots[0],site.a_key,site.a_val,site.ta_proj if j==0 else site.tav_a_proj)
    if j!=0:
        v=part(slots[1],site.v_key,site.v_val,site.tv_proj if j==1 else site.tav_v_proj)
    update=a if j==0 else (v if j==1 else (a+v)*(2**-.5))
    return x+(site.gains[j]*mag*update.float()).to(dt)


class Benchmark:
    def __init__(self,model,raw,device):
        self.m=model
        self.raw=tr._on_device(raw,device)
        self.device=device
        self.B,self.length=raw['input_ids'].shape
        self.c=c=raw['clean_width']
        # Only the pre-replay words are ancestors of the TAV output.
        self.early=int((raw['n_words']-raw['n_replay']).max())
        self.keep=[c,c,c,self.early+1 if self.early else 0]
        assert base.effective_presence(raw).all()
        self.col=[[],[(c,c+5,'Mbank'),(c+9,c+11,'TA')],
             [(c,c+1,'Mbank'),(c+5,c+9,'Mbank'),(c+11,c+13,'TV')],
             [(c,c+9,'Mbank'),(c+13,self.length,'TAV')]]
        self.ix=torch.arange(self.B,device=device)
        self.pres=self.raw['presence'].bool()
        self.compiled={}

    def layout(self,mode):
        # Shape/role metadata is input independent for fixed widths and cached across calls.
        if mode in self.compiled:
            return self.compiled[mode]
        if mode=='Batch4':
            roles=range(4)
        else:
            roles=[mode[0]]
        suffix=mode!='Batch4' and mode[1]=='suffix'
        layouts=[]
        for r in roles:
            k=self.keep[r]
            spans=[(0,k,'T')] if k and not suffix else []
            spans+=self.col[r]
            layouts.append(spans)
        width=max(sum(b-a for a,b,_ in ss) for ss in layouts)
        bank=[]
        for row,(r,spans) in enumerate(zip(roles,layouts)):
            start=0
            key=torch.arange(self.keep[r] if suffix else 0,device=self.device)
            col=[]
            seg=[]
            for left,right,role in spans:
                col+=list(range(left,right))
                seg.append((start,start+right-left,role))
                start+=right-left
            q=torch.tensor(col,device=self.device)
            k=torch.cat((key,q)) if suffix else q
            bank.append((r,q,k,seg))
        self.compiled[mode]=(width,bank)
        return width,bank

    def pack(self,mode):
        width,bank=self.layout(mode)
        tensors=[]
        masks=[]
        positions=[]
        for r,q,k,seg in bank:
            pad=width-len(q)
            x=self.x.index_select(1,q)
            mask=self.allowed.index_select(2,q).index_select(3,k)
            pos=self.positions.index_select(1,q)
            if pad:
                mask=F.pad(mask,(0,pad,0,pad))
                mask[:,:,len(q):,0]=True
                x=F.pad(x,(0,0,0,pad))
                pos=F.pad(pos,(0,pad))
            tensors.append(x)
            masks.append(mask)
            positions.append(pos)
        def one(xs):
            return xs[0] if len(xs)==1 else torch.cat(xs,0)
        return one(tensors),one(masks),one(positions),bank

    def proj(self,l,x,bank):
        # Base matmul always uses the joint batch. Adapters are dispatched by span.
        b=self.B
        if len(bank)==1:
            segments=bank[0][3]
            if 'M' in l.adapters:
                segments=[(0,x.shape[1],'M')] if segments[0][2]!='T' else [segments[0]]+(
                    [(segments[0][1],x.shape[1],'M')] if len(segments)>1 else [])
            delta=[l.adapters[r](x[:,a:e]) for a,e,r in segments]
            return l.base(x)+(delta[0] if len(delta)==1 else torch.cat(delta,1))
        # Group equal-role spans across the four sequences, including their distinct lengths.
        out=l.base(x)
        groups={}
        for i,(_,_,_,segments) in enumerate(bank):
            for a,e,r in segments:
                if 'M' in l.adapters and r!='T':
                    r='M'
                groups.setdefault(r,[]).append((slice(i*b,(i+1)*b),slice(a,e)))
        for r,slices in groups.items():
            views=[x[sl] for sl in slices]
            if len(views)==1:
                out[slices[0]]+=l.adapters[r](views[0])
            else:
                delta=l.adapters[r](torch.cat(views,1))
                for sl,v in zip(slices,delta.split([u.shape[1] for u in views],dim=1)):
                    out[sl]+=v
        return out

    def run(self,mode,cache=None,store=False):
        x,mask,pos,bank=self.pack(mode)
        B,L,H=x.shape
        b=self.B
        saved=[]
        for i,l in enumerate(self.m.layers):
            if self.m.refresh_at<=i<self.m.refresh_at+len(self.m.refresh):
                site=self.m.refresh[i-self.m.refresh_at]
                if len(bank)==4:
                    ids=[(slice(j*b,(j+1)*b),len(bank[j][1])-1) for j in range(1,4)]
                    upd=site(torch.stack([x[k] for k in ids],1),self.slots,self.pres)
                    for k,v in zip(ids,upd.unbind(1)):
                        x[k]=v
                elif bank[0][0]!=0:
                    x[:,-1]=refresh_one(site,x[:,-1],self.slots,bank[0][0]-1)
            h=l.input_layernorm(x)
            a=l.self_attn
            def fmt(z,n):
                return z.view(B,L,n,a.head_dim).transpose(1,2)
            q=fmt(self.proj(a.q_proj,h,bank),a.num_heads)
            v=fmt(self.proj(a.v_proj,h,bank),a.num_key_value_heads)
            k=fmt(a.k_proj(h),a.num_key_value_heads)
            cos,sin=a.rotary_emb(v,seq_len=self.length)
            q,k=base.apply_rotary_pos_emb(q,k,cos,sin,pos)
            if store:
                saved.append((k,v))
            if cache is not None:
                length=self.keep[bank[0][0]]
                if length:
                    k,v=[torch.cat((p[:,:,:length],z),2) for p,z in zip(cache[i],(k,v))]
            k,v=[base.repeat_kv(t,a.num_key_value_groups) for t in (k,v)]
            update=base._attend(q,k,v,mask,0.,False)
            x=x+a.o_proj(update.transpose(1,2).reshape(B,L,H))
            x=x+type(l.mlp).forward(l.mlp,l.post_attention_layernorm(x))
        result={}
        for i,(r,q,_,_) in enumerate(bank):
            y=x[i*b:(i+1)*b]
            end=y[self.ix,self.raw['t_idx']] if r==0 else y[:,len(q)-1]
            result[ROLES[r]]=self.m.outputs[ROLES[r]](self.m.backend.norm(end))
        return result,saved

    def __call__(self,method):
        if method=='OnePass':
            return self.m(self.raw)
        # All four-view controls share input feature encoding and layout construction once.
        m=self.m
        c=self.c
        self.allowed,self.positions=base.build_geometry(self.raw,self.pres)
        emb=m.backend.embed(self.raw['input_ids'])
        self.slots=[]
        banks=[]
        for j,name in enumerate(base.MODALITIES):
            s=m.encoders[j](self.raw[name],self.raw[name+'_lengths'])
            self.slots.append(s)
            banks.append((m.bank[j](s)*m.embedding_rms).to(emb.dtype))
        cue=m.cues.to(emb.dtype).expand(self.B,-1,-1,-1)
        self.x=torch.cat([emb[:,:c+1],*banks,cue[:,:2].flatten(1,2),emb[:,c+13:-2],cue[:,2]],1)
        if method=='Batch4':
            result=self.run(method)[0]
        elif method=='SingleTAV':
            result=self.run((3,'full'))[0]
        else:
            cached=method=='SharedKV'
            result,kv=self.run((0,'full'),store=cached)
            for r in range(1,4):
                result.update(self.run((r,'suffix' if cached else 'full'),kv if cached else None)[0])
        del self.x,self.slots,self.allowed,self.positions
        return result


def diff(a,b):
    return {role:{name:float((a[role][name]-b[role][name]).abs().max()) for name in ('score','logits')}
        for role in ROLES if role in b}


@torch.no_grad()
def check():
    import runpy
    t=runpy.run_path('tests/test_s3_v3.py')
    torch.manual_seed(1431)
    m=t['tiny']().eval()
    for k,p in m.named_parameters():
        if 'up.weight' in k:
            p.normal_(std=.04)
    for ll in [(4,7,10),(1,22,54)]:
        raw=t['collate']([t['clip'](i,n) for i,n in enumerate(ll)])
        bench=Benchmark(m,raw,'cpu')
        ref=bench('OnePass')
        for method in METHODS:
            with Flops() as count:
                result=bench(method)
            delta=diff(ref,result)
            mx=max(v for r in delta.values() for v in r.values())
            print(ll,method,mx,count.total)
            assert mx<1e-4


@torch.no_grad()
def bench_dataset(ds,device):
    output=ROOT/'efficiency'/ds
    seed=SEEDS[0]
    bundle=tr._load(verified(V3/ds/'deploy'/str(seed),'checkpoint.pt'))
    model=base.build_model(ds,device).eval()
    tr._restore(model,bundle['weights'])
    source=prepared(ds,'valid')
    dsrows=PreparedDataset(source,bundle['statistics'],labels=False)
    tok=base.load_tokenizer(base.BACKBONE)
    collator=base.make_collator(tok,pr.DATASETS[ds]['profile'])
    both=[i for i in range(len(dsrows)) if dsrows[i]['presence'].all()]
    lengths=[len(tok.encode(source.raw_text[i],add_special_tokens=False)) for i in both]
    order=np.array(both)[np.argsort(lengths,kind='stable')]
    rows=[]
    for q in (.25,.5,.75):
        start=int(len(order)*q)
        for b in (1,4,8):
            group=order[start:start+b]
            raw=collator([dsrows[i] for i in group])
            bench=Benchmark(model,raw,device)
            reference=bench('OnePass')
            metrics={}
            for method in METHODS:
                with Flops() as count:
                    out=bench(method)
                check_diff=diff(reference,out)
                assert count.total>1e11 and all(np.isfinite(x) for d in check_diff.values() for x in d.values())
                metrics[method]=dict(flops=count.total,diff=check_diff,
                    max_score_delta=max(d['score'] for d in check_diff.values()),
                    max_logit_delta=max(d['logits'] for d in check_diff.values()),ms=[])
                del out
            del reference
            for method in METHODS:
                for _ in range(3):
                    bench(method)
            torch.cuda.synchronize()
            rng=np.random.default_rng(20261213)
            for i in range(10):
                for method in rng.permutation(METHODS):
                    current=metrics[method]
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                    start_time=perf_counter()
                    result=bench(method)
                    torch.cuda.synchronize()
                    current['ms'].append((perf_counter()-start_time)*1e3)
                    peak=torch.cuda.max_memory_allocated()
                    current['peak']=max(peak,current.get('peak',0))
                    current['extra']=max(peak-before,current.get('extra',0))
                    del result
            for method,row in metrics.items():
                rows.append(dict(dataset=ds,quantile=q,batch=b,method=method,median_ms=float(np.median(row['ms'])),
                    p95_ms=float(np.percentile(row['ms'],95)),clips_per_sec=float(1000*b/np.median(row['ms'])),
                    peak_MiB=row['peak']/2**20,extra_MiB=row['extra']/2**20,TFLOPs=row['flops']/1e12,
                    max_score_delta=row['max_score_delta'],max_logit_delta=row['max_logit_delta']))
            save(output/f'q{int(q*100)}_b{b}.json',dict(ids=list(raw['id']),word_counts=raw['n_words'].tolist(),
                 gpu=torch.cuda.get_device_name(),seed=seed,job=os.environ.get('SLURM_JOB_ID'),methods=metrics))
            print(ds,q,b,{r['method']:round(r['median_ms'],2) for r in rows[-5:]},flush=True)
    sc.putcsv(output/'timing.csv',rows)


def summarize():
    import csv
    allrows=[]
    for ds in ('mosi', 'sims'):
        with (ROOT/'efficiency'/ds/'timing.csv').open() as f:
            allrows+=list(csv.DictReader(f))
    sc.putcsv(ROOT/'selected_efficiency.csv',allrows)
    results=[]
    for b in ('1','4','8'):
        for method in METHODS:
            sub=[r for r in allrows if r['method']==method and r['batch']==b]
            one=[r for r in allrows if r['method']=='OnePass' and r['batch']==b]
            assert len(sub)==len(one)==6
            med=lambda k:float(np.median([float(r[k]) for r in sub]))
            results.append(dict(batch=b,method=method,
                median_ms=med('median_ms'),median_clips_per_sec=med('clips_per_sec'),
                speedup_of_onepass=float(np.median([float(t['median_ms'])/float(v['median_ms']) for t,v in zip(sub,one)])),
                max_peak_MiB=max(float(r['peak_MiB']) for r in sub),
                median_extra_MiB=med('extra_MiB'),median_TFLOPs=med('TFLOPs'),
                max_score_delta=max(float(r['max_score_delta']) for r in sub),
                max_logit_delta=max(float(r['max_logit_delta']) for r in sub)))
    sc.putcsv(ROOT/'selected_efficiency_summary.csv',results)


if __name__=='__main__':
    check_base()
    device=tr._device()
    assert torch.cuda.device_count()==1
    for ds in ('mosi', 'sims'):
        if (ROOT/'efficiency'/ds/'timing.csv').exists():
            continue
        print(ds,torch.cuda.get_device_name(device))
        bench_dataset(ds,device)
        gc.collect()
        torch.cuda.empty_cache()
    summarize()
