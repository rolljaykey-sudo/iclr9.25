"""Native decoder parity, excluded-input invariance and CUDA step checks."""
import copy,gc,time
import torch
from transformers import LlamaConfig,LlamaModel
from . import models as M,loss
from comor_v2.stage3 import training as tr
from comor_v2.stage3_v3 import prepared,fit_role_statistics


def tiny():
    tr._seed(987)
    cfg=LlamaConfig(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                    num_attention_heads=4,num_key_value_heads=4,max_position_embeddings=256)
    cfg._attn_implementation='eager'
    core=LlamaModel(cfg).eval()
    x=torch.randint(3,99,(3,19))
    b=dict(input_ids=x,t_idx=torch.tensor([18,12,4]))
    with torch.no_grad():
        y=core(input_ids=x,position_ids=(torch.arange(19)+8)[None,:]).last_hidden_state
    def new():
        return M.base.Qwen25(M.rotary(copy.deepcopy(core),'cpu',torch.float32))
    text=M.TextOnly(new(),'mosi').eval()
    end=y[torch.arange(3),b['t_idx']]
    torch.testing.assert_close(text(b)['T']['score'],text.head(end)['score'],atol=1e-5,rtol=1e-5)
    full=M.base.OnePassModelV3(new(),'mosi',prompt_ids=[7,8],split_at=2,refresh_at=1).eval()
    b.update(input_ids=torch.cat([x,torch.ones((3,31),dtype=torch.long)],1),clean_width=19,
             n_words=b['t_idx']-2,n_replay=b['t_idx']-2,presence=torch.ones(3,2,dtype=torch.bool),
             audio=torch.randn(3,5,5),vision=torch.randn(3,6,20),audio_lengths=torch.full((3,),5),
             vision_lengths=torch.full((3,),6),labels=torch.tensor([-1.,.5,1.]))
    with torch.no_grad():
        out=full(b)
        torch.testing.assert_close(out['T']['score'],full.outputs['T'](end)['score'],atol=1e-5,rtol=1e-5)
        for src,roles in [('audio',['T','TV']),('vision',['T','TA'])]:
            other=full(dict(b,**{src:-b[src]}))
            for role in roles:
                assert torch.equal(out[role]['score'],other[role]['score'])
    full.train()
    c=loss.clocks(full,'mosi',2,'pair')
    loss.step(full,[b],'mosi',c,torch.Generator().manual_seed(2026),True,'pair')
    for role in ('TA','TV'):
        assert all(p.grad is None or not p.grad.any() for p in full.outputs[role].parameters())
    assert full.outputs['TAV'].histogram.weight.grad.abs().sum()>0
    print('tiny llama parity, isolation, pair gradients OK')


def cuda(bb,arm,ds):
    t=time.monotonic()
    d=tr._device()
    assert torch.cuda.device_count()==1
    torch.cuda.reset_peak_memory_stats()
    print('loading',bb,arm,ds)
    tok=M.tokenizer(bb)
    src=prepared(ds,'train','T' if arm=='text' else 'G')
    stats=None if arm=='text' else fit_role_statistics(src,range(32))
    data=M.loader(bb,arm,ds,tok,src,stats,range(8),1111,True)
    tr._seed(1111)
    m=M.build(bb,arm,ds,tok,d)
    window=list(data)
    m.checkpointing=False
    c=loss.clocks(m,ds,10,arm)
    for phase in [True,False]:
        if not phase and arm in ('text','single'):
            break
        if not phase:
            c['T'].install_ema()
            m.freeze_text()
            m.checkpointing=True
        m.train()
        result=loss.step(m,window,ds,c,torch.Generator().manual_seed(2026),phase,arm)
        m.eval()
        with torch.no_grad():
            h=m(tr._on_device(window[0],d))
            assert torch.isfinite(h['T']['score']).all()
        print(bb,arm,ds,phase,result,'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),'seconds',round(time.monotonic()-t,2))


if __name__=='__main__':
    import sys
    tiny()
    if 'gpu' in sys.argv:
        for task in [('llama','v3','sims'),('llama','text','mosi'),('llama','single','mosi'),('qwen','pair','mosi'),('qwen','text','sims')]:
            cuda(*task)
            gc.collect()
            torch.cuda.empty_cache()
