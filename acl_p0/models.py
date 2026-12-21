"""Trainable adapters on local Qwen2.5-7B and Llama-2-7B base decoders."""
import onepass_paths as paths
from collections import defaultdict
from functools import partial
from types import MethodType
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from transformers import AutoTokenizer, LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from comor_v2.stage3 import protocol as pr, data as dat
from comor_v2.stage3_v3 import model as base
from p0v3 import ensemble

LLAMA = paths.MODELS / 'Meta/Llama-2-7b-hf'
QWEN = paths.MODELS / 'Qwen/Qwen2.5-7B'


def tokenizer(bb):
    assert bb in ('llama','qwen')
    return AutoTokenizer.from_pretrained(LLAMA if bb=='llama' else QWEN,
                                         local_files_only=True,use_fast=True)


def rotary(decoder,device,dtype):
    # The V3 attention kernel indexes a shared [position, dimension] table.
    # Llama-2 uses default, unscaled RoPE. Check against native frequencies.
    config=decoder.config
    assert config.rope_scaling is None and config.pretraining_tp==1
    native=LlamaRotaryEmbedding(config=config,device=device)
    decoder.rotary_emb=native
    for layer in decoder.layers:
        a=layer.self_attn
        r=Qwen2RotaryEmbedding(a.head_dim,512,config.rope_theta,device=device)
        torch.testing.assert_close(native.inv_freq,r.inv_freq)
        r.cos_cached=r.cos_cached.to(dtype)
        r.sin_cached=r.sin_cached.to(dtype)
        a.rotary_emb=r
    return decoder


def llama(device):
    cfg=LlamaConfig.from_pretrained(LLAMA,local_files_only=True)
    cfg._attn_implementation='eager'
    assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.num_key_value_heads)==(32,4096,32)
    with torch.device('meta'):
        m=LlamaModel(cfg)
    files=pr.read_json(LLAMA/'model.safetensors.index.json')['weight_map']
    groups=defaultdict(list)
    for name,p in m.named_parameters():
        key='model.'+name
        groups[files[key]].append((name,key,p.shape))
    for file,items in groups.items():
        with safe_open(LLAMA/file,framework='pt',device='cpu') as shard:
            for name,key,shape in items:
                dst=shard.get_tensor(key).to(device=device,dtype=torch.bfloat16)
                assert dst.shape==shape
                parent,leaf=name.rsplit('.',1)
                setattr(m.get_submodule(parent),leaf,nn.Parameter(dst,requires_grad=False))
    rotary(m,device,torch.bfloat16)
    assert not any(x.is_meta for x in (*m.parameters(),*m.buffers()))
    return base.Qwen25(m)


class TextProjection(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.base=linear
        self.adapter=base.FastLowRank(linear.in_features,linear.out_features)
    def forward(self,x):
        return self.base(x)+self.adapter(x)


def text_attention(self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
    b,n,_=hidden_states.shape
    def proj(linear,heads):
        return linear(hidden_states).view(b,n,heads,self.head_dim).transpose(1,2)
    q=proj(self.q_proj,self.num_heads)
    k=proj(self.k_proj,self.num_key_value_heads)
    v=proj(self.v_proj,self.num_key_value_heads)
    cos,sin=self.rotary_emb(v,seq_len=n+8)
    q,k=base.apply_rotary_pos_emb(q,k,cos,sin,position_ids)
    k=base.repeat_kv(k,self.num_key_value_groups)
    v=base.repeat_kv(v,self.num_key_value_groups)
    out=base._attend(q,k,v,attention_mask,self.attention_dropout,self.training)
    return self.o_proj(out.transpose(1,2).reshape(b,n,-1)),None,None


class TextOnly(nn.Module):
    """No sensor encoders, multimodal parameters or multimodal checkpoint."""
    def __init__(self,backend,ds):
        super().__init__()
        self.backend=backend.requires_grad_(False)
        for layer in backend.layers:
            a=layer.self_attn
            a.q_proj=TextProjection(a.q_proj)
            a.v_proj=TextProjection(a.v_proj)
            a.forward=MethodType(text_attention,a)
        self.head=base.PureOutputHead(backend.width,ds.startswith('sims'))
        self.checkpointing=False

    def records(self):
        for name,p in self.named_parameters():
            if p.requires_grad:
                yield ('lora' if '.adapter.' in name else 'main',p.ndim>1 and not name.endswith('.bias'),name,p)

    def forward(self,b):
        x=self.backend.embed(b['input_ids'])
        idx=torch.arange(x.shape[1],device=x.device)
        active=idx<=b['t_idx'][:,None]
        pos=(idx+8)*active
        mask=(idx[:,None]>=idx[None,:])[None,None] & active[:,None,:,None]
        mask=mask | torch.eye(len(idx),device=x.device,dtype=torch.bool)[None,None]
        for layer in self.backend.layers:
            block=partial(self.backend.run_layer,layer,mask=mask,positions=pos)
            x=checkpoint(block,x,use_reentrant=False) if self.training and self.checkpointing else block(x)
        end=x[torch.arange(len(x),device=x.device),b['t_idx']]
        return {'T':self.head(self.backend.norm(end))}


def build(bb,arm,ds,tok,device):
    assert bb in ('llama','qwen') and arm in ('text','pair','v3','single')
    core=llama(device) if bb=='llama' else base.load_backend(base.BACKBONE,device)
    if arm=='text':
        return TextOnly(core,ds).to(device)
    prompt=tok.encode(base.TEXT_PROMPTS[pr.DATASETS[ds]['profile']],add_special_tokens=False)
    m=base.OnePassModelV3(core,ds,prompt_ids=prompt,split_at=len(core.layers)-4,
                          refresh_at=len(core.layers)//2).to(device)
    if arm=='single':
        m.arm='B1'
        ensemble.setup(m)
    else:
        m.arm=arm
    return m


def collator(bb,arm,ds,tok):
    profile=pr.DATASETS[ds]['profile']
    inner=base.make_collator(tok,profile)
    def collate(rows):
        b=inner(rows)
        if bb=='llama':
            # Standard Llama BOS before the transcript and before sensor banks.
            b['input_ids'][:,0]=tok.bos_token_id
            b['input_ids'][:,b['clean_width']]=tok.bos_token_id
        if arm=='text':
            assert not any(k in b for k in ('presence','audio','vision','quality'))
            b['input_ids']=b['input_ids'][:,:b['clean_width']].contiguous()
        return b
    return collate


def loader(bb,arm,ds,tok,source,stats,ix,seed,labels=False,shuffle=False):
    assert source.view==('T' if arm=='text' else 'G')
    return dat.make_loader(source,stats,ix,tok,bb,pr.DATASETS[ds]['profile'],labels=labels,
              shuffle=shuffle,seed=seed,batch_size=4,collator=collator(bb,arm,ds,tok))
