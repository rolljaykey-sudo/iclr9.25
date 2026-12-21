"""Small CPU test on train examples. Simulate the pipeline in an isolated temp dir."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from . import plan as p, models as m, train as tr, assess as a

def run(root):
    p.ROOT=root
    p.save(root/'assess.ready',{'assessment':p.digest(p.HERE/'assess.py')})
    tok=m.tokenizer('llama')
    cfg=m.LlamaConfig(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
                      num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=4,max_position_embeddings=512)
    cfg._attn_implementation='eager'
    def backbone(device):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(777)
            return m.base.Qwen25(m.rotary(m.LlamaModel(cfg),device,torch.float32))
    original=tr.source('mosi','v3','train')
    example_ids=list({s.partition('$_$')[0]:i for i,s in enumerate(original.ids)}.values())[:20]
    assert len(example_ids)==20
    def subset(d,arm,split):
        idx=example_ids[{'train':slice(12),'valid':slice(12,16),'test':slice(16,None)}[split]]
        x=SimpleNamespace(view='T' if arm=='text' else 'G',ids=[original.ids[i] for i in idx],
                          labels=original.labels[idx],raw_text=[original.raw_text[i] for i in idx],split=split)
        if arm!='text':
            x.sequences={k:[vals[i] for i in idx] for k,vals in original.sequences.items()}
            x.quality=original.quality[idx]
        return x
    def setup(k,v):
        b,arm,d,kind,seed=k
        src=subset(d,arm,'train')
        parts=tr.grouped_plan(src.ids)
        ix=np.arange(len(src.ids))
        held=stop=None
        if kind=='oof':
            ix,held=parts[seed]['refit'],parts[seed]['outer_held']
        if kind=='pilot':
            ix,stop=parts[seed]['fit'],parts[seed]['early_stop']
        budget=[1,2] if arm!='text' else [2,None]
        if kind=='pilot':
            budget=[6,None]
        return src,ix,held,stop,dict(key=list(k),budget=budget,protocol=v,seed=seed)
    m.llama=backbone
    m.tokenizer=lambda b:tok
    tr.source=subset
    tr.setup=setup
    with patch.multiple(torch.cuda,reset_peak_memory_stats=lambda *x:None,get_device_name=lambda *x:'cpu',max_memory_allocated=lambda *x:0):
        dev=torch.device('cpu')
        for arm in ('text','pair','single','v3'):
            cell=('llama',arm,'mosi')
            if arm in ('text','v3'):
                tr.fit(cell+('pilot',0),dev,'debug')
            for key in p.TASKS[cell+('assess',0)]:
                tr.fit(key,dev,'debug')
            a.evaluate(cell+('assess',0),dev,'debug')
            a.verify(cell+('assess',0),'debug')
            key=cell+('deploy',1111)
            reference=a.load(p.path(key)/'valid.npz')
            class Interrupted(Exception):
                pass
            original_save=p.save
            def interrupt(file,obj):
                original_save(file,obj)
                if file.name=='progress.json':
                    raise Interrupted()
            with patch.object(p,'ROOT',root/'resumed'),patch.object(p,'save',interrupt):
                try:
                    tr.fit(key,dev,'debug')
                except Interrupted:
                    assert (p.path(key)/'last.pt').exists()
                else:
                    raise AssertionError('simulated interruption missing')
            with patch.object(p,'ROOT',root/'resumed'):
                tr.fit(key,dev,'debug')
                restored=a.load(p.path(key)/'valid.npz')
                for name,data in reference.items():
                    np.testing.assert_array_equal(data,restored[name])
            print('OK',arm,flush=True)
    from .report import matched,DIFF
    rows,comparisons=matched('llama','mosi','test')
    assert len(comparisons)==len(DIFF)
    print('OK resume and paired bootstrap',len(rows),len(comparisons))

if __name__=='__main__':
    with TemporaryDirectory() as t:
        run(Path(t))
