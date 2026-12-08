"""Measure deployment latency with one instrumented dual-readout Qwen and live probe heads."""
import numpy as np
import torch

from ..oof_probe import CoalitionProbe
from ..runtime import write_json
from ..stage16_profile import _diagnostics, _probe_batch, timed
from . import io
from .routing import predict


def measure(call,backbone,device,warmup,repeats):
    """Check the actual call graph on the measured batch before timing without hook overhead."""
    observations=[]
    def record(module,args,kwargs):
        x=kwargs.get("inputs_embeds")
        if x is None:
            x=kwargs.get("input_ids",args[0] if args else None)
        if x is None or x.ndim < 2:
            raise ValueError("Cannot count the actual Qwen input sequence")
        b,s=x.shape[:2]
        mask=kwargs.get("attention_mask")
        if mask is None:
            attended=b*s
        elif mask.ndim==2:
            attended=int(mask.bool().sum())
        elif mask.ndim==4 and mask.is_floating_point():
            # At least one query can see each real key; left padding is masked for every query.
            attended=int((mask==0).any(1).any(1).sum())
        else:
            raise ValueError("Unsupported Qwen attention mask in profile")
        observations.append({"batch":b,"padded":b*s,"attended":attended})
    hook=backbone.register_forward_pre_hook(record,with_kwargs=True)
    try:
        with torch.inference_mode():
            call()
    finally:
        hook.remove()
    if len(observations)!=1:
        raise ValueError(f"Expected one Qwen forward per batch; observed {len(observations)}")
    score=timed(call,device,warmup=warmup,repeats=repeats)
    score.update(backbone_forwards_per_batch=len(observations),tokens_per_stream=observations,
                 examples_per_second=1000*observations[0]["batch"]/score["mean_ms"])
    return score


def _adapters(model):
    params=[(name,p) for name,p in model.backbone.named_parameters() if name.endswith((".lora_A",".lora_B"))]
    modules={name.rsplit(".",1)[0] for name,_ in params}
    if len(params)!=2*len(modules):
        raise ValueError("Incomplete LoRA parameter pair")
    return {"base_copies":1,"lora_sets":int(bool(modules)),"lora_projections":len(modules),
            "lora_parameters":sum(p.numel() for _,p in params)}


def _raw(model,b):
    out=model(b)
    return (out["t"]["z_hat"].float().cpu().numpy(),out["m"]["z_hat"].float().cpu().numpy())


def pilot_latency(ctx,recipe,model,seed):
    model.eval()
    b=next(iter(ctx.loader("valid",dict(recipe,microbatch=1),seed,indices=[0])))
    result=measure(lambda:_raw(model,b),model.backbone,ctx.device,2,5)
    return dict(result,**_adapters(model),device=str(ctx.device),ids=list(b["id"]))


def profile_full(root,dataset,ctx,recipe,model,fits):
    if ctx.device.type!="cuda":
        raise ValueError("Production costs require a CUDA allocation")
    root=io.checked(root)
    model.eval()
    probe=CoalitionProbe(ctx.spec).to(ctx.device).eval()
    probe.load_state_dict(ctx.cache["deploy_state"])
    fit=fits["plain/C_pred"]
    methods={"raw":{},"plain/C_pred":{}}
    for n in (1,4):
        b=next(iter(ctx.loader("valid",dict(recipe,microbatch=n),1111,indices=range(n))))
        pb=_probe_batch(ctx,n)
        def diagnostic():
            return _diagnostics(probe,pb)
        def routed():
            t,m=_raw(model,b)
            table={"ids":b["id"],"t":t,"m":m,"probabilities":diagnostic().cpu().numpy(),
                   "quality":b["quality"].cpu().numpy(),"presence":b["presence"].cpu().numpy()}
            return predict(fit,table)[0]
        for key,call in (("raw",lambda:_raw(model,b)),("plain/C_pred",routed)):
            score=measure(call,model.backbone,ctx.device,10,50)
            score.update(ids=list(b["id"]),**_adapters(model))
            methods[key][str(n)]=score
        methods["plain/C_pred"][str(n)]["standalone_probe"]=timed(diagnostic,ctx.device,10,50)
    output={"dataset":dataset,"split":"valid","seed":1111,"device":torch.cuda.get_device_name(ctx.device),
            "torch":str(torch.__version__),"dtype":str(model.backbone.get_input_embeddings().weight.dtype),
            "scope":"Prepared tokens and stream features through host scores; routed measurement includes live unimodal probe heads",
            "methods":methods}
    path=io.checked(root/"costs"/f"{dataset}.json")
    write_json(path,output)
    return [path]
