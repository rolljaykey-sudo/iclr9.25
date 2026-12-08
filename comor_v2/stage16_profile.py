"""Single-device latency of actual expert streams with shared frozen storage and live probes."""
from copy import deepcopy
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import stage15_io as old
from . import stage16_io as io
from .runtime import write_json
from .data import FeatureDataset, collate_batch
from .oof_probe import CoalitionProbe
from .stage15_run import restore_base
from .stage16_routing import predict
from .trainer import restore_checkpoint


def peer(source, ctx, lock, seed):
    """Clone module structure and trainables while aliasing immutable Qwen tensor storage."""
    if source.variant not in ("G", "T") or ctx.sources != lock["sources"]:
        raise ValueError("The resident expert does not belong to the locked model context")
    rec = old.check_base(ctx.dataset,lock["recipe"],seed,"T")
    if rec["recipe_key"] != lock["recipe_key"] or rec["sources"] != lock["sources"]:
        raise ValueError("Paired text expert does not match this recipe")
    # An inference caller may already have frozen the complete source. LoRA
    # storage is checkpoint-specific even when requires_grad is currently false.
    adapters = (".lora_A", ".lora_B")
    memo = {id(p): p for n,p in source.backbone.named_parameters()
            if not n.endswith(adapters) and not p.requires_grad}
    memo.update({id(t):t for t in source.backbone.buffers()})
    # The peer is always a text expert and never reads the G-only auxiliary parameters.
    if source.variant == "G":
        for name in ("audio_encoder","vision_encoder","null_anchors","global_logits","embedding_rms"):
            obj = getattr(source,name)
            memo[id(obj)] = obj
    model = deepcopy(source, memo)
    if model.variant == "G":
        for name in ("audio_encoder","vision_encoder","null_anchors","global_logits","embedding_rms"):
            delattr(model,name)
        model.variant = "T"
    model.readout.requires_grad_(True)
    for name, param in model.backbone.named_parameters():
        if name.endswith(adapters):
            param.requires_grad_(True)
    path = old.base_dir(ctx.dataset,lock["recipe"],seed,"T")/"best_valid_mae.pt"
    restore_checkpoint(model,path,rec["identity"])
    return model.eval()


def timed(call, device, warmup=10, repeats=50):
    if warmup < 0 or repeats < 1:
        raise ValueError("Require nonnegative warmups and at least one timed repeat")
    sync = (lambda:torch.cuda.synchronize(device)) if device.type=="cuda" else (lambda:None)
    with torch.inference_mode():
        for _ in range(warmup):
            call()
        sync()
        baseline = None
        if device.type=="cuda":
            baseline = int(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        readings = []
        for _ in range(repeats):
            start = perf_counter()
            call()
            sync()
            readings.append(perf_counter()-start)
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else None
    return {"median_ms":float(1000*np.median(readings)), "mean_ms":float(1000*np.mean(readings)),
            "p95_ms":float(1000*np.quantile(readings,.95)),
            "peak_allocated_bytes":peak, "resident_allocated_bytes":baseline,
            "peak_incremental_bytes":peak-baseline if baseline is not None else None,
            "repeats":repeats,"warmup":warmup}


def _token_counts(batch, variant):
    text = batch["token_mask"].sum(1)
    fixed = 1+batch["prompt_ids"].numel()
    attended = text+fixed
    padded = fixed+batch["token_ids"].shape[1]
    if variant=="G":
        wraps = batch["wrapper_before_ids"].numel()+batch["wrapper_after_ids"].numel()
        attended = attended+wraps+4*batch["presence"].sum(1)
        padded += wraps+8
    return {"attended":int(attended.sum()),"padded":len(text)*padded}


def _probe_batch(ctx, n):
    view = FeatureDataset(ctx.splits["valid"],ctx.cache["statistics"],indices=range(n),labels=False,probe=True)
    batch = collate_batch([view[i] for i in range(n)])
    return {k:(v.to(ctx.device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}


def _diagnostics(probe, batch, text_only=False):
    """Read only the deployed ordinal heads without the four training-time utility subsets."""
    text = probe.text_pool(probe.text_projection(batch["text"]), batch["text_mask"])
    if text_only:
        return probe.heads[0](text).softmax(-1)[:, None, :].expand(-1, 3, -1)
    audio = probe.audio(batch["audio"], batch["audio_lengths"])
    vision = probe.vision(batch["vision"], batch["vision_lengths"])
    logits = torch.stack([head(state) for head,state in zip(probe.heads,(text,audio,vision),strict=True)],dim=1)
    return logits.softmax(-1)


def _profile_method(ctx, lock, fits, family, variant, sizes, warmup, repeats):
    seed = io.SEEDS[0]
    types = {"G":["G"],"T":["T"],"single_7b":["G"],"dual_7b":["G","T"],"text_pair":["T","T"]}[family]
    first,_ = restore_base(ctx,lock,seed,types[0])
    experts = [first]
    if len(types)==2:
        experts.append(peer(first,ctx,lock,io.PAIRED[seed] if family=="text_pair" else seed))
    loras = [sum(p.numel() for n,p in m.named_parameters() if n.endswith((".lora_A",".lora_B"))) for m in experts]
    need_probe = family not in ("T","G")
    probe = None
    if need_probe:
        probe = CoalitionProbe(ctx.spec).to(ctx.device).eval()
        probe.load_state_dict(ctx.cache["deploy_state"])
    output = {}
    for size in sizes:
        recipe = dict(lock["recipe"],microbatch=size)
        batch = next(iter(ctx.loader("valid",recipe,seed,indices=range(size))))
        pb = _probe_batch(ctx,size) if need_probe else None
        counts = [_token_counts(batch,t) for t in types]
        def diagnostic():
            return _diagnostics(probe,pb,text_only=variant=="Text_only")
        def deployment():
            values = [model(batch)["z_hat"] for model in experts]
            if need_probe:
                cols = {"probabilities":diagnostic().cpu().numpy(),"ids":batch["id"]}
                if variant!="Text_only":
                    cols.update(quality=batch["quality"].cpu().numpy(),presence=batch["presence"].cpu().numpy())
                names = {"dual_7b":["G","T1"],"single_7b":["G"],"text_pair":["T1","T2"]}[family]
                cols.update({k:v.float().cpu().numpy() for k,v in zip(names,values,strict=True)})
                return predict(fits[family,"plain",variant],cols)[0]
            return values[0].cpu().numpy()
        score = timed(deployment,ctx.device,warmup,repeats)
        score.update(ids=list(batch["id"]), examples_per_second=1000*size/score["mean_ms"],
                     tokens_per_stream=counts, forwards_per_batch=len(experts),lora_parameters_per_stream=loras,
                     lora_sets=sum(n>0 for n in loras),base_copies=1,
                     standalone_probe=timed(diagnostic,ctx.device,warmup,repeats) if need_probe else None,
                     expert_streams=types)
        output[str(size)] = score
    return output


def _online_text_cost(ctx, path):
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16).to(ctx.device).eval()
    output = {}
    for n in (1,4):
        raw = list(ctx.splits["valid"].raw_text[:n])
        def forward():
            tokens = tokenizer(raw,padding=True,truncation=True,max_length=ctx.splits["valid"].text.shape[1],
                               return_tensors="pt").to(ctx.device)
            return model(**tokens).last_hidden_state
        output[str(n)] = timed(forward,ctx.device)
    return {"encoder":str(path), "timings":output,"scope":"tokenization and local online encoder"}


def profile_task(root,dataset,ctx,lock,fits):
    if ctx.device.type!="cuda":
        raise ValueError("Production latency measurements require a CUDA allocation")
    spec = io.read(root/"protocol.json")
    encoder = spec.get("online_text_encoders",{}).get(dataset)
    report = {"device":torch.cuda.get_device_name(ctx.device), "torch":str(torch.__version__),
              "dtype":"bfloat16 Qwen; FP32 adapters, diagnostics and FP64 CPU routing",
              "seed":io.SEEDS[0],"split":"valid","scope":"prepared features and tokens through host scalar output",
              "online_text_features":{"measured":False,"reason":"Archive supplies precomputed text features"},
              "methods":{}}
    if encoder:
        report["online_text_features"] = dict(measured=True,**_online_text_cost(ctx,Path(encoder["path"])))
    for family,variant in [("T","T"),("G","G"),("dual_7b","C_pred"),("text_pair","Text_only"),
                           ("text_pair","C_pred"),("single_7b","C_pred")]:
        gc.collect()
        torch.cuda.empty_cache()
        report["methods"][family+"/"+variant] = _profile_method(ctx,lock,fits,family,variant,(1,4),10,50)
    path = io.checked(root/"costs"/f"{dataset}.json")
    write_json(path,report)
    return [path]
