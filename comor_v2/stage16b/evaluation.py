"""Evaluate paired Stage 1.6B readouts, visible Null corners and true stream replacements."""
import numpy as np
import torch

from ..evaluation import _write_csv, metrics, paired_video_interval
from ..runtime import write_json
from ..stage16_evaluation import paired_permutations
from . import io
from .routing import predict


def _errors(dataset, label, score):
    if dataset == "sims":
        return np.abs(np.clip(score,-1,1)-np.clip(label,-1,1))
    return np.abs(score-label)


def _value(out, key):
    return out[key]["z_hat"].detach().reshape(-1).double().cpu().numpy()


def _invariance(a,b,what):
    if a.shape != b.shape or not a.size:
        raise ValueError(f"{what}: shape mismatch")
    err = float(np.max(np.abs(a-b)))
    if not np.isfinite(err) or err >= 1e-6:
        raise ValueError(f"{what}: max normalized prediction change {err:.9g}")
    return err


@torch.inference_mode()
def collect(ctx,recipe,model,seed,split):
    """Keep the original batch shapes for the normal pass, four corners, and identity control."""
    model.eval()
    part=ctx.splits[split]
    ids=list(part.ids)
    if not ids or len(set(ids))!=len(ids) or part.labels is None:
        raise ValueError("Expected unique IDs and released native labels")
    probe=ctx.cache["splits"][split]
    if list(probe["ids"])!=ids:
        raise ValueError("Deployment probe IDs differ from the split")
    seen,ts,ms,ys,present,quality,probs=[],[],[],[],[],[],[]
    corners={key:[] for key in ("00","10","01","11")}
    identity_error=0.
    text_error=0.
    for b in ctx.loader(split,recipe,seed):
        out=model(b)
        t,m=_value(out,"t"),_value(out,"m")
        self_out=model(b,gate_override=out["gates"])
        identity_error=max(identity_error,_invariance(t,_value(self_out,"t"),"T self-override"),
                           _invariance(m,_value(self_out,"m"),"M self-override"))
        for key in corners:
            forced=torch.tensor([int(x) for x in key],device=b["presence"].device,dtype=torch.float32)
            forced=forced.expand(len(t),2)
            changed=model(b,gate_override=forced)
            corners[key].append(_value(changed,"m"))
            text_error=max(text_error,_invariance(t,_value(changed,"t"),"T during corner "+key))
        seen.extend(b["id"])
        ys.extend(b["labels"].reshape(-1).tolist())
        ts.extend(t)
        ms.extend(m)
        present.append(b["presence"].detach().cpu().numpy())
        quality.append(b["quality"].detach().cpu().numpy())
        probs.append(b["probabilities"].detach().cpu().numpy())
    if seen!=ids or not np.allclose(ys,np.asarray(part.labels).reshape(-1),rtol=0,atol=1e-6):
        raise ValueError("Evaluation loader changed ID order or labels")
    present=np.concatenate(present).astype(bool)
    if not np.array_equal(present,np.asarray(probe["presence"])):
        raise ValueError("Evaluation loader changed modality availability")
    table=dict(ids=ids,z=np.asarray(ys)/ctx.spec.scale,t=np.asarray(ts),m=np.asarray(ms),
               presence=present,quality=np.concatenate(quality),probabilities=np.concatenate(probs))
    return table,{k:np.concatenate(v) for k,v in corners.items()},dict(
        identity_max_abs=identity_error,corner_t_max_abs=text_error,normalized_tolerance=1e-6)


def endpoint_report(dataset,table,corners,scale,audit):
    y,t,m=(table[k]*scale for k in ("z","t","m"))
    et,em=_errors(dataset,y,t),_errors(dataset,y,m)
    residuals=np.stack((t-y,m-y))
    corr=(float(np.corrcoef(residuals)[0,1]) if len(y)>1 and np.all(np.ptp(residuals,axis=1)>0) else None)
    mc={k:metrics(dataset,y,v*scale) for k,v in corners.items()}
    corner_errors=np.stack([_errors(dataset,y,v*scale) for v in corners.values()])
    return {"t":metrics(dataset,y,t),"m":metrics(dataset,y,m),"oracle_mae":float(np.minimum(et,em).mean()),
            "residual_correlation":corr,"polarity_disagreement_rate":float(np.mean((t>0)!=(m>0))),
            "t_wins":int((et<em).sum()),"m_wins":int((et>em).sum()),"ties":int((et==em).sum()),
            "mean_abs_endpoint_gap":float(np.mean(np.abs(m-t))),
            "corner_audit":dict(audit,metrics=mc,oracle_mae=float(corner_errors.min(axis=0).mean()))}


def _write_endpoints(directory,table,corners,scale):
    path=io.checked(directory/"endpoints.csv")
    _write_csv(path,[dict(id=i,label=table["z"][k]*scale,t=table["t"][k]*scale,m=table["m"][k]*scale,
        present_a=int(table["presence"][k,0]),present_v=int(table["presence"][k,1]),
        **{key:v[k]*scale for key,v in corners.items()}) for k,i in enumerate(table["ids"])])
    return path


@torch.inference_mode()
def swap(ctx,recipe,model,seed,split,table,index):
    """Run donor A/V sequences and their lengths with the unchanged recipient text."""
    ids=table["ids"]
    recipients=ctx.loader(split,recipe,seed)
    donors=ctx.loader(split,recipe,seed,indices=index.tolist())
    t,m,seen=[],[],[]
    start=0
    for rec,d in zip(recipients,donors,strict=True):
        n=len(rec["id"])
        if (list(d["id"])!=[ids[i] for i in index[start:start+n]] or
            not torch.equal(rec["presence"],d["presence"])):
            raise ValueError("A/V donor order or presence mismatch")
        mixed=dict(rec)
        for key in ("audio","audio_lengths","vision","vision_lengths","quality"):
            mixed[key]=d[key]
        mixed["probabilities"]=torch.cat((rec["probabilities"][:,:1],d["probabilities"][:,1:]),dim=1)
        result=model(mixed)
        t.extend(_value(result,"t"))
        m.extend(_value(result,"m"))
        seen.extend(rec["id"])
        start+=n
    if seen!=ids:
        raise ValueError("Raw intervention changed recipient ordering")
    err=_invariance(np.asarray(t),table["t"],"T under A/V replacement")
    substituted=dict(table,t=np.asarray(t),m=np.asarray(m),quality=table["quality"][index])
    substituted["probabilities"]=np.concatenate((table["probabilities"][:,:1],
                                                table["probabilities"][index,1:]),axis=1)
    return substituted,err


def _evaluate_fit(directory,fit,table,swaps,donors,permutations,dataset,seed,split,track,variant,scale):
    directory=io.checked(directory)
    ids=table["ids"]
    y=table["z"]*scale
    def infer(x,override=None):
        pred,free=predict(fit,x,gate_override=override)
        pred,free=np.asarray(pred,dtype=np.float64),np.asarray(free,dtype=np.float64)
        if pred.shape!=y.shape or free.shape!=y.shape or not np.isfinite(pred).all() or not np.isfinite(free).all():
            raise ValueError("Misaligned or nonfinite score router")
        return pred*scale,free
    normal,g=infer(table)
    base=_errors(dataset,y,normal)
    mean=float(fit["train_mean_gate"])
    fixed,_=infer(table,mean)
    deltas={k:np.zeros_like(base) for k in ("gate_shuffle","av_frozen_gate","av_recomputed_gate")}
    deltas["mean_gate"]=_errors(dataset,y,fixed)-base
    reps={k:[] for k in ("gate_shuffle","av_frozen_gate","av_recomputed_gate")}
    shuffled,swapped=[],[]
    for r,index in enumerate(permutations):
        p,h=infer(table,g[index])
        deltas["gate_shuffle"]+=(_errors(dataset,y,p)-base)/len(permutations)
        reps["gate_shuffle"].append(metrics(dataset,y,p))
        shuffled.extend(dict(replicate=r,id=i,donor_id=ids[index[k]],gate=h[k],prediction=p[k])
                        for k,i in enumerate(ids))
    for r,(sub,index) in enumerate(zip(swaps,donors,strict=True)):
        frozen,h=infer(sub,g)
        updated,j=infer(sub)
        for key,p in (("av_frozen_gate",frozen),("av_recomputed_gate",updated)):
            deltas[key]+=(_errors(dataset,y,p)-base)/len(swaps)
            reps[key].append(metrics(dataset,y,p))
        swapped.extend(dict(replicate=r,id=i,donor_id=ids[index[k]],frozen_gate=h[k],frozen_prediction=frozen[k],
                        recomputed_gate=j[k],recomputed_prediction=updated[k]) for k,i in enumerate(ids))
    pairs={key:paired_video_interval(ids,v,seed) for key,v in deltas.items()}
    report=dict(track=track,variant=variant,split=split,dataset=dataset,seed=seed,
        normal=metrics(dataset,y,normal),mean_gate=metrics(dataset,y,fixed),train_mean_gate=mean,
        gate_summary={"mean":float(g.mean()),"std":float(g.std()),"quantiles":np.quantile(g,[0,.25,.5,.75,1]).tolist()},
        paired_control_minus_normal=pairs,replicate_metrics=reps,
        gate_shuffle_delta_mae=pairs["gate_shuffle"]["mean"],av_frozen_gate_delta_mae=pairs["av_frozen_gate"]["mean"],
        av_recomputed_gate_delta_mae=pairs["av_recomputed_gate"]["mean"],
        gate_definition="Free gate before the protected score floor; recompute the applicable floor for substituted endpoints.")
    pred_path=io.checked(directory/"predictions.csv")
    shuffle_path=io.checked(directory/"gate_shuffle.csv")
    swap_path=io.checked(directory/"av_swap.csv")
    report_path=io.checked(directory/"interventions.json")
    _write_csv(pred_path,[dict(id=i,label=y[k],prediction=normal[k],gate=g[k],mean_gate_prediction=fixed[k],
        mean_gate_error_delta=deltas["mean_gate"][k],shuffle_error_delta=deltas["gate_shuffle"][k],
        av_frozen_gate_error_delta=deltas["av_frozen_gate"][k],av_recomputed_gate_error_delta=deltas["av_recomputed_gate"][k])
        for k,i in enumerate(ids)])
    _write_csv(shuffle_path,shuffled)
    _write_csv(swap_path,swapped)
    write_json(report_path,report)
    return [pred_path,shuffle_path,swap_path,report_path]


def evaluate(root,dataset,seed,split,ctx,recipe,model,fits,*,unlock_test=False):
    root=io.checked(root)
    if split not in ("valid","test") or dataset not in ("mosi","sims"):
        raise ValueError("Unknown evaluation dataset or split")
    if split=="test":
        io.require_release(root,dataset,unlock_test)
    out=io.checked(root/"evaluation"/dataset/f"seed_{seed}"/split)
    table,corners,audit=collect(ctx,recipe,model,seed,split)
    ids=table["ids"]
    donors=paired_permutations(ids,table["presence"],dataset,split,"av",5)
    permutations=paired_permutations(ids,table["presence"],dataset,split,"gate",20)
    swaps=[]
    for index in donors:
        replacement,err=swap(ctx,recipe,model,seed,split,table,index)
        swaps.append(replacement)
        audit["swap_t_max_abs"]=max(audit.get("swap_t_max_abs",0.),err)
    info=endpoint_report(dataset,table,corners,ctx.spec.scale,audit)
    meta=io.checked(out/"deployment.json")
    write_json(meta,dict(info,split=split,seed=seed,dataset=dataset,score_units="native in CSVs"))
    raw=io.checked(out/"donor_predictions.csv")
    _write_csv(raw,[dict(replicate=r,id=i,donor_id=ids[ix[k]],t=sub["t"][k]*ctx.spec.scale,m=sub["m"][k]*ctx.spec.scale)
        for r,(sub,ix) in enumerate(zip(swaps,donors,strict=True)) for k,i in enumerate(ids)])
    outputs=[_write_endpoints(out,table,corners,ctx.spec.scale),meta,raw]
    for key,fit in fits.items():
        track,variant=key.split("/")
        if track not in ("plain","safe","safe_m","safe_tilde") or not variant.isidentifier():
            raise ValueError("Invalid score-router identity")
        outputs.extend(_evaluate_fit(out/track/variant,fit,table,swaps,donors,permutations,
                                     dataset,seed,split,track,variant,ctx.spec.scale))
    return outputs


def pilot_export(directory,ctx,recipe,model,seed):
    from .profile import pilot_latency
    directory=io.checked(directory)
    table,corners,audit=collect(ctx,recipe,model,seed,"valid")
    report=endpoint_report(ctx.dataset,table,corners,ctx.spec.scale,audit)
    report.update(dataset=ctx.dataset,seed=seed,split="valid",latency=pilot_latency(ctx,recipe,model,seed))
    path=io.checked(directory/"pilot.json")
    write_json(path,report)
    return [_write_endpoints(directory,table,corners,ctx.spec.scale),path]
