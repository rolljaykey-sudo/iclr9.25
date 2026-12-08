"""Summarize complete paired validation or released test runs in their original score units."""
import numpy as np

from ..evaluation import _read_csv, metrics, paired_video_interval
from ..runtime import atomic_target, write_json
from . import io


def summarize(root,split="valid",*,unlock_test=False):
    if split not in ("valid","test"):
        raise ValueError(split)
    if split=="test":
        io.require_release(root,io.DATASETS[0],unlock_test)
    report=dict(protocol=root.name,split=split,complete=False,datasets={})
    lines=[f"# Stage 1.6B {split}",""]
    for ds in io.DATASETS:
        routes=io.read(root/"fits"/ds/"routes.json")["fits"]
        offsets={}
        values={}
        reference=None
        for s in io.SEEDS:
            io.verify(root,f"{ds}/{split}/{s}")
            directory=io.checked(root/"evaluation"/ds/f"seed_{s}"/split)
            for key in routes:
                rows=sorted(_read_csv(directory/key/"predictions.csv"),key=lambda r:r["id"])
                ids=[r["id"] for r in rows]
                if len(set(ids))!=len(ids) or not ids:
                    raise ValueError("Unexpected evaluation IDs")
                y=np.array([float(r["label"]) for r in rows])
                pred=np.array([float(r["prediction"]) for r in rows])
                if reference is None:
                    reference=(ids,y)
                if ids!=reference[0] or not np.array_equal(y,reference[1]):
                    raise ValueError("Evaluation cells do not have identical clips and labels")
                normal=metrics(ds,y,pred)
                recorded=io.read(directory/key/"interventions.json")["normal"]
                if abs(normal["selection_mae"]-recorded["selection_mae"])>1e-7:
                    raise ValueError("Validation metrics and clip predictions differ")
                errs=np.abs(y-(np.clip(pred,-1,1) if ds=="sims" else pred))
                errcols={name:np.array([float(r[name+"_error_delta"]) for r in rows])
                         for name in ("shuffle","mean_gate","av_frozen_gate","av_recomputed_gate")}
                offsets.setdefault(key,[]).append(dict(normal=errs,**errcols))
                values.setdefault(key,[]).append(normal)
        def delta(matrix):
            x=np.stack(matrix)
            res=paired_video_interval(reference[0],x.mean(0),seed=2026)
            return dict(res,by_seed=dict(zip(map(str,io.SEEDS),x.mean(1).tolist())))
        io.verify(root,f"{ds}/profile")
        dataset=dict(aux=io.read(io.choice_path(root,ds))["aux_vision_weight"],
                     costs=io.read(root/"costs"/f"{ds}.json"),runs={})
        lines += [f"## {ds}","","| Route | MAE ± SD | F1 | Corr | Shuffle ΔMAE [95% CI] |",
                  "|---|---:|---:|---:|---:|"]
        f1="Non0_F1_score" if ds=="mosi" else "F1_score"
        for key,per_seed in values.items():
            track=key.split("/")[0]
            measures={}
            for name in per_seed[0]:
                v=[r[name] for r in per_seed if r[name] is not None]
                if v:
                    measures[name]=dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else None)
            effects={name:delta([o[name] for o in offsets[key]]) for name in offsets[key][0] if name!="normal"}
            comparisons={}
            for control in ["plain/t_only","plain/m_only","plain/m_tilde"]+[
                    f"{track}/{v}" for v in ("S_static","E_score","V_corrob","P_pred","P_cap")]:
                if control in offsets and key!=control:
                    comparisons[control]=delta([baseline["normal"]-current["normal"]
                        for baseline,current in zip(offsets[control],offsets[key],strict=True)])
            dataset["runs"][key]=dict(metrics=measures,per_seed=dict(zip(map(str,io.SEEDS),per_seed)),
                                      interventions=effects,control_minus_model=comparisons)
            sh=effects["shuffle"]
            bounds="NA" if sh["ci95"] is None else ", ".join(f"{x:+.4f}" for x in sh["ci95"])
            corr=measures.get("Corr",{}).get("mean")
            c="NA" if corr is None else f"{corr:.4f}"
            mae=measures["selection_mae"]
            lines.append(f"| {key} | {mae['mean']:.4f} ± {mae['sd']:.4f} | "
                         f"{measures[f1]['mean']:.4f} | {c} | {sh['mean']:+.4f} [{bounds}] |")
        report["datasets"][ds]=dataset
        lines.append("")
    report["complete"]=True
    stem="summary" if split=="valid" else "summary_test"
    js,md=[io.checked(root/(stem+ext)) for ext in (".json",".md")]
    write_json(js,report)
    with atomic_target(md) as tmp:
        tmp.write_text("\n".join(lines),encoding="utf-8")
    return [js,md]
