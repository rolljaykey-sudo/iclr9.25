"""Inner selection and outer paired predictions with source-video disjoint training roles."""
from pathlib import Path
import torch

from ..data import fit_statistics
from ..oof_probe import _digest
from ..runtime import atomic_target, file_hash, write_json
from ..stage15_teacher import fold_plan
from ..stage16_oof import _roles
from ..trainer import restore_checkpoint
from .context import Context
from .io import checked, choice_path, read
from .model import make_model
from .training import train


def write_tensor(path,value):
    with atomic_target(checked(path)) as tmp:
        torch.save(value,tmp)


def directory(root,dataset,role,k):
    if role not in ("inner","refit") or k not in range(5):
        raise ValueError("Invalid OOF role or fold")
    return checked(root/"oof"/dataset/role/f"fold_{k}")


def role_plan(ctx,role,k):
    split=ctx.splits["train"]
    folds,_=fold_plan(split.ids,ctx.cache)
    indices,ids,videos=_roles(split.ids,folds,"inner" if role=="inner" else "T1",k)
    return indices,ids,videos


@torch.inference_mode()
def paired_predictions(model,loader,ids,labels,scale):
    model.eval()
    seen=[]
    columns={head:[] for head in ("t","m")}
    targets=[]
    for batch in loader:
        out=model(batch)
        seen.extend(batch["id"])
        targets.append(batch["labels"].reshape(-1).double().cpu())
        for head in columns:
            columns[head].append(out[head]["z_hat"].reshape(-1).double().cpu())
    truth=torch.cat(targets)
    if seen!=list(ids) or not torch.equal(truth,torch.as_tensor(labels,dtype=torch.float64).reshape(-1)):
        raise ValueError("OOF sample IDs, ordering or labels differ")
    scores={head:torch.cat(parts) for head,parts in columns.items()}
    if any(x.shape!=truth.shape or not torch.isfinite(x).all() for x in scores.values()):
        raise ValueError("Invalid paired OOF scores")
    return dict(ids=seen,z=truth/scale,**scores)


def fold_task(root,dataset,role,k):
    out=directory(root,dataset,role,k)
    out.mkdir(parents=True,exist_ok=True)
    ctx=Context(dataset,("train",))
    recipe=ctx.recipe
    aux=read(choice_path(root,dataset))["aux_vision_weight"]
    indices,ids,videos=role_plan(ctx,role,k)
    seed=2026+k
    stats=fit_statistics(ctx.splits["train"],indices["fit"])
    identity=dict(protocol=root.name,dataset=dataset,role=role,fold=k,seed=seed,aux=aux,
                  inputs=ctx.sources,groups=videos,ids=ids,stats_sha256=_digest(stats),
                  lock_sha256=file_hash(choice_path(root,dataset)))
    def batches(name,shuffle=False):
        return ctx.loader("train",recipe,seed,indices=indices[name],statistics=stats,shuffle=shuffle)
    stop,epochs=None,None
    if role=="inner":
        stop=batches("early_stop")
    else:
        inner=directory(root,dataset,"inner",k)/"run.json"
        parent=read(inner)
        if (parent["identity"]["protocol"]!=root.name or parent["identity"]["fold"]!=k
                or parent["identity"]["aux"]!=aux):
            raise ValueError("Wrong inner-fold selection parent")
        epochs=int(parent["best_epoch"])
        if not 1<=epochs<=recipe["epochs"]:
            raise ValueError("Invalid inner stopping epoch")
        identity.update(inner_sha256=file_hash(inner),fixed_epochs=epochs)
    model=make_model(ctx,recipe,seed,aux)
    ckpt=checked(out/"checkpoint.pt")
    result=train(model,batches("fit",True),stop,dataset=dataset,scale=ctx.spec.scale,recipe=recipe,
                 checkpoint=ckpt,identity=identity,epochs=epochs,seed=seed)
    restore_checkpoint(model,ckpt,identity)
    report=dict(result,identity=identity,checkpoint_sha256=file_hash(ckpt))
    paths=[ckpt,checked(out/"run.json")]
    if role=="refit":
        if report["best_epoch"]!=epochs:
            raise ValueError("Refit did not stop at the inner selected epoch")
        h=indices["outer_held"]
        rows=paired_predictions(model,batches("outer_held"),ids["outer_held"],ctx.splits["train"].labels[h],ctx.spec.scale)
        paths.append(checked(out/"held.pt"))
        write_tensor(paths[-1],dict(rows,identity_sha256=_digest(identity)))
        report["held_sha256"]=file_hash(paths[-1])
    write_json(paths[1],report)
    return paths


def merge(root,dataset):
    ctx=Context(dataset,("train",),device="cpu")
    split=ctx.splits["train"]
    folds,_=fold_plan(split.ids,ctx.cache)
    n=len(split.ids)
    prob=ctx.cache["splits"]["train"]
    table=dict(ids=list(split.ids),z=torch.as_tensor(split.labels,dtype=torch.float64)/ctx.spec.scale,
               scale=ctx.spec.scale,protocol=root.name,dataset=dataset,fold=folds,
               probabilities=prob["probabilities"],presence=prob["presence"],
               quality=torch.as_tensor(split.quality),t=torch.empty(n,dtype=torch.float64),
               m=torch.empty(n,dtype=torch.float64))
    if (prob["ids"]!=table["ids"] or len(set(split.ids))!=n or
            not torch.equal(table["presence"],torch.tensor([[len(split.sequences[name][i])>0
                for name in ("audio","vision")] for i in range(n)]))):
        raise ValueError("OOF diagnostics or sensor presence misaligned")
    seen=torch.zeros(n,dtype=torch.bool)
    history=[]
    for k in range(5):
        out=directory(root,dataset,"refit",k)
        run=read(out/"run.json")
        idx,roles,videos=role_plan(ctx,"refit",k)
        h=idx["outer_held"]
        identity=run["identity"]
        if (identity["protocol"]!=root.name or identity["inputs"]!=ctx.sources or identity["ids"]!=roles
            or identity["dataset"]!=dataset or identity["groups"]!=videos or identity["fold"]!=k
            or identity["role"]!="refit" or identity["seed"]!=2026+k
            or identity["lock_sha256"]!=file_hash(choice_path(root,dataset))
            or identity["inner_sha256"]!=file_hash(directory(root,dataset,"inner",k)/"run.json")
            or run["held_sha256"]!=file_hash(out/"held.pt")):
            raise ValueError("Stale OOF refit or held table")
        row=torch.load(out/"held.pt",weights_only=True,map_location="cpu")
        if (row["identity_sha256"]!=_digest(identity) or row["ids"]!=roles["outer_held"]
                or not torch.equal(row["z"],table["z"][h]) or seen[h].any()):
            raise ValueError("Held rows are duplicated, stale or mislabeled")
        seen[h]=True
        for head in ("t","m"):
            if row[head].shape!=(len(h),) or not torch.isfinite(row[head]).all():
                raise ValueError("Invalid held readout")
            table[head][h]=row[head]
        history.append(dict(fold=k,best_epoch=run["best_epoch"],held=len(h),held_sha256=run["held_sha256"]))
    if not seen.all():
        raise ValueError("Incomplete outer folds")
    base=checked(root/"oof"/dataset)
    dst=checked(base/"experts_train.pt")
    write_tensor(dst,table)
    manifest=checked(base/"merge.json")
    write_json(manifest,dict(folds=history,table_sha256=file_hash(dst),protocol=root.name,dataset=dataset,n=n))
    return [dst,manifest]
