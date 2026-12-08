"""Stage 1.6B task graph with explicit pilot promotion and final test release."""
from pathlib import Path
import gc
from time import sleep

import torch

from . import io
from ..runtime import file_hash, write_json
from ..trainer import restore_checkpoint


def pilot_keys(datasets,aux_values):
    return [f"{ds}/{role}/{aux}" for role in ("preflight","pilot") for aux in aux_values for ds in datasets]


def full_keys(datasets):
    keys=[f"{ds}/{role}/{k}" for role in ("inner","refit") for k in range(5) for ds in datasets]
    keys.extend(f"{ds}/deploy/{s}" for s in io.SEEDS[1:] for ds in datasets)
    keys.extend(f"{ds}/{role}" for role in ("merge","fit") for ds in datasets)
    keys.extend(f"{ds}/valid/{s}" for s in io.SEEDS for ds in datasets)
    keys.extend(f"{ds}/profile" for ds in datasets)
    if set(datasets)==set(io.DATASETS):
        keys.append("summary")
    return keys


def lock_pilot(root,ds,aux):
    key=io.aux_key(aux)
    pilot=f"{ds}/pilot/{key}"
    io.verify(root,pilot)
    dest=io.choice_path(root,ds)
    with io.claim(root/"claims"/ds/"lock.claim") as acquired:
        if not acquired:
            raise RuntimeError("Another worker is locking this dataset")
        if io.receipt(root,f"{ds}/lock").exists():
            io.verify(root,f"{ds}/lock")
            if io.read(dest)["aux_vision_weight"]!=float(key):
                raise ValueError("Dataset already locked to another pilot")
            return
        run=io.read(root/"pilot"/ds/key/"run.json")
        value=dict(dataset=ds,aux_vision_weight=float(key),protocol=root.name,pilot=pilot,
                   checkpoint_sha256=run["checkpoint_sha256"],recipe=run["recipe"],
                   pilot_sha256=file_hash(io.receipt(root,pilot)))
        write_json(dest,value)
        io.seal(root,f"{ds}/lock",[dest])


def _deployment_dir(root,ds,seed,aux):
    return io.checked(root/"pilot"/ds/io.aux_key(aux) if seed==1111 else root/"deploy"/ds/f"seed_{seed}")


def _train_deploy(root,ds,seed,aux):
    from .context import Context
    from .model import make_model
    from .training import train
    from .evaluation import pilot_export

    ctx=Context(ds,("train","valid"))
    recipe=ctx.recipe
    out=_deployment_dir(root,ds,seed,aux)
    ckpt=io.checked(out/"checkpoint.pt")
    identity=dict(protocol=root.name,dataset=ds,aux=aux,seed=seed,role="deployment",
                  inputs=ctx.sources,recipe=recipe)
    model=make_model(ctx,recipe,seed,aux)
    report=train(model,ctx.loader("train",recipe,seed,shuffle=True),ctx.loader("valid",recipe,seed),
                 dataset=ds,scale=ctx.spec.scale,recipe=recipe,checkpoint=ckpt,identity=identity,seed=seed)
    restore_checkpoint(model,ckpt,identity)
    run=io.checked(out/"run.json")
    write_json(run,dict(report,identity=identity,recipe=recipe,checkpoint_sha256=file_hash(ckpt)))
    files=[ckpt,run]
    if seed==1111:
        files.extend(pilot_export(out,ctx,recipe,model,seed))
    return files


def _preflight(root,ds,aux):
    from .context import Context
    from .model import make_model
    from .training import preflight

    ctx=Context(ds,("train",))
    recipe=ctx.recipe
    model=make_model(ctx,recipe,1111,aux)
    idx=ctx.cache["splits"]["train"]["presence"].all(1).nonzero().flatten().tolist()[:recipe["microbatch"]]
    if len(idx)<2:
        raise ValueError("Preflight needs at least two observed A/V pairs")
    batch=next(iter(ctx.loader("train",recipe,1111,indices=idx)))
    out=io.checked(root/"preflight"/ds/io.aux_key(aux))
    ckpt=io.checked(out/"checkpoint.pt")
    ident=dict(protocol=root.name,dataset=ds,role="preflight",aux=aux,seed=1111)
    result=preflight(model,batch,ds,ctx.spec.scale,recipe,ckpt,ident)
    dest=io.checked(out/"report.json")
    write_json(dest,dict(identity=ident,**result))
    return [ckpt,dest]


def _fit(root,ds):
    from .routing import fit_routes
    path=io.checked(root/"oof"/ds/"experts_train.pt")
    manifest=io.read(path.parent/"merge.json")
    if manifest["table_sha256"]!=file_hash(path):
        raise ValueError("Train expert table checksum mismatch")
    table=torch.load(path,map_location="cpu",weights_only=True)
    if table["protocol"]!=root.name or table["dataset"]!=ds:
        raise ValueError("Expert table identity mismatch")
    fits=fit_routes(table,ds)
    out=io.checked(root/"fits"/ds/"routes.json")
    write_json(out,dict(dataset=ds,protocol=root.name,table_sha256=manifest["table_sha256"],fits=fits))
    return [out]


def _evaluate(root,ds,role,seed,unlock_test):
    from .context import Context
    from .model import make_model
    from .evaluation import evaluate
    from .profile import profile_full

    split="valid" if role=="profile" else role
    ctx=Context(ds,(split,),root=root,unlock_test=unlock_test)
    lock=io.read(io.choice_path(root,ds))
    aux=lock["aux_vision_weight"]
    base=_deployment_dir(root,ds,seed,aux)
    run=io.read(base/"run.json")
    ckpt=base/"checkpoint.pt"
    ident=run["identity"]
    if (ident["dataset"]!=ds or ident["seed"]!=seed or ident["aux"]!=aux or ident["inputs"]!=ctx.sources
            or ident["protocol"]!=root.name or run["recipe"]!=ctx.recipe or file_hash(ckpt)!=run["checkpoint_sha256"]):
        raise ValueError("Deployment checkpoint differs from the selected protocol")
    model=make_model(ctx,ctx.recipe,seed,aux)
    restore_checkpoint(model,ckpt,ident)
    model.eval()
    routes=io.read(root/"fits"/ds/"routes.json")
    if (routes["dataset"]!=ds or routes["protocol"]!=root.name or routes["table_sha256"]!=
            io.read(root/"oof"/ds/"merge.json")["table_sha256"]):
        raise ValueError("Stale OOF routing coefficients")
    if role=="profile":
        return profile_full(root,ds,ctx,ctx.recipe,model,routes["fits"])
    return evaluate(root,ds,seed,role,ctx,ctx.recipe,model,routes["fits"],unlock_test=unlock_test)


def execute(root,key,unlock_test):
    if key in ("summary","summary_test"):
        from .summary import summarize
        return summarize(root,"valid" if key=="summary" else "test",unlock_test=unlock_test)
    ds,role,*tail=key.split("/")
    if role=="preflight":
        return _preflight(root,ds,io.AUX[tail[0]])
    if role=="pilot":
        return _train_deploy(root,ds,1111,io.AUX[tail[0]])
    if role=="deploy":
        return _train_deploy(root,ds,int(tail[0]),io.read(io.choice_path(root,ds))["aux_vision_weight"])
    if role in ("inner","refit","merge"):
        from .oof import merge,fold_task
        return merge(root,ds) if role=="merge" else fold_task(root,ds,role,int(tail[0]))
    if role=="fit":
        return _fit(root,ds)
    return _evaluate(root,ds,role,int(tail[0]) if tail else 1111,unlock_test)


def drain(root,keys,*,unlock_test=False,poll_seconds=10):
    keys=tuple(dict.fromkeys(keys))
    pending=list(keys)
    if poll_seconds<=0:
        raise ValueError("Poll interval must be positive")
    for key in keys:
        if "/test/" in key or key=="summary_test":
            io.require_release(root,key.split("/")[0] if "/" in key else io.DATASETS[0],unlock_test)
    while pending:
        progress=False
        for key in tuple(pending):
            receipt=io.receipt(root,key)
            if not receipt.is_file():
                parents=io.dependencies(root,key)
                if any(not io.receipt(root,k).is_file() for k in parents):
                    continue
                with io.claim(root/"claims"/(key+".claim")) as owned:
                    if not owned:
                        continue
                    if not receipt.exists():
                        seen=set()
                        for k in parents:
                            io.verify(root,k,seen)
                        print(f"Starting {key}",flush=True)
                        outputs=execute(root,key,unlock_test)
                        io.seal(root,key,outputs)
                        print(f"Sealed {key}",flush=True)
                        gc.collect()
                        if torch.cuda.is_initialized():
                            torch.cuda.empty_cache()
            pending.remove(key)
            progress=True
        if not progress:
            missing={k for key in pending for k in io.dependencies(root,key)
                     if k not in pending and not io.receipt(root,k).is_file()}
            if missing:
                raise RuntimeError(f"Required predecessors are missing: {sorted(missing)}")
            sleep(poll_seconds)
    seen=set()
    for key in keys:
        io.verify(root,key,seen)
