"""The same receipt-checked task graph powers the focused CLIs and the filesystem worker."""
import gc
from time import sleep

import torch

from . import stage16_io as io
from .runtime import file_hash, write_json
from .stage16_routing import fit_family, variants


def cells(dataset):
    if dataset not in io.DATASETS:
        raise ValueError(dataset)
    for family in ("dual_7b", "text_pair", "single_7b"):
        for variant in variants(family):
            yield family, "plain", variant
            if dataset == "mosi" and family == "dual_7b" and variant not in ("T", "G"):
                yield family, "safe", variant


def _fits(root, dataset, build):
    directory = io.checked(root/"oof"/dataset)
    manifest = io.read(directory/"merge.json")
    digest = file_hash(directory/"experts_train.pt")
    if digest != manifest["table_sha256"] or manifest["dataset"] != dataset:
        raise ValueError("Train expert table checksum or identity mismatch")
    table = None
    if build:
        table = torch.load(directory/"experts_train.pt", weights_only=True, map_location="cpu")
        if (table["dataset"] != dataset or table["protocol"] != root.name or table["scale"] != manifest["scale"]
                or len(table["ids"]) != len(set(table["ids"])) or len(table["ids"]) != manifest["n"]):
            raise ValueError("Invalid merged OOF train table")
    fits, paths = {}, []
    for family, track, variant in cells(dataset):
        path = io.checked(root/"fits"/dataset/family/track/variant/"fit.json")
        identity = dict(protocol=root.name, dataset=dataset, train_sha256=digest,
                        family=family, track=track, variant=variant)
        if build:
            model = fit_family(table, family, variant, protected=track=="safe")
            write_json(path, dict(model, identity=identity))
        else:
            model = io.read(path)
            if (model["identity"] != identity or model["family"] != family or model["variant"] != variant
                    or model["protected"] != (track=="safe") or model["n_train"] != manifest["n"]):
                raise ValueError(f"Unexpected routing checkpoint {path}")
            fits[family,track,variant] = model
        paths.append(path)
    return paths if build else fits


def task_keys(datasets=io.DATASETS):
    for kind in ("inner", "T1", "T2"):
        for k in range(5):
            for dataset in datasets:
                yield f"{dataset}/{kind}/{k}"
    for kind in ("merge", "fit"):
        for dataset in datasets:
            yield f"{dataset}/{kind}"
    for seed in io.SEEDS:
        for dataset in datasets:
            yield f"{dataset}/valid/{seed}"
    for dataset in datasets:
        yield f"{dataset}/profile"
    if set(datasets) == set(io.DATASETS):
        yield "summary"


def _execute(root, key, unlock_test):
    if key in ("summary", "summary_test"):
        from .stage16_summary import summarize
        paths = summarize(root, "valid" if key=="summary" else "test", unlock_test=unlock_test)
        if not io.read(paths[0])["complete"]:
            raise ValueError("Cannot seal a partial summary")
        return paths
    ds, role, *tail = key.split("/")
    if role in ("inner","T1","T2","merge"):
        from .stage16_oof import merge_task, oof_task
        return merge_task(root,ds) if role=="merge" else oof_task(root,ds,role,int(tail[0]))
    if role=="fit":
        return _fits(root,ds,True)
    from .stage16_context import Context
    from .stage15_io import require_confirmed
    lock = require_confirmed(ds)
    ctx = Context(ds, labels=("valid" if role=="profile" else role,), release_root=root, unlock_test=unlock_test)
    if ctx.sources != lock["sources"]:
        raise ValueError("Immutable sources differ from the confirmed recipe")
    fits = _fits(root,ds,False)
    if role=="profile":
        from .stage16_profile import profile_task
        return profile_task(root,ds,ctx,lock,fits)
    from .stage16_evaluation import evaluate_task
    return evaluate_task(root,ds,int(tail[0]),role,ctx,lock,fits,unlock_test=unlock_test)


def run_task(root, key, *, unlock_test=False):
    parents = io.dependencies(key)
    if "/test/" in key or key=="summary_test":
        io.require_release(root, key.split("/")[0] if "/" in key else io.DATASETS[0], unlock_test)
    if io.receipt(root,key).is_file():
        io.verify(root,key)
        return "complete"
    if not all(io.receipt(root,parent).is_file() for parent in parents):
        return "pending"
    with io.claim(root/"claims"/(key+".claim")) as acquired:
        if not acquired:
            return "busy"
        if io.receipt(root,key).is_file():
            io.verify(root,key)
            return "complete"
        seen = set()
        for parent in parents:
            io.verify(root,parent,seen)
        print(f"Starting {key}", flush=True)
        paths = _execute(root,key,unlock_test)
        io.seal(root,key,paths)
        print(f"Sealed {key}", flush=True)
        return "built"


def drain(root, keys, poll_seconds=10, *, unlock_test=False):
    # Once observed, receipts are immutable. Verify the entire closure again before exit.
    # A busy early fold never prevents this worker from taking a ready later fold.
    keys = tuple(dict.fromkeys(keys))
    pending = list(keys)
    if poll_seconds <= 0:
        raise ValueError("Positive poll interval required")
    for key in pending:
        if "/test/" in key or key=="summary_test":
            io.require_release(root,key.split("/")[0] if "/" in key else io.DATASETS[0],unlock_test)
    while pending:
        progress = False
        for key in tuple(pending):
            if io.receipt(root,key).is_file():
                pending.remove(key)
                progress = True
                continue
            status = run_task(root,key,unlock_test=unlock_test)
            if status in ("complete","built"):
                pending.remove(key)
                progress = True
                if status=="built":
                    gc.collect()
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
        if not progress:
            # A focused CLI must not wait forever for a prerequisite outside its work list.
            external = {p for key in pending for p in io.dependencies(key)
                        if p not in pending and not io.receipt(root,p).is_file()}
            if external:
                raise RuntimeError(f"Run these prerequisites first: {sorted(external)}")
            sleep(poll_seconds)
    seen = set()
    for key in keys:
        io.verify(root,key,seen)
