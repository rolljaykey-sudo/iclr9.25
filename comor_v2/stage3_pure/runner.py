"""Multi-worker, split-isolated OnePass v2 fits, evaluation and live latency."""
import gc
from pathlib import Path
import time

import numpy as np
import torch

from ..stage2.data import PreparedDataset, collate_batch
from ..stage3 import analysis, evaluation, protocol
from ..stage3 import training as archived_training
from ..stage3.backends import load_tokenizer
from ..stage3.data import make_collator, make_loader, save_npz, save_torch
from . import ROOT, check_source, claim, fit_role_statistics, grouped_plan, pooled_epoch, prepared
from .eval_combo1 import fit_and_evaluate, publish_summary

OUT = ROOT / "onepass_v2"
BACKBONE = "qwen25_7b"


def training_budget(ds):
    check_source(ds, "train")
    return 6 if ds == "mosei" else 8


def plan_tasks(datasets):
    """Values are parent keys. Deploy depends on pilots, independently of OOF refits."""
    tasks = {}
    for ds in datasets:
        check_source(ds, "train")
        pilots = [f"{ds}/pilot/{k}" for k in range(5)]
        oofs = [f"{ds}/oof/{k}" for k in range(5)]
        deploys = [f"{ds}/deploy/{s}" for s in protocol.SEEDS]
        tasks.update({key: () for key in pilots})
        tasks.update({key: (pilots[k],) for k, key in enumerate(oofs)})
        tasks.update({key: tuple(pilots) for key in deploys})
        tasks[f"{ds}/probe"] = ()
        tasks[f"{ds}/readout"] = (*oofs, *deploys, f"{ds}/probe")
        tasks[f"{ds}/profile"] = (f"{ds}/readout",)
    return tasks


def _marker(key):
    ds, kind, *index = key.split("/")
    if index:
        return OUT / key / "fit.json"
    if kind == "probe":
        # Separate task receipt so the probe's own cache check always runs on first use.
        return OUT / ds / "probe.json"
    if kind == "profile":
        return OUT / ds / "profile.json"
    return OUT / ds / "report.json"


def eligible(key, gpu_name):
    return not key.endswith("/profile") or "3090" in gpu_name


def _fit(ds, kind, index, device):
    from .model import build_model
    from .training import predict_rows, run_training
    source = prepared(ds, "train", "G")
    plan = grouped_plan(source.ids, inner_seed=2026)
    directory = OUT / ds / kind / str(index)
    directory.mkdir(parents=True, exist_ok=True)
    stop = held = None
    if kind == "pilot":
        fit, stop = plan[index]["fit"], plan[index]["early_stop"]
        seed, limit = 2026 + index, training_budget(ds)
    elif kind == "oof":
        fit, held = plan[index]["refit"], plan[index]["outer_held"]
        pilot = protocol.read_json(OUT / ds / "pilot" / str(index) / "fit.json")
        seed, limit = 12026 + index, pilot["best_epoch"]
    else:
        pilots = [protocol.read_json(OUT / ds / "pilot" / str(k) / "fit.json") for k in range(5)]
        curves = [[e["inner_native_mae"]["mean"] for e in p["history"]] for p in pilots]
        sizes = [len(p["early_stop"]) for p in plan]
        seed, limit = index, pooled_epoch(curves, sizes)
        fit = np.arange(len(source.ids))
    stats = fit_role_statistics(source, fit)
    spec = protocol.DATASETS[ds]
    identity = dict(dataset=ds, kind=kind, index=index, seed=seed, limit=limit, inject_at=14,
                    split_at=24, raw_sha256=spec["sha256"], code=protocol.file_hash(OUT / "protocol.json"),
                    fit=protocol.fingerprint([source.ids[i] for i in fit]),
                    stop=protocol.fingerprint([source.ids[i] for i in stop]) if stop is not None else None)
    tokenizer = load_tokenizer(BACKBONE)

    def loader(part, ix, **kwargs):
        return make_loader(part, stats, ix, tokenizer, BACKBONE, spec["profile"], seed=seed,
                           batch_size=4, **kwargs)

    archived_training._seed(seed)
    model = build_model(ds, device)
    resume = directory / "resume.pt"
    report = run_training(model=model, fit_loader=loader(source, fit, labels=True, shuffle=True),
                          ds=ds, limit=limit, seed=seed, identity=identity, resume_path=resume,
                          stop_loader=loader(source, stop, labels=True) if stop is not None else None,
                          statistics=stats)
    artifacts = [directory / "checkpoint.pt"]
    save_torch(artifacts[0], dict(weights=archived_training._weights(model), statistics=stats,
                                  epoch=report["best_epoch"], identity=identity))
    if kind != "pilot":
        target = source if kind == "oof" else prepared(ds, "valid", "G")
        rows = predict_rows(model, loader(target, held))
        ids = list(np.asarray(source.ids)[held]) if kind == "oof" else target.ids
        if list(rows["ids"]) != ids:
            raise ValueError("EMA prediction row order differs from expected recipients")
        path = directory / ("held.npz" if kind == "oof" else "valid.npz")
        save_npz(path, **rows)
        artifacts.append(path)
    report.update(identity=identity, n_fit=len(fit), n_stop=0 if stop is None else len(stop),
                  sha256={p.name: protocol.file_hash(p) for p in artifacts})
    protocol.atomic_json(directory / "fit.json", report)
    resume.unlink(missing_ok=True)


def _reference(ds, device, source, probe_source):
    """Construct the original live Stage 2 pair using read-only validation inputs."""
    from ..stage2 import experts, probe as old_probe
    from ..stage2.profile import _measure, text_peer
    key = evaluation.ARCHIVED_U
    seed = protocol.SEEDS[0]
    if ds in ("sims", "mosi"):
        pair, probe, stats = analysis._pilot_reference(ds, source, device)
        fit = analysis._stage2_file("four_dataset", f"{ds}/fits.json")
    else:
        root = protocol.STAGE2_ROOT
        for role in ("G", "T"):
            for name in ("checkpoint.pt", "run.json"):
                analysis._stage2_file(f"{ds}/deploy/{role}/{seed}", name)
        analysis._stage2_file(f"{ds}/deploy/G/{seed}", "statistics.pt")
        analysis._stage2_file(f"{ds}/probe", "deploy.pt")
        first = experts.Predictor(root, ds, "G", seed, "valid")
        pair = [first, experts.Predictor(root, ds, "T", seed, "valid", model=text_peer(first.model))]
        probe, stats, _ = old_probe.load_deploy(root / ds / "probe", protocol.DATASETS[ds], "cpu")
        fit = analysis._stage2_file(f"{ds}/fits", "fits.json")
    return _measure(pair, protocol.read_json(fit)["fits"], [key], probe_source, probe, stats)[key]


def profile(ds, device):
    from .model import build_model
    from .probe import infer_batch, load_probe_v2
    from .readout import predict
    gpu_name = torch.cuda.get_device_name(device)
    if not eligible(f"{ds}/profile", gpu_name):
        raise ValueError("Latency measurements require an RTX 3090")
    directory = OUT / ds
    ckpt_dir = directory / "deploy" / str(protocol.SEEDS[0])
    note = protocol.read_json(ckpt_dir / "fit.json")
    checkpoint = ckpt_dir / "checkpoint.pt"
    if protocol.file_hash(checkpoint) != note["sha256"]["checkpoint.pt"]:
        raise ValueError("Deployment checkpoint digest differs")
    bundle = archived_training._load(checkpoint)
    model = build_model(ds, device).eval()
    archived_training._restore(model, bundle["weights"])
    source, probe_source = prepared(ds, "valid", "G"), prepared(ds, "valid", "probe")
    if source.ids != probe_source.ids:
        raise ValueError("Candidate expert/probe validation IDs differ")
    tokenizer = load_tokenizer(BACKBONE)
    collate = make_collator(tokenizer, BACKBONE, protocol.DATASETS[ds]["profile"])
    expert_rows = PreparedDataset(source, bundle["statistics"], labels=False)
    del bundle
    probe, stats = load_probe_v2(ds, device)
    probe_rows = PreparedDataset(probe_source, stats, labels=False)
    fits = protocol.read_json(directory / "readouts" / "fits.json")
    costs = {}
    for size in (1, 4):
        def deployment():
            batch = collate([expert_rows[i] for i in range(size)])
            out = model(archived_training._on_device(batch, device))
            raw = collate_batch([probe_rows[i] for i in range(size)])
            table = infer_batch(probe, raw, device)
            for role in ("T", "G"):
                table[role] = out[role]["score"].float().cpu().numpy()
                table["logits_" + role] = out[role]["logits"].float().cpu().numpy()
            return predict(fits, "U4_R_CU", table)[0]

        calls = [0] * len(model.layers)
        def counter(i):
            def hook(module, args):
                calls[i] += 1
            return hook
        hooks = [layer.register_forward_pre_hook(counter(i)) for i, layer in enumerate(model.layers)]
        try:
            with torch.inference_mode():
                scores = deployment()
            if calls != [1] * 28 or scores.shape != (size,) or not np.isfinite(scores).all():
                raise ValueError("Candidate did not execute the registered OnePass path")
        finally:
            for handle in hooks:
                handle.remove()
        costs[str(size)] = dict(analysis._time_live(deployment, device), ids=source.ids[:size],
                                forwards_per_batch=1, block_calls=calls)
    del deployment, model, probe
    gc.collect()
    torch.cuda.empty_cache()
    ref = _reference(ds, device, source, probe_source)
    if any(costs[n]["ids"] != ref[n]["ids"] for n in costs):
        raise ValueError("Latency workloads used different clip IDs")
    return dict(device=gpu_name, candidate_method="U4_R_CU", reference_method=evaluation.ARCHIVED_U,
                candidate=costs, reference=ref,
                median_ratio={n: costs[n]["median_ms"] / ref[n]["median_ms"] for n in costs})


def _run_task(key, device):
    from .probe import train_probe
    ds, kind, *index = key.split("/")
    if index:
        _fit(ds, kind, int(index[0]), device)
    elif kind == "probe":
        train_probe(ds, device)
        protocol.atomic_json(_marker(key), {"manifest": protocol.file_hash(
            ROOT / "probes_v2" / ds / "manifest.json")})
    elif kind == "readout":
        directory = OUT / ds
        report, _, _ = fit_and_evaluate(ds, directory, "v2", directory / "readouts")
        mae = {name: v["native_mae"] for name, v in report["methods"].items()}
        protocol.atomic_json(_marker(key), dict(native_mae={**mae, **report["historical_native_mae"]},
                                                validation=report))
        publish_summary(2)
    else:
        protocol.atomic_json(_marker(key), profile(ds, device))
        publish_summary(2)


def _register_protocol():
    files = sorted(Path(__file__).parent.glob("*.py"))
    manifest = dict(schema="pure-onepass-v1", backbone=BACKBONE, inject_at=14, split_at=24,
                    train_seed=2026, deploy_seeds=list(protocol.SEEDS),
                    pure_sources={p.name: protocol.file_hash(p) for p in files},
                    data={ds: spec["sha256"] for ds, spec in protocol.DATASETS.items()})
    path = OUT / "protocol.json"
    with claim(OUT / ".protocol.lock", blocking=True):
        if path.exists():
            if protocol.read_json(path) != manifest:
                raise RuntimeError("Existing OnePass output belongs to another protocol revision")
        else:
            protocol.atomic_json(path, manifest)


def run_worker(datasets, device):
    tasks = plan_tasks(datasets)
    gpu_name = torch.cuda.get_device_name(device)
    _register_protocol()
    while True:
        pending = [key for key in tasks if eligible(key, gpu_name) and not _marker(key).is_file()]
        if not pending:
            break
        for key in pending:
            if not all(_marker(parent).is_file() for parent in tasks[key]):
                continue
            with claim(OUT / "claims" / (key.replace("/", "-") + ".lock")) as owned:
                if not owned or _marker(key).exists():
                    continue
                print(f"[{gpu_name}] starting {key}", flush=True)
                _run_task(key, device)
                print(f"[{gpu_name}] committed {key}", flush=True)
                break
        else:
            time.sleep(5)
    publish_summary(2)
