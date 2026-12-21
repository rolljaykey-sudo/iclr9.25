"""Train-only pilot/OOF/readout fits, deployment, official validation and live profiling."""
import onepass_paths as paths
from contextlib import contextmanager
import errno
import fcntl
import gc
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import torch

from ..stage2.data import PreparedDataset
from ..stage3 import protocol
from ..stage3.backends import load_tokenizer
from ..stage3.data import atomic_binary, make_loader, save_npz, save_torch
from ..stage3.training import _load, _on_device, _restore, _seed
from . import DATASETS, ROLES, check_source, fit_role_statistics, grouped_plan, prepared

OUT = paths.OUTPUT / "outputs_stage3_v3" / "onepass_v3"
BACKBONE = "qwen25_7b"
# Official-validation aggregates supplied with the experiment. These are reporting
# controls only. None participates in horizon selection, calibration, or routing.
VALID_REFERENCES = {
    "mosi": (.5146, .4986, .5173),
    "mosei": (.45985, .4461, .44271),
    "sims": (.3341, .3446, .3314),
    "simsv2": (.2634, .2748, .2704),
}


@contextmanager
def claim(path, *, blocking=False):
    """filesystem POSIX whole-file record lock. The inode remains stable across workers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.lockf(stream, flags, 0, 0, os.SEEK_SET)
        except OSError as exc:
            if blocking or exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            yield False
            return
        try:
            yield True
        finally:
            fcntl.lockf(stream, fcntl.LOCK_UN, 0, 0, os.SEEK_SET)


def plan_tasks(datasets):
    tasks = {}
    for ds in datasets:
        check_source(ds, "train")
        pilots = [f"{ds}/pilot/{k}" for k in range(5)]
        oofs = [f"{ds}/oof/{k}" for k in range(5)]
        deploys = [f"{ds}/deploy/{s}" for s in protocol.SEEDS]
        tasks.update((key, ()) for key in pilots)
        tasks.update((key, (pilots[k],)) for k, key in enumerate(oofs))
        tasks.update((key, tuple(pilots)) for key in deploys)
        tasks[f"{ds}/readout"] = tuple(oofs)
        tasks[f"{ds}/valid"] = (f"{ds}/readout", *deploys)
        tasks[f"{ds}/profile"] = (f"{ds}/valid",)
    return tasks


def _marker(key):
    ds, kind, *index = key.split("/")
    if index:
        return OUT / key / "fit.json"
    return OUT / ds / {"readout": "readouts/fits.json", "valid": "report.json",
                       "profile": "profile.json"}[kind]


def eligible(key, gpu_name):
    return not key.endswith("/profile")  # use the matched profiler separately


def register_protocol():
    package = Path(__file__).resolve().parent
    files = sorted(package.glob("*.py"))
    shared = ("stage3/backends/qwen25.py", "stage3/lora.py", "stage3/readout.py",
              "stage3/analysis.py", "stage3/evaluation.py", "stage3/data.py", "stage3/training.py",
              "stage3_pure/__init__.py", "stage3_pure/model.py", "stage3_pure/training.py",
              "stage2/data.py", "stage2/experts.py", "stage2/profile.py", "stage2/readout.py",
              "data.py", "model.py", "stage15_model.py", "oof_probe.py")
    manifest = dict(schema="onepass-v3.1", backbone=protocol.BACKBONES[BACKBONE],
                    grouped_seed=2026, seeds=list(protocol.SEEDS),
                    code={p.name: protocol.file_hash(p) for p in files},
                    shared_code={s: protocol.file_hash(package.parent / s) for s in shared},
                    corpora={ds: protocol.DATASETS[ds]["sha256"] for ds in DATASETS})
    path = OUT / "protocol.json"
    with claim(OUT / ".protocol.lock", blocking=True):
        if path.exists():
            if protocol.read_json(path) != manifest:
                raise RuntimeError(f"Existing output belongs to another revision: {path}")
        else:
            protocol.atomic_json(path, manifest)


def _artifact(ds, kind, index, name):
    directory = OUT / ds / kind / str(index)
    note = protocol.read_json(directory / "fit.json")
    file = directory / name
    if protocol.file_hash(file) != note["sha256"][name]:
        raise ValueError(f"Artifact differs from its fit receipt: {file}")
    return file


def _fit(ds, kind, index, device):
    from .model import build_model, make_collator
    from .training import fit_model, predict_rows

    source = prepared(ds, "train")
    plan = grouped_plan(source.ids)
    directory = OUT / ds / kind / str(index)
    directory.mkdir(parents=True, exist_ok=True)
    stop = held = clocks = None
    if kind == "pilot":
        fit, stop = plan[index]["fit"], plan[index]["early_stop"]
        seed = 2026 + index
    elif kind == "oof":
        fit, held = plan[index]["refit"], plan[index]["outer_held"]
        pilot = protocol.read_json(_marker(f"{ds}/pilot/{index}"))
        clocks = (pilot["k_t"], pilot["k_m"])
        seed = 12026 + index
    elif kind == "deploy" and index in protocol.SEEDS:
        pilots = [protocol.read_json(_marker(f"{ds}/pilot/{k}")) for k in range(5)]
        clocks = tuple(int(np.median([p[field] for p in pilots])) for field in ("k_t", "k_m"))
        seed, fit = index, np.arange(len(source.ids))
    else:
        raise ValueError(f"Unknown fit {kind}/{index}")
    ids = np.asarray(source.ids)
    identity = dict(dataset=ds, kind=kind, index=index, seed=seed, clocks=clocks and list(clocks),
                    code=protocol.file_hash(OUT / "protocol.json"),
                    fit=protocol.fingerprint(ids[fit].tolist()),
                    stop=None if stop is None else protocol.fingerprint(ids[stop].tolist()),
                    held=None if held is None else protocol.fingerprint(ids[held].tolist()))
    stats = fit_role_statistics(source, fit)
    tokenizer = load_tokenizer(BACKBONE)
    profile_name = protocol.DATASETS[ds]["profile"]
    collate = make_collator(tokenizer, profile_name)

    def loader(source, indices, *, labels=False, shuffle=False):
        return make_loader(source, stats, indices, tokenizer, BACKBONE, profile_name, seed=seed,
                           labels=labels, shuffle=shuffle, batch_size=4, collator=collate)

    _seed(seed)
    model = build_model(ds, device)
    task_parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    report = fit_model(model, loader(source, fit, labels=True, shuffle=True),
                       loader(source, stop, labels=True) if stop is not None else None,
                       ds=ds, seed=seed, clocks=clocks, directory=directory, identity=identity)
    artifacts = []
    if kind == "deploy":
        checkpoint = directory / "checkpoint.pt"
        save_torch(checkpoint, dict(identity=identity, statistics=stats,
                                    weights={n: p.detach().cpu() for n, p in task_parameters.items()}))
        artifacts.append(checkpoint)
    if kind != "pilot":
        target = source if kind == "oof" else prepared(ds, "valid")
        rows = predict_rows(model, loader(target, held))
        expected = ids[held] if kind == "oof" else target.ids
        if not np.array_equal(rows["ids"], expected):
            raise ValueError("Prediction recipient IDs differ from the registered split")
        file = directory / ("held.npz" if kind == "oof" else "valid.npz")
        save_npz(file, **rows)
        artifacts.append(file)
    report.update(identity=identity, n_fit=len(fit), n_stop=0 if stop is None else len(stop),
                  sha256={p.name: protocol.file_hash(p) for p in artifacts})
    protocol.atomic_json(directory / "fit.json", report)
    if (directory / "resume_v3").is_dir():
        shutil.rmtree(directory / "resume_v3")


def _prediction_file(ds, kind, index, filename, ids):
    with np.load(_artifact(ds, kind, index, filename), allow_pickle=False) as data:
        rows = {k: data[k] for k in data.files}
    if not np.array_equal(rows["ids"], ids) or any(len(v) != len(ids) for v in rows.values()):
        raise ValueError(f"Misaligned {ds}/{kind}/{index} predictions")
    return rows


def _readout(ds):
    from .readout import fit_readout
    train = prepared(ds, "train", "T")
    ids = np.asarray(train.ids)
    labels = np.asarray(train.labels, float) / protocol.DATASETS[ds]["scale"]
    parts = []
    for k, fold in enumerate(grouped_plan(train.ids)):
        held = fold["outer_held"]
        rows = _prediction_file(ds, "oof", k, "held.npz", ids[held])
        parts.append(dict(rows, z=labels[held], fold=np.full(len(held), k, dtype=int)))
    table = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if len(table["ids"]) != len(ids) or set(table["ids"]) != set(ids):
        raise ValueError("Incomplete held prediction coverage")
    protocol.atomic_json(_marker(f"{ds}/readout"), fit_readout(table, ds))


def _valid(ds):
    from .readout import evaluate_valid
    source = prepared(ds, "valid", "T")
    tables = {}
    for seed in protocol.SEEDS:
        rows = _prediction_file(ds, "deploy", seed, "valid.npz", source.ids)
        rows["z"] = np.asarray(source.labels, float) / protocol.DATASETS[ds]["scale"]
        tables[str(seed)] = rows
    fits = protocol.read_json(_marker(f"{ds}/readout"))
    scored, report = evaluate_valid(fits, tables, ds)
    methods = report["methods"]
    mae = methods["R_CU"]["native_mae"]
    controls = dict(zip(("Stage3_mid", "Dual7B_best_reported", "Combo2"), VALID_REFERENCES[ds]))
    report["reported_valid_references"] = controls
    report["native_mae_improvement_over_reference"] = {k: v - mae for k, v in controls.items()}
    static = methods["Static_Simplex"]["native_mae"]
    gap = static - methods["Oracle_4_hard"]["native_mae"]
    report["hard_oracle_gap_captured_vs_static"] = (static - mae) / gap if gap > 0 else None
    for seed, rows in scored.items():
        save_npz(OUT / ds / "readouts" / f"valid_{seed}.npz", **rows)
    protocol.atomic_json(_marker(f"{ds}/valid"), report)


def _reference(ds, device, source, statistics):
    """Time the actual Stage 2 dual model and U_four code with fresh task weights."""
    from ..oof_probe import CoalitionProbe
    from ..stage15_model import Stage15Model, TokenBatch15
    from ..stage2.experts import stream_backbone
    from ..stage2.profile import _measure, text_peer

    spec = protocol.DATASETS[ds]
    _seed(protocol.SEEDS[0])
    backbone = stream_backbone(protocol.BACKBONES[BACKBONE]["path"], device)
    model = Stage15Model(backbone, spec["audio_dim"], spec["vision_dim"], variant="G",
                         head="scalar" if spec["profile"] == "mosi" else "hl_gauss",
                         checkpointing=False, fp32_qk=True).eval()
    tok = load_tokenizer(BACKBONE)
    inputs = SimpleNamespace(source=source, tokenizer=tok, tokenize=TokenBatch15(
        tok, backbone.config.bos_token_id, {}, spec["profile"], 128))
    pair = [SimpleNamespace(model=m, device=device, inputs=inputs, stats=statistics, ids=source.ids)
            for m in (model, text_peer(model))]
    key = "dual_7b/plain/U_four"
    fit = dict(variant="U_four", family="dual_7b", track="plain", trainable=["w", "a", "b", "c"],
               w=.5, a=0., b=0., c=.1, visual_center=0.)
    probe = CoalitionProbe(SimpleNamespace(audio_dim=spec["audio_dim"], vision_dim=spec["vision_dim"]))
    return _measure(pair, {key: fit}, [key], source, probe.eval(), statistics)[key]


def profile(ds, device):
    from ..stage3.analysis import _time_live
    from .model import build_model, make_collator
    from .readout import predict_readout

    check_source(ds, "valid")
    gpu = torch.cuda.get_device_name(device)
    if not eligible(f"{ds}/profile", gpu):
        raise ValueError("The registered B1/B4 latency control requires an RTX 3090")
    ckpt = _load(_artifact(ds, "deploy", protocol.SEEDS[0], "checkpoint.pt"))
    model = build_model(ds, device)
    _restore(model, ckpt["weights"])
    model.eval()
    stats = ckpt["statistics"]
    del ckpt
    source = prepared(ds, "valid")
    rows = PreparedDataset(source, stats, labels=False)
    collate = make_collator(load_tokenizer(BACKBONE), protocol.DATASETS[ds]["profile"])
    fit = protocol.read_json(_marker(f"{ds}/readout"))
    costs = {}
    for size in (1, 4):
        def deployment():
            batch = collate([rows[i] for i in range(size)])
            out = model(_on_device(batch, device))
            # One device-to-host transfer for the complete CPU readout.
            endpoints = torch.stack([torch.cat((out[r]["score"][:, None], out[r]["logits"]), dim=1)
                                     for r in ROLES], dim=1).float().cpu().numpy()
            table = {r: endpoints[:, j, 0] for j, r in enumerate(ROLES)}
            table.update({"logits_" + r: endpoints[:, j, 1:] for j, r in enumerate(ROLES)})
            table.update(presence=batch["presence"].numpy(), quality=batch["quality"].numpy(),
                         ids=np.asarray(source.ids[:size]))
            pred, _ = predict_readout(fit, table, method="R_CU")
            return pred["R_CU"]

        calls = [0] * len(model.layers)
        def counter(i):
            def count(module, args):
                calls[i] += 1
            return count
        handles = [layer.register_forward_pre_hook(counter(i)) for i, layer in enumerate(model.layers)]
        try:
            with torch.inference_mode():
                scores = deployment()
            if calls != [1] * 28 or scores.shape != (size,) or not np.isfinite(scores).all():
                raise RuntimeError("Invalid one-pass deployment trace")
        finally:
            for hook in handles:
                hook.remove()
        costs[str(size)] = dict(_time_live(deployment, device), ids=source.ids[:size],
                                forwards_per_batch=1, block_calls=calls)
    del deployment, model
    gc.collect()
    torch.cuda.empty_cache()
    reference = _reference(ds, device, source, stats)
    if any(costs[n]["ids"] != reference[n]["ids"] or reference[n]["forwards_per_batch"] != 2
           for n in costs):
        raise RuntimeError("Unmatched dual-stream latency control")
    ratios = {n: costs[n]["median_ms"] / reference[n]["median_ms"] for n in costs}
    return dict(device=gpu, dataset=ds, split="valid", candidate=costs, reference=reference,
                reference_method="Stage 2 Dual-7B U_four, fresh task parameters for timing only",
                median_ratio=ratios, meets_budget=all(x <= .72 for x in ratios.values()))


def _run_task(key, device):
    ds, kind, *index = key.split("/")
    if index:
        _fit(ds, kind, int(index[0]), device)
    elif kind == "readout":
        _readout(ds)
    elif kind == "valid":
        _valid(ds)
    elif kind == "profile":
        protocol.atomic_json(_marker(key), profile(ds, device))
    else:
        raise ValueError(key)


def run_worker(datasets, device):
    tasks = plan_tasks(datasets)
    register_protocol()
    gpu = torch.cuda.get_device_name(device)
    while True:
        pending = [key for key in tasks if eligible(key, gpu) and not _marker(key).is_file()]
        if not pending:
            break
        for key in pending:
            if not all(_marker(p).is_file() for p in tasks[key]):
                continue
            with claim(OUT / "claims" / (key.replace("/", "-") + ".lock")) as owned:
                if not owned or _marker(key).is_file():
                    continue
                print(f"[{gpu}] starting {key}", flush=True)
                _run_task(key, device)
                print(f"[{gpu}] committed {key}", flush=True)
            if key.endswith(("/valid", "/profile")):
                publish_summary()
            break
        else:
            time.sleep(5)
    publish_summary()


def publish_summary():
    """Rebuild both summaries from committed receipts under one cross-worker lock."""
    with claim(OUT / ".summary.lock", blocking=True):
        reports = {}
        lines = ["# CoMoR-OnePass v3 official validation", "",
                 "| Dataset | Method | Native MAE, three-seed mean |",
                 "| --- | --- | ---: |"]
        gains, latency = [], []
        for ds in DATASETS:
            report_path = _marker(f"{ds}/valid")
            if not report_path.is_file():
                continue
            report = protocol.read_json(report_path)
            reports[ds] = {"validation": report}
            for method, record in report["methods"].items():
                lines.append(f'| {ds} | {method} | {record["native_mae"]:.5f} |')
            delta = report.get("native_mae_improvement_over_reference")
            if delta:
                gains.append(f'| {ds} | {delta["Stage3_mid"]:+.5f} |'
                             f' {delta["Dual7B_best_reported"]:+.5f} | {delta["Combo2"]:+.5f} |')
            path = _marker(f"{ds}/profile")
            if path.is_file():
                cost = protocol.read_json(path)
                reports[ds]["latency"] = cost
                ratios = cost["median_ratio"]
                latency.append(f'| {ds} | {ratios["1"]:.4f} | {ratios["4"]:.4f} |'
                               f' {"pass" if cost["meets_budget"] else "miss"} |')
        if gains:
            lines.extend(["", "R_CU native MAE improvement over the supplied validation averages.",
                          "", "| Dataset | Stage 3_mid | Dual-7B | Combo 2 |",
                          "| --- | ---: | ---: | ---: |", *gains])
        paired_lines = []
        for ds, bundle in reports.items():
            comp = bundle["validation"].get("comparisons", {})
            for key in ("R_CU over Static_Simplex", "R_CU over R_C", "R_CU over R_U",
                        "R_CU over R_CU_shuffle", "Oracle_4_hard over Oracle_2_hard"):
                if key in comp:
                    c = comp[key]
                    ci = c["ci95"]
                    ci_s = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "—"
                    paired_lines.append(f"| {ds} | {key} | {c['mean']:+.5f} {ci_s} | {c['positive_seeds']}/3 |")
        if paired_lines:
            lines.extend(["", "Paired 5,000-draw source-video bootstrap contrasts (native MAE).",
                          "", "| Dataset | Contrast | Mean [95% CI] | Positive seeds |",
                          "| --- | --- | ---: | ---: |", *paired_lines])
        if latency:
            lines.extend(["", "Median end-to-end latency relative to live Stage 2 Dual-7B on RTX 3090.",
                          "", "| Dataset | B1 | B4 | Both ≤ 0.72 |", "| --- | ---: | ---: | --- |",
                          *latency])
        protocol.atomic_json(OUT / "summary_valid.json", dict(split="valid", datasets=reports))
        with atomic_binary(OUT / "summary_valid.md") as stream:
            stream.write(("\n".join(lines) + "\n").encode())
