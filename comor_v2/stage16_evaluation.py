"""Locked expert deployment and paired raw-stream and scalar-gate interventions."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch

from . import stage15_io as archive
from . import stage16_io as io
from .evaluation import _index, _read_csv, _write_csv, metrics, paired_video_interval
from .runtime import file_hash, write_json
from .stage15_eval import natural_predictions
from .stage15_run import restore_base

AV_REPEATS = 5
GATE_REPEATS = 20


def paired_permutations(ids, presence, dataset, split, kind, count):
    """Permute over the entire split. Every nonsingleton recipient gets a different same-pattern donor."""
    keys = {"gate": 0, "av": 1}
    rng = np.random.default_rng(np.random.SeedSequence([4616, archive.DATASETS.index(dataset),
        ("valid", "test").index(split), keys[kind]]))
    presence = np.asarray(presence, dtype=bool)
    if presence.shape != (len(ids), 2) or len(ids) != len(set(ids)) or not len(ids):
        raise ValueError("Expected unique split IDs and aligned A/V presence")
    strata = {}
    for i, pattern in enumerate(presence):
        strata.setdefault(tuple(pattern), []).append(i)
    result = []
    for _ in range(count):
        donor = np.arange(len(ids))
        for key in sorted(strata):
            group = np.asarray(sorted(strata[key], key=lambda i: ids[i]))
            if len(group) > 1:
                # Rejection samples uniformly over all derangements of this stratum.
                proposed = rng.permutation(group)
                while np.any(proposed == group):
                    proposed = rng.permutation(group)
                donor[group] = proposed
        result.append(donor)
    return result


def _aligned(rows, ids, labels, presence):
    indexed = _index(rows)
    if set(indexed) != set(ids):
        raise ValueError("Deployment IDs differ from the evaluation split")
    ordered = [indexed[i] for i in ids]
    y = np.array([float(r["label"]) for r in ordered])
    observed = np.array([[int(r["present_a"]), int(r["present_v"])] for r in ordered])
    if not np.allclose(y, labels, atol=1e-6, rtol=0) or not np.array_equal(observed, presence):
        raise ValueError("Deployment labels or observation masks disagree")
    return ordered


def _release_model():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _expert(ctx, lock, dataset, seed, split, variant, ids, labels, presence):
    record = archive.check_base(dataset, lock["recipe"], seed, variant)
    if record["recipe_key"] != lock["recipe_key"] or record["sources"] != lock["sources"]:
        raise ValueError(f"{variant} deployment does not match the locked experiment")
    base = archive.base_dir(dataset, lock["recipe"], seed, variant)
    marker = base / split / "complete.json"
    # Legacy T test receipts bind the checkpoint but have no hash for the CSV.
    # For that split recover T1/T2 directly from their existing checkpoints.
    if split == "valid" or (variant == "G" and marker.is_file()):
        if split == "test":
            release = archive.read(marker)
            if (release["checkpoint_sha256"] != record["checkpoint_sha256"]
                    or release["recipe_key"] != lock["recipe_key"]):
                raise ValueError("Stale released test predictions")
        else:
            release = record
        path = base / split / ("g_reference.csv" if variant == "G" else "normal_predictions.csv")
        digest = file_hash(path)
        if variant == "G" and release.get("reference_sha256") != digest:
            raise ValueError("Archived G reference hash mismatch")
        rows = _aligned(_read_csv(path), ids, labels, presence)
        key = "natural" if variant == "G" else "prediction"
        native = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        measured = metrics(dataset, labels, native)["selection_mae"]
        if split == "valid" and abs(measured-record["best_valid_mae"]) > 1e-6:
            raise ValueError(f"{variant} validation export differs from the selected checkpoint")
        provenance = {"source": str(path), "export_sha256": digest}
    else:
        # Only test can lack committed Stage 1.5 exports. Keep inference read-only.
        model, restored_sha = restore_base(ctx, lock, seed, variant=variant)
        if restored_sha != record["checkpoint_sha256"]:
            raise ValueError("Restored expert checkpoint mismatch")
        try:
            rows, _ = natural_predictions(model, ctx.loader(split, lock["recipe"], seed),
                                           dataset, ctx.spec.scale)
        finally:
            del model
            _release_model()
        rows = _aligned(rows, ids, labels, presence)
        native = np.asarray([float(r["prediction"]) for r in rows], dtype=np.float64)
        provenance = {"source":"read-only checkpoint inference; no hash-bound Stage 1.5 export"}
    if not np.isfinite(native).all():
        raise ValueError("Nonfinite expert scores")
    return native / ctx.spec.scale, dict(provenance, seed=seed, checkpoint_sha256=record["checkpoint_sha256"])


def _cpu(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _deployment_table(ctx, lock, dataset, seed, split):
    part = ctx.splits[split]
    probe = ctx.cache["splits"][split]
    ids = list(part.ids)
    if ctx.sources != lock["sources"] or list(probe["ids"]) != ids or len(set(ids)) != len(ids):
        raise ValueError("Context or probe IDs changed since locking the recipe")
    if part.labels is None:
        raise ValueError(f"No label access for {split}")
    labels = np.asarray(part.labels, dtype=np.float64).reshape(-1)
    presence = _cpu(probe["presence"]).astype(bool)
    probabilities = _cpu(probe["probabilities"])
    quality = _cpu(part.quality)
    if (labels.shape != (len(ids),) or probabilities.shape != (len(ids),3,7)
            or quality.shape != presence.shape or presence.shape != (len(ids),2)):
        raise ValueError("Misaligned recipient features or labels")
    next_seed = archive.SEEDS[(archive.SEEDS.index(seed)+1) % len(archive.SEEDS)]
    table = dict(ids=ids, z=labels / ctx.spec.scale, presence=presence,
                 quality=quality, probabilities=probabilities)
    records = {}
    for key, variant, expert_seed in (("T1","T",seed), ("T2","T",next_seed), ("G","G",seed)):
        table[key], records[key] = _expert(ctx, lock, dataset, expert_seed, split, variant, ids, labels, presence)
    return table, records


def donor_table(table, donor, swapped_g):
    """Keep recipient text distribution, T experts and labels; substitute donor A/V evidence."""
    mapped = dict(table)
    mapped["G"] = np.asarray(swapped_g, dtype=np.float64)
    if not np.array_equal(table["presence"], table["presence"][donor]):
        raise ValueError("A/V donors must match actual availability")
    mapped["quality"] = table["quality"][donor]
    mapped["probabilities"] = table["probabilities"].copy()
    mapped["probabilities"][:,1:] = table["probabilities"][donor,1:]
    return mapped


@torch.inference_mode()
def swapped_g_scores(model, recipients, donors, ids, donor_indices):
    """Re-pad through the native donor loader, then replace both tensor sequences and lengths."""
    model.eval()
    dest = {}
    expected = {sid:ids[int(i)] for sid,i in zip(ids,donor_indices,strict=True)}
    if len(set(expected.values())) != len(ids):
        raise ValueError("Donor IDs are not a split-wide permutation")
    for rec, d in zip(recipients, donors, strict=True):
        if ([expected[sid] for sid in rec["id"]] != list(d["id"])
                or not torch.equal(rec["presence"], d["presence"])):
            raise ValueError("Misaligned raw A/V donors or availability")
        mixed = dict(rec)
        for name in ("audio","vision","audio_lengths","vision_lengths","quality"):
            mixed[name] = d[name]
        mixed["probabilities"] = torch.cat((rec["probabilities"][:,:1], d["probabilities"][:,1:]), dim=1)
        z = model(mixed)["z_hat"].reshape(-1).double().tolist()
        for sid,val in zip(rec["id"], z, strict=True):
            if sid in dest:
                raise ValueError(f"Duplicate recipient {sid}")
            dest[sid] = val
    if dest.keys() != expected.keys() or not np.isfinite(list(dest.values())).all():
        raise ValueError("Incomplete or nonfinite donor G inference")
    return np.asarray([dest[i] for i in ids],dtype=np.float64)


def _errors(dataset, labels, predictions):
    if dataset == "sims":
        return np.abs(labels.clip(-1,1) - predictions.clip(-1,1))
    return np.abs(labels - predictions)


def evaluate_fit(fit, table, donors, replacement_scores, permutations, dataset, seed, split, scale, directory):
    from .stage16_routing import predict

    directory = io.checked(directory)
    ids = table["ids"]
    labels = table["z"] * scale
    def inference(inputs, overrides=None):
        score, gate = predict(fit, inputs, gate_override=overrides)
        score, gate = np.asarray(score,dtype=np.float64), np.asarray(gate,dtype=np.float64)
        if (score.shape != (len(ids),) or gate.shape != score.shape or
                not np.isfinite(score).all() or not np.isfinite(gate).all()):
            raise ValueError("Nonfinite or unaligned routing predictions")
        return score * scale, gate
    normal, gate = inference(table)
    baseline = _errors(dataset,labels,normal)
    train_mean = float(fit["train_mean_gate"])
    means, _ = inference(table, train_mean)
    shuffled_rows, swapped_rows = [], []
    deltas = {"mean_gate":_errors(dataset,labels,means)-baseline,
              "gate_shuffle":np.zeros_like(baseline), "av_frozen_gate":np.zeros_like(baseline),
              "av_recomputed_gate":np.zeros_like(baseline)}
    per_rep = {"gate_shuffle":[], "av_frozen_gate":[], "av_recomputed_gate":[]}
    for n,index in enumerate(permutations):
        scores, gates = inference(table, gate[index])
        deltas["gate_shuffle"] += (_errors(dataset,labels,scores) - baseline) / len(permutations)
        per_rep["gate_shuffle"].append(metrics(dataset,labels,scores))
        shuffled_rows.extend(dict(replicate=n,id=i,donor_id=ids[index[k]],gate=gates[k],prediction=scores[k])
                             for k,i in enumerate(ids))
    for n,(index,swapped_g) in enumerate(zip(donors, replacement_scores, strict=True)):
        substitute = donor_table(table,index,swapped_g)
        frozen, frozen_gates = inference(substitute,gate)
        recomputed, recomputed_gates = inference(substitute)
        for key,scores in (("av_frozen_gate",frozen), ("av_recomputed_gate",recomputed)):
            deltas[key] += (_errors(dataset,labels,scores) - baseline) / len(donors)
            per_rep[key].append(metrics(dataset,labels,scores))
        swapped_rows.extend(dict(replicate=n,id=i,donor_id=ids[index[k]],frozen_gate=frozen_gates[k],
            frozen_prediction=frozen[k],recomputed_gate=recomputed_gates[k],recomputed_prediction=recomputed[k])
                            for k,i in enumerate(ids))
    _write_csv(io.checked(directory/"gate_shuffle.csv"),shuffled_rows)
    _write_csv(io.checked(directory/"av_swap.csv"),swapped_rows)
    _write_csv(io.checked(directory/"predictions.csv"),[dict(id=i,label=labels[k],prediction=normal[k],gate=gate[k],
        mean_gate_prediction=means[k],shuffle_error_delta=deltas["gate_shuffle"][k],
        mean_gate_error_delta=deltas["mean_gate"][k],av_frozen_gate_error_delta=deltas["av_frozen_gate"][k],
        av_recomputed_gate_error_delta=deltas["av_recomputed_gate"][k]) for k,i in enumerate(ids)])
    intervals = {key:paired_video_interval(ids,changes,seed) for key,changes in deltas.items()}
    report = {"dataset":dataset,"seed":seed,"split":split,"family":fit["family"],"variant":fit["variant"],
              "track":"safe" if fit["protected"] else "plain",
              "normal":metrics(dataset,labels,normal), "mean_gate":metrics(dataset,labels,means),
              "train_mean_gate":train_mean, "gate_summary":{"mean":float(gate.mean()),"std":float(gate.std()),
                  "quantiles":np.quantile(gate,[0,.25,.5,.75,1]).tolist()},
              "paired_control_minus_normal":intervals, "replicate_metrics":per_rep,
              "gate_shuffle_delta_mae":intervals["gate_shuffle"]["mean"],
              "av_frozen_gate_delta_mae":intervals["av_frozen_gate"]["mean"],
              "av_recomputed_gate_delta_mae":intervals["av_recomputed_gate"]["mean"],
              "gate_definition":"Free router gate before any protected-score floor. Apply the track's score rule to each intervention."}
    write_json(io.checked(directory/"interventions.json"),report)
    return [directory / file for file in ("predictions.csv","gate_shuffle.csv","av_swap.csv","interventions.json")]


def evaluate_task(root,dataset,seed,split,ctx,lock,fits,*,unlock_test=False):
    """One real G forward per donor batch, reused by all readouts, including text controls."""
    root = io.checked(root)
    if split not in ("valid","test") or seed not in archive.SEEDS or dataset not in archive.DATASETS:
        raise ValueError("Unsupported Stage 1.6 evaluation task")
    if split == "test":
        io.require_release(root,dataset,unlock_test)
    directory = io.checked(root/"evaluation"/dataset/f"seed_{seed}"/split)
    table, records = _deployment_table(ctx,lock,dataset,seed,split)
    ids, presence = table["ids"], table["presence"]
    base_path = io.checked(directory/"base_predictions.csv")
    _write_csv(base_path,[dict(id=i,label=table["z"][k]*ctx.spec.scale,T1=table["T1"][k],T2=table["T2"][k],
                        G=table["G"][k],present_a=int(presence[k,0]),present_v=int(presence[k,1])) for k,i in enumerate(ids)])
    donors = paired_permutations(ids,presence,dataset,split,"av",AV_REPEATS)
    permutations = paired_permutations(ids,presence,dataset,split,"gate",GATE_REPEATS)
    model,digest = restore_base(ctx,lock,seed,variant="G")
    if digest != records["G"]["checkpoint_sha256"]:
        raise ValueError("Donor G checkpoint differs from the natural G expert")
    try:
        loader = ctx.loader(split,lock["recipe"],seed)
        replacement_scores = [swapped_g_scores(model,loader,ctx.loader(split,lock["recipe"],seed,indices=index.tolist()),ids,index)
                              for index in donors]
    finally:
        del model
        _release_model()
    raw_path = io.checked(directory/"donor_g.csv")
    _write_csv(raw_path,[dict(replicate=n,id=i,donor_id=ids[index[k]],swapped_G_normalized=scores[k])
               for n,(index,scores) in enumerate(zip(donors,replacement_scores,strict=True)) for k,i in enumerate(ids)])
    provenance = io.checked(directory/"deployment.json")
    write_json(provenance,{"dataset":dataset,"split":split,"seed":seed,"sources":records,"scale":ctx.spec.scale,
               "base_score_units":"normalized T1/T2/G; native label and per-run predictions",
               "donor_protocol":"joint A/V, whole-split within actual presence, no self except singleton, same plans across seeds and methods",
               "av_replicates":len(donors),"gate_replicates":len(permutations),
               "self_donors_per_av_repeat":[int(np.sum(index==np.arange(len(ids)))) for index in donors]})
    outputs = [base_path, raw_path, provenance]
    for (family,track,variant),fit in fits.items():
        if (family!=fit["family"] or variant!=fit["variant"] or track!=("safe" if fit["protected"] else "plain")
                or any(Path(k).name!=k or k in ("",".","..") for k in (family,track,variant))):
            raise ValueError("Invalid fitted variant identity or output path")
        outputs.extend(evaluate_fit(fit,table,donors,replacement_scores,permutations,dataset,seed,split,
                                    ctx.spec.scale,directory/family/track/variant))
    return outputs
