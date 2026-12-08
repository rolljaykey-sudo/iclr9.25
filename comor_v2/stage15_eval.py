"""Endpoint references keep the observed slots and their RoPE positions fixed."""
import numpy as np
import torch

from .evaluation import _index, _write_csv, metrics
from .oof_probe import shapley_utilities
from .runtime import write_json
from .stage15_io import checked

CORNERS = ("00", "10", "01", "11")


@torch.inference_mode()
def natural_predictions(model, loader, dataset, scale):
    model.eval()
    rows = []
    for b in loader:
        out = model(b)
        for sid, y, score, gates, mask in zip(b["id"], b["labels"].tolist(),
                (out["z_hat"].float()*scale).tolist(), out["gates"].tolist(), b["presence"].tolist()):
            rows.append(dict(id=sid, label=y, prediction=score, gate_a=gates[0], gate_v=gates[1],
                             present_a=int(mask[0]), present_v=int(mask[1])))
    _index(rows)
    return rows, metrics(dataset, [r["label"] for r in rows], [r["prediction"] for r in rows])


@torch.inference_mode()
def corner_reference(model, loader, dataset, scale):
    model.eval()
    rows, identity_error = [], 0.
    for b in loader:
        natural = model(b)
        identical = model(b, gate_override=natural["gates"])
        for key in ("z_hat", "polarity", "gates"):
            delta = (natural[key]-identical[key]).abs().max().item()
            if not np.isfinite(delta) or delta >= 1e-6:
                raise ValueError(f"Natural self-override mismatch ({key}): {delta}")
            identity_error = max(identity_error, delta)
        values = []
        for name in CORNERS:
            gates = torch.tensor([int(v) for v in name], dtype=torch.float32,
                                 device=b["presence"].device).expand(len(b["id"]), 2)
            values.append(model(b, gate_override=gates)["z_hat"].float())
        scores = (torch.stack(values, dim=1) * scale).double()
        label = b["labels"].double().reshape(-1, 1)
        losses = (scores - label).abs()
        official = (scores.clamp(-1, 1)-label).abs() if dataset == "sims" else losses
        u = shapley_utilities(losses/scale).tolist()
        u_off = shapley_utilities(official/scale).tolist()
        for i, (sid, p, gates, mask) in enumerate(zip(b["id"], scores.tolist(), natural["gates"].tolist(),
                                                       b["presence"].tolist())):
            rows.append(dict(id=sid, label=float(label[i,0]), present_a=int(mask[0]), present_v=int(mask[1]),
                             gate_a=gates[0], gate_v=gates[1], natural=float(natural["z_hat"][i]*scale),
                             **dict(zip(CORNERS, p)), u_a=u[i][0], u_v=u[i][1],
                             u_a_official=u_off[i][0], u_v_official=u_off[i][1]))
    _index(rows)
    labels = np.asarray([r["label"] for r in rows])
    scores = np.array([[r[c] for c in CORNERS] for r in rows])
    raw = np.abs(scores-labels[:,None])
    errors = np.abs(scores.clip(-1,1)-labels[:,None]) if dataset == "sims" else raw
    report = {name: metrics(dataset, labels, [r[name] for r in rows]) for name in ("natural", *CORNERS)}
    report.update(oracle_mae=float(errors.min(1).mean()), raw_oracle_mae=float(raw.min(1).mean()),
                  identity_override_max_diff=identity_error, samples=len(rows))
    return rows, report


def export_base(model, loader, dataset, scale, directory):
    directory = checked(directory)
    if model.variant == "G":
        rows, report = corner_reference(model, loader, dataset, scale)
        _write_csv(checked(directory/"g_reference.csv"), rows)
        predictions = [{k:r[k] for k in ("id","label","present_a","present_v","gate_a","gate_v")} |
                       {"prediction":r["natural"]} for r in rows]
    else:
        predictions, normal = natural_predictions(model, loader, dataset, scale)
        report = {"natural":normal, "samples":len(predictions)}
    _write_csv(checked(directory/"normal_predictions.csv"), predictions)
    write_json(checked(directory/"report.json"), report)
    return report
