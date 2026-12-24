"""Original MetricsTop conventions, plus unrounded float64 values for selection."""
import numpy as np
from sklearn.metrics import f1_score, r2_score


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def binary_metrics(y, p):
    if not len(y):
        return None, None
    return float(np.mean(y == p)), float(f1_score(y, p, average="weighted", zero_division=0))


def metrics(dataset, predictions, labels):
    pred, truth = (np.asarray(x).reshape(-1) for x in (predictions, labels))
    if pred.shape != truth.shape or not len(pred) or not np.isfinite([pred, truth]).all():
        raise ValueError("Invalid predictions or labels")
    english = dataset in ("mosi", "mosei")
    if english:
        valid = truth != 0
        nonzero = binary_metrics(truth[valid] > 0, pred[valid] > 0)
        all_rows = binary_metrics(truth >= 0, pred >= 0)
        raw = dict(Non0_acc_2=nonzero[0], Non0_F1_score=nonzero[1],
                   Has0_acc_2=all_rows[0], Has0_F1_score=all_rows[1])
        for k in (5, 7):
            r = k // 2
            raw[f"Mult_acc_{k}"] = float(np.mean(np.rint(np.clip(pred, -r, r)) ==
                                                np.rint(np.clip(truth, -r, r))))
        acc, f1 = nonzero if dataset == "mosi" else all_rows
    else:
        pred, truth = pred.clip(-1, 1), truth.clip(-1, 1)
        weak = np.abs(truth) <= .4
        acc, f1 = binary_metrics(truth > 0, pred > 0)
        raw = dict(Mult_acc_2=acc, F1_score=f1,
                   Mult_acc_2_weak=binary_metrics(truth[weak] > 0, pred[weak] > 0)[0],
                   R_squre=float(r2_score(truth, pred)) if len(truth) > 1 else None)
        for k, edges in ((3, [-.1, .1]), (5, [-.7, -.1, .1, .7])):
            # Keep input precision for comparison at the original float32 cutoffs.
            def bins(x):
                return sum((x > cut).astype(int) for cut in edges)
            raw[f"Mult_acc_{k}"] = float(np.mean(bins(pred) == bins(truth)))
    p, y = pred.astype(np.float64), truth.astype(np.float64)
    raw.update(MAE=float(np.abs(p - y).mean()), Corr=correlation(p, y), Acc2=acc, F1=f1)
    result = {k: (float(np.round(v, 4)) if english and v is not None else v)
              for k, v in raw.items()}
    # The original public MAE uses the tensor's incoming precision.
    mae = np.mean(np.abs(pred - truth))
    result["MAE"] = float(round(mae, 4) if english else mae)
    result.update({k + "_unrounded": v for k, v in raw.items()})
    return result
