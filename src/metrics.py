"""Metric helpers shared by training and evaluation."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config as C


def cost_threshold_curve(y, p, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    """Expected cost at every candidate threshold (flag if p >= threshold)."""
    y = np.asarray(y).astype(int)
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    n_pos = int(y.sum())
    tp = rec * n_pos
    fn = n_pos - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        fp = np.where(prec > 0, tp * (1.0 - prec) / prec, np.inf)
    return thr, cost_fn * fn + cost_fp * fp


def pick_threshold(y, p, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    """Threshold with the lowest expected cost. Call on VALIDATION data only."""
    thr, cost = cost_threshold_curve(y, p, cost_fn, cost_fp)
    i = int(np.argmin(cost))
    return float(thr[i]), float(cost[i])


def _recall_at_precision(prec, rec, target):
    mask = prec >= target
    return float(rec[mask].max()) if mask.any() else 0.0


def evaluate_scores(y, p, threshold):
    """Threshold-free and thresholded metrics as plain Python numbers."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec_c, rec_c, _ = precision_recall_curve(y, p)
    cost = C.COST_FN * fn + C.COST_FP * fp
    cost_no_model = C.COST_FN * (tp + fn)
    out = {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "threshold": float(threshold),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "alerts_per_10k": 10000.0 * pred.mean(),
        "recall_at_precision_80": _recall_at_precision(prec_c, rec_c, 0.80),
        "recall_at_precision_90": _recall_at_precision(prec_c, rec_c, 0.90),
        "expected_cost": cost,
        "cost_no_model": cost_no_model,
        "cost_reduction_pct": 100.0 * (1.0 - cost / cost_no_model) if cost_no_model > 0 else 0.0,
    }
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in out.items()}


def bootstrap_ci(y, p, metric=average_precision_score, n_boot=300, seed=C.SEED):
    """95 % percentile bootstrap CI (the test set only has ~70 frauds, so CIs matter)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n_boot):
        s = rng.choice(idx, size=len(idx), replace=True)
        if y[s].sum() == 0:
            continue
        vals.append(metric(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
