"""Rule baseline: one raw feature and one cutoff, no machine learning.

The feature and its direction come from the TRAIN split only (strongest
single-feature AUC); the cutoff is the minimum-expected-cost threshold on the
VALIDATION split, exactly as for the models. The TEST split is not touched here.

Run on its own (does NOT retrain the models or change any existing artifact):
    python -m src.rule_baseline
Writes artifacts/baseline_rule.json. Then run:  python -m src.evaluate
"""
import json
import logging

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .metrics import pick_threshold

log = logging.getLogger("rule_baseline")


def fit_rule(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    y_tr = train[C.TARGET].to_numpy()
    y_va = val[C.TARGET].to_numpy()

    feature, sign, best_auc = None, 1, 0.5
    for col in C.RAW_INPUT_COLS:
        a = roc_auc_score(y_tr, train[col].to_numpy(float))
        if max(a, 1.0 - a) > best_auc:
            feature, sign, best_auc = col, (1 if a >= 0.5 else -1), max(a, 1.0 - a)

    score_va = sign * val[feature].to_numpy(float)
    thr, cost = pick_threshold(y_va, score_va)
    cutoff = sign * thr  # flag when feature >= cutoff (sign +1) or <= cutoff (sign -1)
    return {
        "feature": feature,
        "sign": sign,
        "score_definition": f"score = {sign:+d} * {feature}",
        "threshold_on_score": thr,
        "rule_text": f"flag as fraud if {feature} {'>=' if sign == 1 else '<='} {cutoff:.4f}",
        "train_single_feature_auc": best_auc,
        "val_pr_auc": float(average_precision_score(y_va, score_va)),
        "val_expected_cost": cost,
    }


def save_rule(rule: dict) -> None:
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (C.ARTIFACT_DIR / "baseline_rule.json").write_text(json.dumps(rule, indent=2))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train = pd.read_csv(C.PROC_DIR / "train.csv")
    val = pd.read_csv(C.PROC_DIR / "val.csv")
    rule = fit_rule(train, val)
    save_rule(rule)
    log.info("Rule baseline: %s", rule["rule_text"])
    log.info("train single-feature AUC=%.3f | val PR-AUC=%.4f | val expected cost=%.1f", rule["train_single_feature_auc"], rule["val_pr_auc"], rule["val_expected_cost"])
    log.info("Saved artifacts/baseline_rule.json - now run: python -m src.evaluate")


if __name__ == "__main__":
    main()
