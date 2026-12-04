"""Phase 2: baselines + LightGBM, imbalance handling, threshold selection, artifact export.

Run:  python -m src.train [--trials 12]

Data discipline
  * preprocessor fitted on TRAIN only
  * hyper-parameters, early stopping and the decision threshold use VALIDATION only
  * the TEST split is never touched here (see evaluate.py)
"""
import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from . import config as C
from .features import build_preprocessor
from .metrics import pick_threshold
from .monitor import build_reference
from .rule_baseline import fit_rule, save_rule

log = logging.getLogger("train")


def _fit_lgbm(params, metric, Xtr, ytr, Xva, yva):
    clf = lgb.LGBMClassifier(metric=metric, **params)
    clf.fit(
        Xtr, ytr,
        eval_set=[(Xva, yva)],
        callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)],
    )
    return clf


def _sample_params(rng, spw):
    return dict(
        n_estimators=2000,
        learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
        num_leaves=int(rng.choice([15, 31, 63])),
        min_child_samples=int(rng.choice([10, 20, 50])),
        subsample=float(rng.choice([0.7, 0.85, 1.0])),
        subsample_freq=1,
        colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
        reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 10.0])),
        # class-weighted loss instead of oversampling: 1 (none), sqrt, or full ratio
        scale_pos_weight=float(rng.choice([1.0, np.sqrt(spw), spw])),
        random_state=C.SEED,
        n_jobs=-1,
        verbose=-1,
    )


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12, help="random-search trials for LightGBM")
    args = ap.parse_args(argv)

    t_start = time.time()
    train = pd.read_csv(C.PROC_DIR / "train.csv")
    val = pd.read_csv(C.PROC_DIR / "val.csv")
    X_tr, y_tr = train[C.RAW_INPUT_COLS], train[C.TARGET].to_numpy()
    X_va, y_va = val[C.RAW_INPUT_COLS], val[C.TARGET].to_numpy()

    # ---- preprocessing: fit on TRAIN only, transform everything else --------
    pre = build_preprocessor().fit(X_tr)
    Xtr, Xva = pre.transform(X_tr), pre.transform(X_va)

    prior = float(y_tr.mean())
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    log.info("train rows=%d frauds=%d prior=%.5f neg/pos=%.1f", len(y_tr), y_tr.sum(), prior, spw)

    # ---- baselines ----------------------------------------------------------
    dummy = DummyClassifier(strategy="prior").fit(Xtr, y_tr)
    logreg = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=C.SEED).fit(Xtr, y_tr)
    p_lr = logreg.predict_proba(Xva)[:, 1]
    log.info("Baseline LogReg (balanced) val PR-AUC = %.4f (dummy = prevalence %.4f)", average_precision_score(y_va, p_lr), y_va.mean())

    # ---- LightGBM random search (validation PR-AUC) -----------------------
    rng = np.random.RandomState(C.SEED)
    metric = "average_precision"
    trials, best = [], None
    for i in range(args.trials):
        params = _sample_params(rng, spw)
        try:
            clf = _fit_lgbm(params, metric, Xtr, y_tr, Xva, y_va)
        except lgb.basic.LightGBMError:
            log.warning("metric 'average_precision' unsupported by this LightGBM build; falling back to 'auc'")
            metric = "auc"
            clf = _fit_lgbm(params, metric, Xtr, y_tr, Xva, y_va)
        ap_val = float(average_precision_score(y_va, clf.predict_proba(Xva)[:, 1]))
        trials.append({"trial": i, "val_pr_auc": ap_val, "best_iteration": int(clf.best_iteration_), "params": {k: v for k, v in params.items() if k not in ("n_jobs", "verbose")}})
        log.info("trial %2d/%d  val PR-AUC=%.4f  iters=%d  leaves=%d lr=%.2f spw=%.1f", i + 1, args.trials, ap_val, clf.best_iteration_, params["num_leaves"], params["learning_rate"], params["scale_pos_weight"])
        if best is None or ap_val > best["ap"]:
            best = {"ap": ap_val, "clf": clf, "params": params}

    model = best["clf"]
    p_va = model.predict_proba(Xva)[:, 1]

    # ---- decision thresholds from VALIDATION only --------------------------
    thr, cost = pick_threshold(y_va, p_va)
    thr_lr, cost_lr = pick_threshold(y_va, p_lr)
    log.info("LightGBM: val PR-AUC=%.4f threshold=%.5f expected cost=%.1f | LogReg: threshold=%.5f cost=%.1f", best["ap"], thr, cost, thr_lr, cost_lr)

    # ---- rule baseline (feature from TRAIN, cutoff from VALIDATION; see src/rule_baseline.py)
    rule = fit_rule(train, val)
    save_rule(rule)
    log.info("Rule baseline: %s (val PR-AUC %.4f, val cost %.1f)", rule["rule_text"], rule["val_pr_auc"], rule["val_expected_cost"])

    # ---- importance (gain), for the report ---------------------------------
    gain = model.booster_.feature_importance(importance_type="gain")
    importance = sorted(zip(C.MODEL_FEATURES, gain.tolist()), key=lambda kv: -kv[1])

    # ---- serialise decoupled artifacts -------------------------------------
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, C.ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(model, C.ARTIFACT_DIR / "model_lgbm.joblib")
    joblib.dump(logreg, C.ARTIFACT_DIR / "baseline_logreg.joblib")
    joblib.dump(dummy, C.ARTIFACT_DIR / "baseline_dummy.joblib")

    meta = {
        "artifact_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "model": "LightGBM",
        "metric_used_for_early_stopping": metric,
        "threshold": thr,
        "baseline_threshold": thr_lr,
        "threshold_policy": f"minimum expected cost on VALIDATION, cost_FN={C.COST_FN}, cost_FP={C.COST_FP}",
        "train_prior": prior,
        "neg_pos_ratio": spw,
        "best_params": {k: v for k, v in best["params"].items() if k not in ("n_jobs", "verbose")},
        "best_iteration": int(model.best_iteration_),
        "val_pr_auc": best["ap"],
        "raw_input_cols": C.RAW_INPUT_COLS,
        "model_features": C.MODEL_FEATURES,
        "max_missing_features": C.MAX_MISSING_FEATURES,
        "feature_importance_gain_top10": importance[:10],
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "seed": C.SEED,
        "python": platform.python_version(),
        "libs": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (C.ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    (C.ARTIFACT_DIR / "tuning_log.json").write_text(json.dumps(trials, indent=2))

    # ---- monitoring reference (training distribution + validation scores) ---
    build_reference(train, p_va)

    # ---- record the leakage evidence ---------------------------------------
    audit_path = C.ARTIFACT_DIR / "leakage_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    seen = int(pre.named_steps["scale"].n_samples_seen_)
    audit["preprocessor_fit"] = {
        "rows_seen_by_scaler": seen,
        "train_rows": int(len(train)),
        "fitted_on_train_only": seen == len(train),
        "validation_used_for": ["early stopping", "hyper-parameter selection", "decision threshold"],
        "test_used_for": "one final evaluation (src/evaluate.py) - never for fitting or tuning",
    }
    audit_path.write_text(json.dumps(audit, indent=2))
    assert audit["preprocessor_fit"]["fitted_on_train_only"], "preprocessor saw non-train rows!"

    log.info("Saved artifacts to %s in %.1fs", C.ARTIFACT_DIR, time.time() - t_start)


if __name__ == "__main__":
    main()
