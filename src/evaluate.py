"""Phase 2: final evaluation on validation + test, plots and metrics.json.

Run:  python -m src.evaluate
The test split is scored exactly once here, with the threshold frozen from validation.
"""
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from . import config as C
from .metrics import bootstrap_ci, cost_threshold_curve, evaluate_scores

log = logging.getLogger("evaluate")
NO_ALERT = 1.1  # threshold above any probability => "flag nothing"


def _load():
    d = C.ARTIFACT_DIR
    return (
        json.loads((d / "metadata.json").read_text()),
        joblib.load(d / "preprocessor.joblib"),
        joblib.load(d / "model_lgbm.joblib"),
        joblib.load(d / "baseline_logreg.joblib"),
        joblib.load(d / "baseline_dummy.joblib"),
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, pre, lgbm, logreg, dummy = _load()
    models = {
        "dummy_prior": (dummy, NO_ALERT),
        "logreg_balanced": (logreg, meta["baseline_threshold"]),
        "lightgbm": (lgbm, meta["threshold"]),
    }

    rule_path = C.ARTIFACT_DIR / "baseline_rule.json"
    rule = json.loads(rule_path.read_text()) if rule_path.exists() else None

    data, scores = {}, {}
    for split in ("val", "test"):
        df = pd.read_csv(C.PROC_DIR / f"{split}.csv")
        X = pre.transform(df[C.RAW_INPUT_COLS])
        data[split] = df[C.TARGET].to_numpy()
        scores[split] = {n: m.predict_proba(X)[:, 1] for n, (m, _) in models.items()}
        if rule:  # the rule works on the raw feature, not the preprocessed matrix
            scores[split]["rule_baseline"] = rule["sign"] * df[rule["feature"]].to_numpy(float)

    results = {"models": {}, "threshold_policy": meta["threshold_policy"], "artifact_version": meta["artifact_version"]}
    for name, (_, thr) in models.items():
        results["models"][name] = {s: evaluate_scores(data[s], scores[s][name], thr) for s in ("val", "test")}
    ci_names = ["logreg_balanced", "lightgbm"]
    if rule:
        results["models"]["rule_baseline"] = {s: evaluate_scores(data[s], scores[s]["rule_baseline"], rule["threshold_on_score"]) for s in ("val", "test")}
        results["rule_baseline"] = {"rule_text": rule["rule_text"], "feature": rule["feature"], "train_single_feature_auc": rule["train_single_feature_auc"]}
        ci_names.append("rule_baseline")
    results["test_pr_auc_ci95"] = {n: bootstrap_ci(data["test"], scores["test"][n]) for n in ci_names}
    (C.OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    plot_names = list(models) + (["rule_baseline"] if rule else [])
    for name in plot_names:
        t = results["models"][name]["test"]
        log.info("TEST %-16s PR-AUC=%.4f ROC-AUC=%.4f P=%.3f R=%.3f F1=%.3f F1-macro=%.3f cost-reduction=%.1f%%", name, t["pr_auc"], t["roc_auc"], t["precision"], t["recall"], t["f1"], t["f1_macro"], t["cost_reduction_pct"])
    log.info("LightGBM test PR-AUC 95%% CI: %s", results["test_pr_auc_ci95"]["lightgbm"])

    # ---------------------------------------------------------------- plots ---
    y_te = data["test"]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name in plot_names:
        pr, rc, _ = precision_recall_curve(y_te, scores["test"][name])
        ax.plot(rc, pr, label=f"{name} (AP={results['models'][name]['test']['pr_auc']:.3f})")
    ax.axhline(y_te.mean(), ls=":", c="grey", label=f"prevalence={y_te.mean():.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test, temporal hold-out)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.OUTPUT_DIR / "pr_curves_test.png", dpi=160); plt.close(fig)

    t = results["models"]["lightgbm"]["test"]
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"], title=f"LightGBM confusion (test, thr={meta['threshold']:.4f})")
    fig.tight_layout(); fig.savefig(C.OUTPUT_DIR / "confusion_matrix_test.png", dpi=160); plt.close(fig)

    thr_c, cost_c = cost_threshold_curve(data["val"], scores["val"]["lightgbm"])
    thr_l, cost_l = cost_threshold_curve(data["val"], scores["val"]["logreg_balanced"])
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.plot(thr_c, cost_c, label="LightGBM")
    ax.plot(thr_l, cost_l, label="LogReg")
    ax.axvline(meta["threshold"], ls="--", c="k", lw=0.8, label="chosen thr (LightGBM)")
    finite = np.concatenate([cost_c[np.isfinite(cost_c)], cost_l[np.isfinite(cost_l)]])
    ax.set(xscale="log", ylim=(0, float(np.percentile(finite, 90))), xlabel="threshold (log)", ylabel=f"expected cost (FN={C.COST_FN:g}, FP={C.COST_FP:g})", title="Threshold selection on VALIDATION")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.OUTPUT_DIR / "threshold_cost_val.png", dpi=160); plt.close(fig)

    top = meta["feature_importance_gain_top10"][::-1]
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.barh([k for k, _ in top], [v for _, v in top])
    ax.set(title="LightGBM feature importance (gain, top 10)")
    fig.tight_layout(); fig.savefig(C.OUTPUT_DIR / "feature_importance.png", dpi=160); plt.close(fig)

    s = scores["test"]["lightgbm"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(s[y_te == 0], bins=bins, alpha=0.6, label="legit", log=True)
    ax.hist(s[y_te == 1], bins=bins, alpha=0.6, label="fraud", log=True)
    ax.axvline(meta["threshold"], ls="--", c="k", lw=0.8)
    ax.set(xlabel="fraud score", ylabel="count (log)", title="Score distribution (test)")
    ax.legend()
    fig.tight_layout(); fig.savefig(C.OUTPUT_DIR / "score_distribution_test.png", dpi=160); plt.close(fig)
    log.info("Wrote outputs/metrics.json and 5 PNG plots")


if __name__ == "__main__":
    main()
