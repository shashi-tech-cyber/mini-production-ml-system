"""Turn the JSON/CSV outputs into ready-to-paste Markdown tables for the PDF report.

    python -m src.report_tables      ->  outputs/report_tables.md
"""
import json

import pandas as pd

from . import config as C


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def main():
    out = []
    A, O = C.ARTIFACT_DIR, C.OUTPUT_DIR

    split = _read(A / "split_summary.json")
    if split:
        out.append("### Table 1 - Temporal split\n")
        rows = [[n, f"{split[n]['rows']:,}", split[n]["frauds"], f"{100 * split[n]['fraud_rate']:.3f}%", f"{split[n]['time_start_h']:.1f} - {split[n]['time_end_h']:.1f} h"] for n in ("train", "val", "test")]
        out.append(md(["Split", "Rows", "Frauds", "Fraud rate", "Time window"], rows))
        out.append(f"\nCleaning: {split['cleaning']}\n")

    audit = _read(A / "leakage_audit.json")
    if audit:
        out.append("### Table 2 - Leakage audit\n")
        pf = audit.get("preprocessor_fit", {})
        rows = [
            ["Time ordering train < val < test", audit["time_ordering_ok"]],
            ["Row-id overlap between splits", audit["row_id_overlap"]],
            ["Cross-split duplicate feature vectors removed", audit["cross_split_duplicate_feature_vectors_removed"]],
            ["Time / target / id in model input", audit["forbidden_columns_in_model_input"] or "none"],
            ["Features with single-feature AUC > 0.99", audit["suspiciously_predictive_features_gt_0.99"] or "none"],
            ["Top single-feature AUC (train)", ", ".join(f"{k}={v:.3f}" for k, v in audit["top5_single_feature_auc_on_train"][:3])],
            ["Scaler fitted on train rows only", f"{pf.get('rows_seen_by_scaler')} = {pf.get('train_rows')} -> {pf.get('fitted_on_train_only')}"],
        ]
        out.append(md(["Check", "Result"], rows))

    m = _read(O / "metrics.json")
    if m:
        out.append("\n### Table 3 - Model comparison (threshold chosen on validation; test scored once)\n")
        rows = []
        for name, d in m["models"].items():
            for split_name in ("val", "test"):
                r = d[split_name]
                rows.append([name, split_name, f"{r['pr_auc']:.4f}", f"{r['roc_auc']:.4f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", f"{r['f1_macro']:.3f}", f"{r['recall_at_precision_80']:.3f}", f"{r['alerts_per_10k']:.1f}", f"{r['cost_reduction_pct']:.1f}%"])
        out.append(md(["Model", "Split", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "F1-macro", "Recall@P>=0.8", "Alerts/10k", "Cost saved vs no model"], rows))
        ci = m.get("test_pr_auc_ci95", {})
        out.append("\nTest PR-AUC 95% bootstrap CI: " + "; ".join(f"{k} [{v[0]:.3f}, {v[1]:.3f}]" for k, v in ci.items()))
        t = m["models"]["lightgbm"]["test"]
        out.append(f"\nLightGBM test confusion matrix: TP={t['tp']} FP={t['fp']} FN={t['fn']} TN={t['tn']} at threshold {t['threshold']:.5f}")
        out.append(f"\nThreshold policy: {m['threshold_policy']}")

    b = _read(O / "benchmark_results.json")
    if b:
        out.append("\n### Table 4 - Latency (ms) and throughput\n")
        rows = []
        labels = {"inproc_single_row": "In-process (model only, 1 row)", "api_sequential": "HTTP /predict, sequential", "api_concurrent": "HTTP /predict, concurrent"}
        for k, lab in labels.items():
            if k in b:
                r = b[k]
                extra = f" ({r['concurrency']} threads)" if "concurrency" in r else ""
                rows.append([lab + extra, r["n"], f"{r['p50_ms']:.2f}", f"{r['p95_ms']:.2f}", f"{r['p99_ms']:.2f}", f"{r['max_ms']:.1f}", f"{r.get('throughput_rps', float('nan')):.0f}" if "throughput_rps" in r else "-", r.get("errors", "-")])
        if rows:
            out.append(md(["Path", "Requests", "p50", "p95", "p99", "max", "req/s", "errors"], rows))
        if "batch" in b:
            out.append("\n### Table 5 - Batch throughput\n")
            out.append(md(["Rows", "Median seconds", "Records/s"], [[f"{r['rows']:,}", f"{r['median_seconds']:.3f}", f"{r['records_per_sec']:,.0f}"] for r in b["batch"]]))
        out.append(f"\nEnvironment: {b['environment']}")

    ec = O / "edge_case_results.csv"
    if ec.exists():
        df = pd.read_csv(ec).fillna("")
        out.append("\n### Table 6 - Edge cases\n")
        out.append(md(["Case", "Expected", "Got", "Path", "p(fraud)", "Imputed", "Rejection reason"], [[r.case, r.expected_http, r.http, r.scoring_path, r.fraud_probability, r.n_imputed, r.reject_reason] for r in df.itertuples()]))

    d = _read(O / "drift_report.json")
    if d:
        out.append("\n### Table 7 - Drift simulation\n")
        rows = [
            [
                k, v["action"], v["n_alert"], v["n_warn"], f"{v['score_psi']:.3f}",
                ", ".join(f"{t['feature']} ({t['psi']:.2f}, {t['psi_delta']:+.2f})" for t in v["top_features"]),
                ", ".join(f"{t['feature']} ({t['missing_rate']:.0%})" for t in v.get("null_rate_increase", [])) or "-",
            ]
            for k, v in d.items()
        ]
        out.append(md(["Scenario", "Action", "#ALERT", "#WARN", "Score PSI", "Top features: PSI (change vs clean batch)", "Null-rate increase"], rows))
        out.append("\nThe first row is the clean held-out test split: it shows the *natural* drift of this dataset (feature PSI is high for several PCA components while the score PSI stays near 0). Other rows are ranked by PSI increase over that baseline.")

    path = O / "report_tables.md"
    O.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
