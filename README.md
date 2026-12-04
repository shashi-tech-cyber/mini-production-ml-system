# Mini Production ML System — Credit-Card Fraud Detection

End-to-end system for the *ML Model Engineering* graded assignment (Option B: financial transaction fraud).
It covers leak-free temporal splitting, imbalance-aware modelling with baselines, an online REST path
(FastAPI) and a batch CLI path, latency/throughput profiling, edge-case testing and a drift-monitoring blueprint with a working PSI/KS implementation.

- **Dataset:** ULB/Kaggle *Credit Card Fraud Detection* (`creditcard.csv`, 284,807 transactions, 492 frauds = 0.17 %).
- **Objective:** score each transaction with P(fraud) in near real time and flag those above a cost-optimal threshold.
- **Serving paradigm:** online (`/predict`) as the primary path, batch CLI for back-fill / nightly re-scoring.

## Repository layout

```
README.md  requirements.txt  pytest.ini  Dockerfile (optional)
data/raw/creditcard.csv        # place the dataset here (auto-downloaded if missing)
data/processed/                # train/val/test CSVs written by data_pipeline
artifacts/                     # preprocessor.joblib, model_lgbm.joblib, baseline_*.joblib, metadata.json,
                               # reference_stats.json, leakage_audit.json, split_summary.json
src/   config.py  data_pipeline.py  features.py  train.py  evaluate.py  metrics.py  monitor.py
       report_tables.py  make_diagrams.py
serving/ app.py  schemas.py  inference.py  predict_batch.py  benchmark.py  edge_cases.py  make_sample.py
tests/   unit + integration tests          outputs/  metrics, plots, benchmark and drift results
```

## Setup (Windows PowerShell; Python 3.10–3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproduce everything

```powershell
python -m src.data_pipeline          # clean, temporal split, leakage audit
python -m src.train                  # baselines + LightGBM search, threshold, artifacts   (~3-10 min)
python -m src.evaluate               # metrics.json + plots (test split scored once)
python -m serving.make_sample        # demo inputs in samples/
pytest                               # unit + integration tests
```

### Online path

```powershell
uvicorn serving.app:app --host 127.0.0.1 --port 8000 --no-access-log
# in a second terminal  (use curl.exe, not the PowerShell alias "curl")
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@samples/sample_request.json"
curl.exe http://127.0.0.1:8000/stats
```

Response: `fraud_probability`, `is_fraud`, `threshold`, `scoring_path` (`primary` | `fallback_baseline` | `fallback_prior`),
`degraded`, `n_imputed`, `artifact_version`, `latency_ms`. Malformed payloads get HTTP 422 with a field-level reason.

### Batch path

```powershell
python -m serving.predict_batch --input samples/new_transactions.csv --output outputs/scored.csv
```
Output keeps the `transaction_id` of every input row; invalid rows are written back with `status=rejected` and a `reject_reason`.

### Profiling, robustness, drift

```powershell
python -m serving.benchmark --mode all           # start the API first for the HTTP numbers
python -m serving.edge_cases                     # 20-case robustness matrix
python -m src.monitor --demo                     # simulated drift scenarios -> PSI/KS/alerts
python -m src.report_tables                      # Markdown tables for the report
python -m src.make_diagrams                      # architecture figures in docs/
```

## Design decisions (short)

| Topic | Decision |
|---|---|
| Split | Strict time cutoff 70/15/15 on `Time`; no shuffling; cross-split duplicate feature vectors removed |
| Leakage | `Time`/`Class`/`row_id` never reach the model; imputer, range clipper and scaler fitted on train only; threshold and early stopping use validation only; test scored once |
| Imbalance | Class-weighted loss (`scale_pos_weight` searched over 1, √ratio, ratio) + cost-based threshold; no oversampling |
| Metrics | PR-AUC (primary), recall at fixed precision, F1/F1-macro at the operating point, expected cost; ROC-AUC reported as secondary only |
| Baselines | Dummy (prior), a one-feature rule (`python -m src.rule_baseline`: strongest train feature V14, cutoff from validation) and class-balanced logistic regression |
| Failure policy | LightGBM → logistic regression → training prior (never raises an alert); `degraded=true` in every fallback response |

## Monitoring blueprint (Phase 4)

| Signal | Metric | Warn | Alert / action |
|---|---|---|---|
| Feature drift | PSI per feature vs the training reference (10 deciles), implemented in `src/monitor.py` | PSI ≥ 0.10 | PSI ≥ 0.25 → investigate |
| Feature drift | KS statistic D (only counted when p < 0.01) | D ≥ 0.10 | D ≥ 0.20 → investigate |
| Data quality | null-rate increase vs training | +2 pp | +10 pp |
| Score drift | PSI of the fraud score vs validation-period scores | PSI ≥ 0.10 | PSI ≥ 0.25 → **retrain review** |
| Outcome | alert rate; PR-AUC and recall on labelled data once chargebacks mature (30–90 days) | alert rate ±30% | rolling PR-AUC down 20% relative → retrain |
| System | p50/p95/p99 latency, error rate, fallback rate, 422 rate (`/stats`, `logs/api.log`) | p95 > 2× benchmark | 5xx > 1% or fallback rate > 0.5% → page on-call |

**Retrain trigger (operational policy).** Score PSI ≥ 0.25 must hold on **2 consecutive daily windows of at least 1,000 transactions** before a retrain review is opened, so one noisy or tiny batch cannot trigger it. Feature drift alone only opens an investigation, because in this dataset the anonymised components drift naturally over the day while the score distribution stays stable (clean test split: score PSI 0.010 with 6 feature alerts). The demo (`python -m src.monitor --demo`) evaluates a single batch; the two-window rule is a scheduling policy that is not enforced in code.

## Results

All numbers come from outputs in `outputs/` and `artifacts/`

**Split (time-ordered, duplicates removed).** Train 198,609 rows / 366 frauds; validation 41,735 / 55; test 41,127 / 52.

**Model comparison (decision threshold chosen on validation; test scored once).**

| Model | Split | PR-AUC | Precision | Recall | F1 | F1-macro | Alerts / 10k |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | test | 0.0013 | 0.000 | 0.000 | 0.000 | 0.500 | 0.0 |
| Rule: V14 ≤ −3.4152 | test | 0.607 | 0.327 | 0.712 | 0.448 | 0.724 | 27.5 |
| Logistic regression (balanced) | test | 0.692 | 0.470 | 0.750 | 0.578 | 0.789 | 20.2 |
| LightGBM (class-weighted) | test | **0.763** | 0.549 | 0.750 | 0.634 | 0.817 | 17.3 |

LightGBM test PR-AUC 95% bootstrap CI [0.631, 0.863] vs [0.552, 0.831] for logistic regression: the intervals overlap, so the gap is not statistically significant with 52 test frauds. LightGBM confusion matrix on test: TP 39, FP 32, FN 13, TN 41,043 (threshold 0.0388).

**Latency (1,000 requests, milliseconds; 8-core Windows laptop, client and server on the same machine).**

| Path | p50 | p95 | p99 | max | req/s |
|---|---|---|---|---|---|
| In-process, model only (1 row) | 1.93 | 2.28 | 2.55 | 4.0 | n/a |
| HTTP `/predict`, sequential | 8.47 | 11.46 | 13.26 | 20.1 | 115 |
| HTTP `/predict`, 8 concurrent clients | 74.69 | 155.49 | 185.19 | 211.8 | 94 |

Batch throughput: about 80,000 records/s at 100,000 rows (about 59,000 at 500,000 rows). Latency varies by up to roughly 50% between runs on a shared laptop.

**Robustness.** 20/20 edge cases behave as designed (`python -m serving.edge_cases`): up to 5 null features are imputed, malformed or impossible payloads return HTTP 422, extreme outliers are clipped to the training range and still give a finite score, and forced model failures degrade to the baseline and then to the prior.

**Drift demo.** The clean held-out split gives `INVESTIGATE` (score PSI 0.010); injected V14/V17 and hour shifts give `TRIGGER_RETRAIN` (score PSI 0.730 and 0.405); amount ×3 and 40% nulls in V3 give `INVESTIGATE`.

**Tests.** `pytest` → 30 passed.

## Limitations

- **Few positives.** The test split has only 52 frauds (validation 55), so metrics are noisy and the confidence intervals are wide. The LightGBM-versus-logistic-regression difference is not statistically significant.
- **Short window.** The dataset covers only two days, so seasonality and long-run drift cannot be assessed. Fraud prevalence falls across the window (0.184% train, 0.126% test), and the test window covers a different part of the day than most of train.
- **Uncalibrated scores.** Class weighting shifts the predicted probabilities, so scores are good for ranking and for the thresholded decision but are not calibrated probabilities. Platt or isotonic calibration is a next step.
- **Threshold not guaranteed.** The decision threshold is tuned on one validation period with an assumed 20:1 cost ratio. It carries no guarantee on future data and must be re-derived when the model is retrained.
- **Anonymised features.** V1–V28 are PCA components, so business-level explanations are limited, and `hour_of_day` is relative to the start of the capture window rather than wall-clock time.
- **Removed duplicates.** 825 validation rows and 1,430 test rows (3.4%) whose feature vector also appears in an earlier split were removed to prevent leakage (none were frauds), so the test set contains no repeated legitimate transactions.
- **Environment.** Latency was measured on a single shared laptop; the Dockerfile is provided but optional and untested.
