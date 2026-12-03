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
| Baselines | Dummy (prior) and class-balanced logistic regression |
| Failure policy | LightGBM → logistic regression → training prior (never raises an alert); `degraded=true` in every fallback response |

## Limitations
Features V1–V28 are anonymised PCA components, so business-level explainability is limited; `hour_of_day` is relative to the start of the two-day capture window; the cost ratio (20:1) is an assumption; the Dockerfile is provided but optional.
