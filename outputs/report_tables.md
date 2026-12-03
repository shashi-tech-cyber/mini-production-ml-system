### Table 1 - Temporal split

| Split | Rows | Frauds | Fraud rate | Time window |
|---|---|---|---|---|
| train | 198,609 | 366 | 0.184% | 0.0 - 36.9 h |
| val | 41,735 | 55 | 0.132% | 36.9 - 42.0 h |
| test | 41,127 | 52 | 0.126% | 42.0 - 48.0 h |

Cleaning: {'rows_raw': 284807, 'null_cells_raw': 0, 'exact_duplicates_dropped': 1081, 'rows_clean': 283726}

### Table 2 - Leakage audit

| Check | Result |
|---|---|
| Time ordering train < val < test | True |
| Row-id overlap between splits | {'train&val': 0, 'train&test': 0, 'val&test': 0} |
| Cross-split duplicate feature vectors removed | {'val_rows_removed': 825, 'test_rows_removed': 1430} |
| Time / target / id in model input | none |
| Features with single-feature AUC > 0.99 | none |
| Top single-feature AUC (train) | V14=0.949, V12=0.940, V4=0.937 |
| Scaler fitted on train rows only | 198609 = 198609 -> True |

### Table 3 - Model comparison (threshold chosen on validation; test scored once)

| Model | Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | F1-macro | Recall@P>=0.8 | Alerts/10k | Cost saved vs no model |
|---|---|---|---|---|---|---|---|---|---|---|
| dummy_prior | val | 0.0013 | 0.5000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.0 | 0.0% |
| dummy_prior | test | 0.0013 | 0.5000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.0 | 0.0% |
| logreg_balanced | val | 0.8067 | 0.9811 | 0.462 | 0.873 | 0.604 | 0.802 | 0.709 | 24.9 | 82.2% |
| logreg_balanced | test | 0.6923 | 0.9763 | 0.470 | 0.750 | 0.578 | 0.789 | 0.673 | 20.2 | 70.8% |
| lightgbm | val | 0.8597 | 0.9850 | 0.686 | 0.873 | 0.768 | 0.884 | 0.818 | 16.8 | 85.3% |
| lightgbm | test | 0.7628 | 0.9760 | 0.549 | 0.750 | 0.634 | 0.817 | 0.731 | 17.3 | 71.9% |

Test PR-AUC 95% bootstrap CI: logreg_balanced [0.552, 0.831]; lightgbm [0.631, 0.863]

LightGBM test confusion matrix: TP=39 FP=32 FN=13 TN=41043 at threshold 0.03803

Threshold policy: minimum expected cost on VALIDATION, cost_FN=20.0, cost_FP=1.0

### Table 4 - Latency (ms) and throughput

| Path | Requests | p50 | p95 | p99 | max | req/s | errors |
|---|---|---|---|---|---|---|---|
| In-process (model only, 1 row) | 1000 | 1.93 | 2.28 | 2.55 | 4.0 | - | - |
| HTTP /predict, sequential | 1000 | 8.47 | 11.46 | 13.26 | 20.1 | 115 | 0 |
| HTTP /predict, concurrent (8 threads) | 1000 | 74.69 | 155.49 | 185.19 | 211.8 | 94 | 0 |

### Table 5 - Batch throughput

| Rows | Median seconds | Records/s |
|---|---|---|
| 1,000 | 0.018 | 57,076 |
| 10,000 | 0.124 | 80,362 |
| 100,000 | 1.235 | 80,997 |
| 500,000 | 8.434 | 59,287 |

Environment: {'python': '3.11.9', 'platform': 'Windows-10-10.0.26300-SP0', 'cpu_count': 8, 'processor': 'Intel64 Family 6 Model 142 Stepping 12, GenuineIntel'}

### Table 6 - Edge cases

| Case | Expected | Got | Path | p(fraud) | Imputed | Rejection reason |
|---|---|---|---|---|---|---|
| valid request | 200 | 200 | primary | 0.99981 | 0.0 |  |
| 1 feature null (imputed) | 200 | 200 | primary | 0.99985 | 1.0 |  |
| 5 features null (at limit) | 200 | 200 | primary | 0.99835 | 5.0 |  |
| 6 features null (over limit) | 422 | 422 |  |  |  | [{'loc': ['body'], 'msg': 'Value error, 6 of 28 V-features are null; at most 5 allowed', ' |
| extreme outlier V14=+1e6 (clipped) | 200 | 200 | primary | 0.05618 | 0.0 |  |
| extreme outlier V14=-1e6 (clipped) | 200 | 200 | primary | 0.99981 | 0.0 |  |
| huge but valid amount 5e8 | 200 | 200 | primary | 0.99993 | 0.0 |  |
| amount 1e12 (above bound) | 422 | 422 |  |  |  | [{'loc': ['body', 'amount'], 'msg': 'Input should be less than or equal to 1000000000', 't |
| negative amount | 422 | 422 |  |  |  | [{'loc': ['body', 'amount'], 'msg': 'Input should be greater than or equal to 0', 'type':  |
| hour_of_day = 24 | 422 | 422 |  |  |  | [{'loc': ['body', 'hour_of_day'], 'msg': 'Input should be less than or equal to 23', 'type |
| hour_of_day = 'noon' (wrong type) | 422 | 422 |  |  |  | [{'loc': ['body', 'hour_of_day'], 'msg': 'Input should be a valid integer, unable to parse |
| amount as numeric string '12.5' (coerced) | 200 | 200 | primary | 0.99986 | 0.0 |  |
| amount missing | 422 | 422 |  |  |  | [{'loc': ['body', 'amount'], 'msg': 'Field required', 'type': 'missing'}] |
| transaction_id missing | 422 | 422 |  |  |  | [{'loc': ['body', 'transaction_id'], 'msg': 'Field required', 'type': 'missing'}] |
| unknown extra field | 422 | 422 |  |  |  | [{'loc': ['body', 'foo'], 'msg': 'Extra inputs are not permitted', 'type': 'extra_forbidde |
| NaN literal in V1 | 422 | 422 |  |  |  | [{'loc': ['body'], 'msg': 'Value error, V1 must be finite (NaN/inf not allowed)', 'type':  |
| malformed JSON | 422 | 422 |  |  |  | [{'loc': ['body', '24'], 'msg': 'JSON decode error', 'type': 'json_invalid'}] |
| empty body | 422 | 422 |  |  |  | [{'loc': ['body'], 'msg': 'Field required', 'type': 'missing'}] |
| primary model fails -> baseline | 200 | 200 | fallback_baseline | 1.0 | 0.0 |  |
| all models fail -> prior | 200 | 200 | fallback_prior | 0.00184 | 0.0 |  |

### Table 7 - Drift simulation

| Scenario | Action | #ALERT | #WARN | Score PSI | Top features: PSI (change vs clean batch) | Null-rate increase |
|---|---|---|---|---|---|---|
| no_injected_shift (held-out test) | INVESTIGATE | 6 | 12 | 0.010 | hour_of_day (5.45, +5.45), V1 (0.96, +0.96), V3 (0.71, +0.71) | - |
| amount_x3 (inflation / new merchant mix) | INVESTIGATE | 7 | 12 | 0.013 | Amount (0.31, +0.29), V1 (0.96, +0.00), V2 (0.03, +0.00) | - |
| V14,V17 shifted -2 std (upstream feature change) | TRIGGER_RETRAIN | 9 | 12 | 0.730 | V14 (4.80, +4.73), V17 (3.41, +3.37), V1 (0.96, +0.00) | - |
| V3 40% null (broken upstream join) | INVESTIGATE | 6 | 12 | 0.013 | V1 (0.96, +0.00), V2 (0.03, +0.00), Amount (0.01, +0.00) | V3 (40%) |
| hour_of_day shifted +12h (timezone bug) | TRIGGER_RETRAIN | 7 | 12 | 0.405 | V1 (0.96, +0.00), V2 (0.03, +0.00), Amount (0.01, +0.00) | - |

The first row is the clean held-out test split: it shows the *natural* drift of this dataset (feature PSI is high for several PCA components while the score PSI stays near 0). Other rows are ranked by PSI increase over that baseline.