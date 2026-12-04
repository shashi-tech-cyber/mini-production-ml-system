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
| rule_baseline | val | 0.6135 | 0.9610 | 0.329 | 0.855 | 0.475 | 0.737 | 0.273 | 34.3 | 76.7% |
| rule_baseline | test | 0.6074 | 0.9240 | 0.327 | 0.712 | 0.448 | 0.724 | 0.423 | 27.5 | 63.8% |

Test PR-AUC 95% bootstrap CI: logreg_balanced [0.552, 0.831]; lightgbm [0.631, 0.863]; rule_baseline [0.476, 0.722]

LightGBM test confusion matrix: TP=39 FP=32 FN=13 TN=41043 at threshold 0.03803

Threshold policy: minimum expected cost on VALIDATION, cost_FN=20.0, cost_FP=1.0