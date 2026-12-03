"""Central configuration: paths, column names and operating constants.

Everything that more than one module needs lives here so that training,
serving and monitoring can never disagree about the data contract.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
LOG_DIR = ROOT / "logs"
SAMPLE_DIR = ROOT / "samples"

# ---------------------------------------------------------------- dataset ---
RAW_CSV = RAW_DIR / "creditcard.csv"
# Public mirror of the ULB / Kaggle "Credit Card Fraud Detection" file (no login needed).
DATA_URLS = ["https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"]
OPENML_ID = 1597  # same dataset on OpenML, used as a fallback

SEED = 42
TARGET = "Class"
TIME_COL = "Time"  # seconds since the first transaction; used ONLY for ordering / splitting
ID_COL = "row_id"
V_COLS = [f"V{i}" for i in range(1, 29)]  # anonymised PCA components

# Data contract of the inference interface (what a caller must send).
RAW_INPUT_COLS = V_COLS + ["Amount", "hour_of_day"]
# Columns the model actually sees after FeatureBuilder.
MODEL_FEATURES = V_COLS + ["log_amount", "hour_sin", "hour_cos"]

# ------------------------------------------------------------------ split ---
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15  # test = remaining 15 %
MIN_POS_PER_SPLIT = 30  # refuse to continue if a split has too few frauds to evaluate

# ------------------------------------------------- business cost (assumed) ---
# A missed fraud is assumed to cost 20x a false alarm (manual review).
# Change these two numbers if you want a different operating point; the
# decision threshold is derived from them on the VALIDATION split only.
COST_FN = 20.0
COST_FP = 1.0

# ------------------------------------------------------------ serving rules ---
MAX_MISSING_FEATURES = 5  # more than this many null V-features -> request rejected
AMOUNT_MAX = 1e9  # larger amounts are treated as malformed input

# ------------------------------------------------------------ monitoring ---
N_BINS = 10
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_WARN = 0.10
KS_ALERT = 0.20
MISSING_WARN = 0.02  # absolute increase in null-rate vs. training
MISSING_ALERT = 0.10
