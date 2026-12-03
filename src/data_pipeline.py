"""Phase 1: ingestion, cleaning, leak-free temporal split and leakage audit.

Run:  python -m src.data_pipeline
Writes data/processed/{train,val,test}.csv, artifacts/split_summary.json and
artifacts/leakage_audit.json.
"""
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C

log = logging.getLogger("data_pipeline")


# ------------------------------------------------------------- ingestion ---
def download_raw(force: bool = False):
    """Fetch creditcard.csv (public mirror, then OpenML). Idempotent."""
    if C.RAW_CSV.exists() and not force:
        return C.RAW_CSV
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)

    import requests

    for url in C.DATA_URLS:
        try:
            log.info("Downloading %s", url)
            tmp = C.RAW_CSV.with_suffix(".part")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.replace(C.RAW_CSV)
            return C.RAW_CSV
        except Exception as exc:  # network / proxy problems are common in labs
            log.warning("Download failed (%s): %s", url, exc)

    try:
        from sklearn.datasets import fetch_openml

        log.info("Trying OpenML data_id=%s", C.OPENML_ID)
        df = fetch_openml(data_id=C.OPENML_ID, as_frame=True, parser="auto").frame.copy()
        df[C.TARGET] = df[C.TARGET].astype(int)
        df.to_csv(C.RAW_CSV, index=False)
        return C.RAW_CSV
    except Exception as exc:
        log.warning("OpenML fallback failed: %s", exc)

    raise SystemExit(
        "Could not download the dataset automatically.\n"
        "Download 'creditcard.csv' manually from "
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and save it as:\n"
        f"  {C.RAW_CSV}"
    )


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(download_raw())
    needed = {C.TIME_COL, C.TARGET, "Amount", *C.V_COLS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"raw file is missing columns: {sorted(missing)}")
    df[C.TARGET] = df[C.TARGET].astype(int)
    if not set(df[C.TARGET].unique()) <= {0, 1}:
        raise ValueError("target must be binary 0/1")
    return df


# -------------------------------------------------------------- cleaning ---
def clean(df: pd.DataFrame):
    """Drop exact duplicates, order by time, derive hour_of_day, assign row_id."""
    n_raw = len(df)
    null_cells = int(df.isna().sum().sum())
    df = df.drop_duplicates().sort_values(C.TIME_COL, kind="mergesort").reset_index(drop=True)
    df["hour_of_day"] = ((df[C.TIME_COL] // 3600) % 24).astype(int)  # hour since capture start
    df[C.ID_COL] = np.arange(len(df))
    info = {
        "rows_raw": int(n_raw),
        "null_cells_raw": null_cells,
        "exact_duplicates_dropped": int(n_raw - len(df)),
        "rows_clean": int(len(df)),
    }
    return df, info


# ----------------------------------------------------------------- split ---
def temporal_split(df: pd.DataFrame, train_frac=C.TRAIN_FRAC, val_frac=C.VAL_FRAC):
    """Strict time-cutoff split: train < val < test, no shuffling."""
    t_train = float(df[C.TIME_COL].quantile(train_frac))
    t_val = float(df[C.TIME_COL].quantile(train_frac + val_frac))
    train = df[df[C.TIME_COL] <= t_train].copy()
    val = df[(df[C.TIME_COL] > t_train) & (df[C.TIME_COL] <= t_val)].copy()
    test = df[df[C.TIME_COL] > t_val].copy()
    return train, val, test, {"train_end_sec": t_train, "val_end_sec": t_val}


def _hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df[C.V_COLS + ["Amount"]].round(6), index=False)


def drop_cross_split_duplicates(train, val, test):
    """Remove val/test rows whose feature vector also occurs in an earlier split."""
    h_train = set(_hashes(train).tolist())
    keep_val = ~_hashes(val).isin(h_train)
    n_val = int((~keep_val).sum())
    val = val[keep_val.to_numpy()]
    h_seen = h_train | set(_hashes(val).tolist())
    keep_test = ~_hashes(test).isin(h_seen)
    n_test = int((~keep_test).sum())
    test = test[keep_test.to_numpy()]
    return val, test, {"val_rows_removed": n_val, "test_rows_removed": n_test}


# ----------------------------------------------------------------- audit ---
def leakage_audit(train, val, test, cutoffs, dup_info):
    ids = [set(d[C.ID_COL]) for d in (train, val, test)]
    auc = {}
    y = train[C.TARGET].to_numpy()
    for c in C.RAW_INPUT_COLS:
        a = roc_auc_score(y, train[c].to_numpy())
        auc[c] = float(max(a, 1.0 - a))
    top = sorted(auc.items(), key=lambda kv: -kv[1])[:5]
    return {
        "time_ordering_ok": bool(
            train[C.TIME_COL].max() < val[C.TIME_COL].min() and val[C.TIME_COL].max() < test[C.TIME_COL].min()
        ),
        "time_ranges_sec": {
            n: [float(d[C.TIME_COL].min()), float(d[C.TIME_COL].max())]
            for n, d in (("train", train), ("val", val), ("test", test))
        },
        "cutoffs_sec": cutoffs,
        "row_id_overlap": {
            "train&val": len(ids[0] & ids[1]),
            "train&test": len(ids[0] & ids[2]),
            "val&test": len(ids[1] & ids[2]),
        },
        "cross_split_duplicate_feature_vectors_removed": dup_info,
        "forbidden_columns_in_model_input": [c for c in (C.TIME_COL, C.TARGET, C.ID_COL) if c in C.RAW_INPUT_COLS],
        "top5_single_feature_auc_on_train": top,
        "suspiciously_predictive_features_gt_0.99": [k for k, v in auc.items() if v > 0.99],
        "notes": [
            "Raw 'Time' is used only to order/split the data; it is NOT a model feature.",
            "hour_of_day is hours since the START of the capture window (not wall-clock).",
            "Imputer, clipper and scaler are fitted on the training split only (verified in train.py).",
        ],
    }


# ------------------------------------------------------------------ main ---
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df, clean_info = clean(load_raw())
    log.info("Cleaning: %s", clean_info)

    train, val, test, cutoffs = temporal_split(df)
    val, test, dup_info = drop_cross_split_duplicates(train, val, test)

    summary = {"cleaning": clean_info, "cutoffs_sec": cutoffs, "cutoffs_hours": {k: v / 3600 for k, v in cutoffs.items()}}
    for name, d in (("train", train), ("val", val), ("test", test)):
        n_pos = int(d[C.TARGET].sum())
        summary[name] = {
            "rows": int(len(d)),
            "frauds": n_pos,
            "fraud_rate": float(n_pos / len(d)),
            "time_start_h": float(d[C.TIME_COL].min() / 3600),
            "time_end_h": float(d[C.TIME_COL].max() / 3600),
        }
        log.info("%s: %s", name, summary[name])
        if name != "train" and n_pos < C.MIN_POS_PER_SPLIT:
            raise ValueError(f"{name} has only {n_pos} frauds; adjust TRAIN_FRAC/VAL_FRAC in src/config.py")

    cols = [C.ID_COL, C.TIME_COL, "hour_of_day"] + C.V_COLS + ["Amount", C.TARGET]
    for name, d in (("train", train), ("val", val), ("test", test)):
        d[cols].to_csv(C.PROC_DIR / f"{name}.csv", index=False)

    audit = leakage_audit(train, val, test, cutoffs, dup_info)
    (C.ARTIFACT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    (C.ARTIFACT_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    log.info("Leakage audit: ordering_ok=%s overlap=%s", audit["time_ordering_ok"], audit["row_id_overlap"])
    if not audit["time_ordering_ok"] or any(audit["row_id_overlap"].values()):
        raise RuntimeError("LEAKAGE AUDIT FAILED - see artifacts/leakage_audit.json")
    log.info("Done. Splits written to %s", C.PROC_DIR)


if __name__ == "__main__":
    main()
