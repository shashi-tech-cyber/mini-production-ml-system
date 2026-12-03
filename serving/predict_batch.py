"""Batch path: score a CSV of unseen transactions, write results with record IDs.

    python -m serving.predict_batch --input samples/new_transactions.csv --output outputs/scored.csv

Exit codes: 0 ok | 1 artifacts could not be loaded | 2 bad input file / schema.
Invalid rows are NOT dropped: they are written back with status=rejected and a reason.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

from .inference import Scorer, validate_frame

log = logging.getLogger("predict_batch")


def _setup_logging():
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(C.LOG_DIR / "batch.log", encoding="utf-8")],
        force=True,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV with V1..V28, Amount, hour_of_day")
    ap.add_argument("--output", required=True, help="where to write the scored CSV")
    ap.add_argument("--id-col", default="transaction_id", help="record-id column in the input (row_N is generated if absent)")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    args = ap.parse_args(argv)
    _setup_logging()
    t0 = time.perf_counter()

    try:
        df = pd.read_csv(args.input)
    except Exception as exc:
        log.error("cannot read input file %s: %s", args.input, exc)
        return 2
    missing = [c for c in C.RAW_INPUT_COLS if c not in df.columns]
    if missing:
        log.error("input is missing required columns: %s", missing)
        return 2
    if df.empty:
        log.error("input file has no rows")
        return 2

    if args.id_col in df.columns:
        ids = df[args.id_col].astype(str)
    else:
        log.warning("id column '%s' not found - generating row_<n> ids", args.id_col)
        ids = pd.Series([f"row_{i}" for i in range(len(df))], index=df.index)

    reasons = validate_frame(df)
    ok = reasons == ""
    log.info("read %d rows, %d valid, %d rejected", len(df), int(ok.sum()), int((~ok).sum()))

    try:
        scorer = Scorer(n_jobs=-1)
    except Exception:
        log.exception("could not load model artifacts from %s", C.ARTIFACT_DIR)
        return 1

    out = pd.DataFrame(
        {
            args.id_col: ids,
            "status": np.where(ok, "scored", "rejected"),
            "reject_reason": reasons,
            "fraud_probability": np.nan,
            "is_fraud": pd.array([pd.NA] * len(df), dtype="boolean"),
            "scoring_path": "",
            "n_imputed": 0,
        },
        index=df.index,
    )
    valid_idx = df.index[ok]
    for start in range(0, len(valid_idx), args.chunk_size):
        idx = valid_idx[start:start + args.chunk_size]
        res = scorer.score_dataframe(df.loc[idx])
        out.loc[idx, "fraud_probability"] = res["fraud_probability"].to_numpy()
        out.loc[idx, "is_fraud"] = res["is_fraud"].to_numpy()
        out.loc[idx, "scoring_path"] = res["scoring_path"].to_numpy()
        out.loc[idx, "n_imputed"] = res["n_imputed"].to_numpy()
        log.info("scored rows %d-%d", start, start + len(idx))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    elapsed = time.perf_counter() - t0
    n_flag = int(out["is_fraud"].fillna(False).astype(bool).sum())
    paths = out.loc[ok, "scoring_path"].value_counts().to_dict()
    log.info("DONE rows=%d scored=%d rejected=%d flagged=%d paths=%s elapsed=%.2fs (%.0f rec/s) -> %s",
             len(out), int(ok.sum()), int((~ok).sum()), n_flag, paths, elapsed, len(out) / max(elapsed, 1e-9), out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
