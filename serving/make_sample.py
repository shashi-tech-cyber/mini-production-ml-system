"""Create demo inputs from the held-out test split.

    python -m serving.make_sample

Writes
  samples/sample_request.json     one /predict payload (a real fraud row from the test split)
  samples/new_transactions.csv    500 unseen rows for the batch CLI, with 4 deliberately broken rows
"""
import json

import numpy as np
import pandas as pd

from src import config as C

from .schemas import to_payload


def main():
    C.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(C.PROC_DIR / "test.csv")

    fraud_row = test[test[C.TARGET] == 1].iloc[0]
    payload = to_payload(fraud_row, f"txn-{int(fraud_row[C.ID_COL])}")
    (C.SAMPLE_DIR / "sample_request.json").write_text(json.dumps(payload, indent=2))

    batch = pd.concat([test[test[C.TARGET] == 1].head(10), test[test[C.TARGET] == 0].sample(490, random_state=C.SEED)])
    batch = batch.sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)
    out = batch[C.RAW_INPUT_COLS].copy()
    out.insert(0, "transaction_id", [f"txn-{i}" for i in batch[C.ID_COL]])
    out.loc[3, "V5"] = np.nan                                  # tolerated: 1 missing feature -> imputed
    out.loc[7, "Amount"] = -50.0                               # rejected: negative amount
    out.loc[11, "hour_of_day"] = 30                            # rejected: hour out of range
    out.loc[15, ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]] = np.nan  # rejected: 7 missing features
    out.loc[19, "V14"] = 1e6                                   # extreme outlier: scored, clipped to training range
    out.to_csv(C.SAMPLE_DIR / "new_transactions.csv", index=False)
    print("wrote samples/sample_request.json and samples/new_transactions.csv")


if __name__ == "__main__":
    main()
