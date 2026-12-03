"""Phase 4: robustness / edge-case matrix for the online path.

    python -m serving.edge_cases

Drives the real FastAPI app in-process (no server needed) and writes
outputs/edge_case_results.csv - one row per case, used as a table in the report.
"""
import json
import os

import pandas as pd
from fastapi.testclient import TestClient

from src import config as C

from .app import app
from .schemas import to_payload


def _cases(base):
    def mod(**kw):
        p = dict(base)
        p.update(kw)
        return p

    nulls = lambda k: {c: None for c in C.V_COLS[:k]}  # noqa: E731
    return [
        # name, payload (dict) or raw string, expected HTTP status, env failure mode
        ("valid request", base, 200, ""),
        ("1 feature null (imputed)", mod(**nulls(1)), 200, ""),
        ("5 features null (at limit)", mod(**nulls(5)), 200, ""),
        ("6 features null (over limit)", mod(**nulls(6)), 422, ""),
        ("extreme outlier V14=+1e6 (clipped)", mod(V14=1e6), 200, ""),
        ("extreme outlier V14=-1e6 (clipped)", mod(V14=-1e6), 200, ""),
        ("huge but valid amount 5e8", mod(amount=5e8), 200, ""),
        ("amount 1e12 (above bound)", mod(amount=1e12), 422, ""),
        ("negative amount", mod(amount=-5.0), 422, ""),
        ("hour_of_day = 24", mod(hour_of_day=24), 422, ""),
        ("hour_of_day = 'noon' (wrong type)", mod(hour_of_day="noon"), 422, ""),
        ("amount as numeric string '12.5' (coerced)", mod(amount="12.5"), 200, ""),
        ("amount missing", {k: v for k, v in base.items() if k != "amount"}, 422, ""),
        ("transaction_id missing", {k: v for k, v in base.items() if k != "transaction_id"}, 422, ""),
        ("unknown extra field", mod(foo=1), 422, ""),
        ("NaN literal in V1", json.dumps(mod(V1=float("nan"))), 422, ""),
        ("malformed JSON", '{"transaction_id": "x", ', 422, ""),
        ("empty body", "", 422, ""),
        ("primary model fails -> baseline", base, 200, "primary"),
        ("all models fail -> prior", base, 200, "all"),
    ]


def main():
    sample = pd.read_csv(C.PROC_DIR / "test.csv")
    row = sample[sample[C.TARGET] == 1].iloc[0]
    base = to_payload(row, "edge-case")
    rows = []
    prev = os.environ.get("FORCE_MODEL_FAILURE")
    with TestClient(app) as client:
        for name, payload, expected, force in _cases(base):
            if force:
                os.environ["FORCE_MODEL_FAILURE"] = force
            else:
                os.environ.pop("FORCE_MODEL_FAILURE", None)
            if isinstance(payload, str):
                r = client.post("/predict", content=payload, headers={"Content-Type": "application/json"})
            else:
                r = client.post("/predict", json=payload)
            body = r.json()
            ok = r.status_code == 200
            rows.append(
                {
                    "case": name,
                    "expected_http": expected,
                    "http": r.status_code,
                    "pass": r.status_code == expected,
                    "scoring_path": body.get("scoring_path", "") if ok else "",
                    "fraud_probability": round(body["fraud_probability"], 5) if ok else "",
                    "n_imputed": body.get("n_imputed", "") if ok else "",
                    "reject_reason": "" if ok else str(body.get("detail", ""))[:90],
                }
            )
    if prev is None:
        os.environ.pop("FORCE_MODEL_FAILURE", None)
    else:
        os.environ["FORCE_MODEL_FAILURE"] = prev

    df = pd.DataFrame(rows)
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUTPUT_DIR / "edge_case_results.csv", index=False)
    print(df.to_string(index=False))
    print(f"\n{int(df['pass'].sum())}/{len(df)} cases behaved as designed -> outputs/edge_case_results.csv")


if __name__ == "__main__":
    main()
