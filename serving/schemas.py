"""Pydantic request/response contracts for the REST API."""
import math
from typing import Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src import config as C


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown / mistyped keys are rejected, not ignored

    transaction_id: str = Field(..., min_length=1, max_length=64)
    amount: float = Field(..., ge=0, le=C.AMOUNT_MAX)
    hour_of_day: int = Field(..., ge=0, le=23)

    @model_validator(mode="after")
    def _check_features(self):
        if not math.isfinite(self.amount):
            raise ValueError("amount must be finite")
        n_missing = 0
        for c in C.V_COLS:
            v = getattr(self, c)
            if v is None:
                n_missing += 1
            elif not math.isfinite(v):
                raise ValueError(f"{c} must be finite (NaN/inf not allowed)")
        if n_missing > C.MAX_MISSING_FEATURES:
            raise ValueError(f"{n_missing} of {len(C.V_COLS)} V-features are null; at most {C.MAX_MISSING_FEATURES} allowed")
        return self


# V1..V28 are optional (null -> median-imputed), bounded by the missing-count rule above.
Transaction = create_model(
    "Transaction",
    __base__=_TransactionBase,
    **{c: (Optional[float], Field(default=None)) for c in C.V_COLS},
)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: Optional[float]
    scoring_path: Literal["primary", "fallback_baseline", "fallback_prior"]
    degraded: bool
    n_imputed: int
    artifact_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    artifact_version: Optional[str] = None
    detail: Optional[str] = None


def to_payload(row: Mapping, transaction_id: str) -> dict:
    """Build an API payload from a dict/Series holding RAW_INPUT_COLS."""
    payload = {"transaction_id": transaction_id, "amount": float(row["Amount"]), "hour_of_day": int(row["hour_of_day"])}
    for c in C.V_COLS:
        v = row[c]
        payload[c] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    return payload
