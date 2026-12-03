"""Shared inference core used by BOTH the REST API and the batch CLI.

Scoring chain (graceful degradation):
    primary      LightGBM                      -> scoring_path = "primary"
    fallback 1   balanced logistic regression  -> "fallback_baseline"
    fallback 2   training-set fraud prior      -> "fallback_prior" (never flags)

Failure injection for tests / demos:  FORCE_MODEL_FAILURE = primary | baseline | all
"""
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.features import FeatureBuilder, RangeClipper, to_numeric_array  # noqa: F401  (needed to unpickle)

log = logging.getLogger("inference")


def validate_frame(df: pd.DataFrame) -> pd.Series:
    """Row-level validation for batch input. '' = valid, otherwise the rejection reason.

    Mirrors the Pydantic rules of the REST API (serving/schemas.py).
    """
    arr = to_numeric_array(df.reindex(columns=C.RAW_INPUT_COLS))
    v, amount, hour = arr[:, :28], arr[:, 28], arr[:, 29]
    reasons = np.full(len(arr), "", dtype=object)
    with np.errstate(invalid="ignore"):
        checks = [
            (~np.isfinite(amount), "missing_or_invalid_amount"),
            ((amount < 0) | (amount > C.AMOUNT_MAX), "amount_out_of_range"),
            (~np.isfinite(hour) | (hour < 0) | (hour > 23) | (hour != np.floor(hour)), "invalid_hour_of_day"),
            ((~np.isfinite(v)).sum(axis=1) > C.MAX_MISSING_FEATURES, "too_many_missing_features"),
        ]
    for mask, text in checks:  # first failing rule wins
        reasons[mask & (reasons == "")] = text
    return pd.Series(reasons, index=df.index)


class Scorer:
    def __init__(self, artifact_dir=None, n_jobs: int = 1):
        d = Path(artifact_dir or C.ARTIFACT_DIR)
        self.meta = json.loads((d / "metadata.json").read_text())
        self.pre = joblib.load(d / "preprocessor.joblib")
        self.model = joblib.load(d / "model_lgbm.joblib")
        self.model.set_params(n_jobs=n_jobs)  # 1 thread for single-row latency; -1 for batch throughput
        try:
            self.baseline = joblib.load(d / "baseline_logreg.joblib")
        except Exception as exc:
            self.baseline = None
            log.warning("baseline model unavailable (%s); fallback_baseline disabled", exc)
        self.prior = float(self.meta["train_prior"])
        self.version = self.meta["artifact_version"]
        self.thresholds = {
            "primary": float(self.meta["threshold"]),
            "fallback_baseline": float(self.meta["baseline_threshold"]),
            "fallback_prior": float("inf"),  # prior-only scores never raise an alert
        }
        # warm-up so the first real request does not pay one-off initialisation cost
        try:
            self.score_dataframe(pd.DataFrame([{c: 0.0 for c in C.RAW_INPUT_COLS}]))
        except Exception:
            log.exception("warm-up failed")

    # ------------------------------------------------------------------
    @staticmethod
    def _maybe_fail(stage: str):
        forced = os.getenv("FORCE_MODEL_FAILURE", "")
        if forced in ("all", stage):
            raise RuntimeError(f"forced failure at stage '{stage}' (FORCE_MODEL_FAILURE={forced})")

    @staticmethod
    def _check(p: np.ndarray):
        if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
            raise ValueError("model returned non-finite or out-of-range probabilities")

    def _predict(self, raw: pd.DataFrame):
        n = len(raw)
        X = None
        try:
            X = self.pre.transform(raw)
            self._maybe_fail("primary")
            p = self.model.predict_proba(X)[:, 1]
            self._check(p)
            return p, "primary"
        except Exception:
            log.exception("primary scoring failed -> trying baseline")
        try:
            if X is None or self.baseline is None:
                raise RuntimeError("baseline not usable")
            self._maybe_fail("baseline")
            p = self.baseline.predict_proba(X)[:, 1]
            self._check(p)
            return p, "fallback_baseline"
        except Exception:
            log.exception("baseline scoring failed -> using prior")
        return np.full(n, self.prior), "fallback_prior"

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring of a frame holding RAW_INPUT_COLS (extra columns ignored)."""
        raw = df.reindex(columns=C.RAW_INPUT_COLS)
        n_imputed = (~np.isfinite(to_numeric_array(raw))).sum(axis=1)
        p, path = self._predict(raw)
        return pd.DataFrame(
            {
                "fraud_probability": p,
                "is_fraud": p >= self.thresholds[path],
                "scoring_path": path,
                "n_imputed": n_imputed,
            },
            index=df.index,
        )
