"""Feature engineering and the preprocessing pipeline.

* FeatureBuilder is STATELESS: it learns nothing from data, so it cannot leak.
* RangeClipper, SimpleImputer and StandardScaler are STATEFUL: they are fitted
  on the training split only and merely applied to validation / test / serving.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def to_numeric_array(frame: pd.DataFrame) -> np.ndarray:
    """DataFrame -> float64 array. Fast path first; unparsable cells become NaN."""
    try:
        return frame.to_numpy(dtype="float64", na_value=np.nan)
    except (ValueError, TypeError):
        return frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw contract (V1..V28, Amount, hour_of_day) -> model matrix (MODEL_FEATURES).

    * Amount  -> log1p(max(Amount, 0))
    * hour    -> cyclical sin/cos (out-of-range hours become NaN and get imputed)
    * +/-inf  -> NaN
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=C.RAW_INPUT_COLS)
        missing = [c for c in C.RAW_INPUT_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"missing required input columns: {missing}")

        v = to_numeric_array(X[C.V_COLS])
        amount = to_numeric_array(X[["Amount"]])[:, 0]
        hour = to_numeric_array(X[["hour_of_day"]])[:, 0]
        with np.errstate(invalid="ignore"):
            amount = np.clip(amount, 0, None)
            log_amount = np.log1p(amount)
            hour = np.where((hour >= 0) & (hour <= 23), hour, np.nan)
            angle = 2.0 * np.pi * hour / 24.0
        out = np.column_stack([v, log_amount, np.sin(angle), np.cos(angle)])
        out[~np.isfinite(out)] = np.nan
        return out


class RangeClipper(BaseEstimator, TransformerMixin):
    """Clip every column to the [min, max] seen in TRAINING data.

    Does nothing for in-range values; makes absurd serving-time outliers
    saturate at the edge of the training range instead of extrapolating.
    """

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype="float64")
        self.min_ = np.nanmin(arr, axis=0)
        self.max_ = np.nanmax(arr, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return np.clip(arr, self.min_, self.max_)  # NaN stays NaN


def build_preprocessor() -> Pipeline:
    """Unfitted preprocessing pipeline. Call .fit() on the TRAIN split only."""
    return Pipeline(
        [
            ("features", FeatureBuilder()),
            ("clip", RangeClipper()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
