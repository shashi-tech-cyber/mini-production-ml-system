import numpy as np
import pandas as pd
import pytest

from src import config as C


def make_raw_frame(n=300, seed=0, with_target=False):
    """Synthetic frame with the API contract columns (no dataset needed)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=C.V_COLS)
    df["Amount"] = rng.gamma(2.0, 40.0, size=n)
    df["hour_of_day"] = rng.integers(0, 24, size=n)
    if with_target:
        df[C.TARGET] = (rng.random(n) < 0.05).astype(int)
    return df


@pytest.fixture
def raw_frame():
    return make_raw_frame()


@pytest.fixture
def valid_payload():
    row = make_raw_frame(1, seed=1).iloc[0]
    from serving.schemas import to_payload

    return to_payload(row, "t-1")


artifacts_ready = (C.ARTIFACT_DIR / "model_lgbm.joblib").exists() and (C.ARTIFACT_DIR / "preprocessor.joblib").exists()
needs_artifacts = pytest.mark.skipif(not artifacts_ready, reason="run `python -m src.train` first")
