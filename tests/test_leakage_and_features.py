import numpy as np
import pandas as pd

from src import config as C
from src.data_pipeline import temporal_split
from src.features import FeatureBuilder, RangeClipper, build_preprocessor

from .conftest import make_raw_frame


def test_feature_builder_shape_and_order(raw_frame):
    out = FeatureBuilder().transform(raw_frame)
    assert out.shape == (len(raw_frame), len(C.MODEL_FEATURES))
    assert np.isfinite(out).all()


def test_feature_builder_handles_bad_inputs():
    df = make_raw_frame(3)
    df.loc[0, "Amount"] = -10          # negative -> clipped to 0
    df.loc[1, "hour_of_day"] = 99      # out of range -> NaN (imputed later)
    df.loc[2, "Amount"] = np.inf       # inf -> NaN
    out = FeatureBuilder().transform(df)
    i_log, i_sin = C.MODEL_FEATURES.index("log_amount"), C.MODEL_FEATURES.index("hour_sin")
    assert out[0, i_log] == 0.0
    assert np.isnan(out[1, i_sin])
    assert np.isnan(out[2, i_log])


def test_preprocessor_is_fitted_on_train_only():
    train, other = make_raw_frame(400, seed=1), make_raw_frame(400, seed=2)
    other["Amount"] *= 50  # very different distribution, must NOT influence the scaler
    pre = build_preprocessor().fit(train)
    scaler = pre.named_steps["scale"]
    assert scaler.n_samples_seen_ == len(train)
    expected_mean = pre.named_steps["impute"].transform(pre.named_steps["clip"].transform(FeatureBuilder().transform(train))).mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-6, atol=1e-9)
    pooled = build_preprocessor().fit(pd.concat([train, other]))
    assert not np.allclose(pooled.named_steps["scale"].mean_, scaler.mean_)  # proves the test is sensitive


def test_range_clipper_uses_training_range_only():
    clip = RangeClipper().fit(np.array([[0.0], [10.0]]))
    np.testing.assert_array_equal(clip.transform(np.array([[-5.0], [5.0], [99.0]])), [[0.0], [5.0], [10.0]])


def test_temporal_split_has_no_lookahead():
    n = 1000
    df = pd.DataFrame({C.TIME_COL: np.arange(n, dtype=float), C.ID_COL: np.arange(n)})
    train, val, test, _ = temporal_split(df)
    assert train[C.TIME_COL].max() < val[C.TIME_COL].min()
    assert val[C.TIME_COL].max() < test[C.TIME_COL].min()
    assert len(train) + len(val) + len(test) == n
    assert set(train[C.ID_COL]).isdisjoint(val[C.ID_COL]) and set(val[C.ID_COL]).isdisjoint(test[C.ID_COL])
