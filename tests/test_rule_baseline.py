import numpy as np

from src import config as C
from src.rule_baseline import fit_rule

from .conftest import make_raw_frame


def _frame(n, seed):
    """Synthetic data where fraud has strongly negative V14, so V14 must be chosen with sign -1."""
    df = make_raw_frame(n, seed=seed, with_target=True)
    rng = np.random.default_rng(seed)
    df["V14"] = np.where(df[C.TARGET] == 1, rng.normal(-5.0, 1.0, n), rng.normal(0.0, 1.0, n))
    return df


def test_rule_picks_strongest_feature_and_direction():
    rule = fit_rule(_frame(3000, 1), _frame(3000, 2))
    assert rule["feature"] == "V14"
    assert rule["sign"] == -1
    assert "V14 <=" in rule["rule_text"]
    assert rule["train_single_feature_auc"] > 0.95
    assert rule["val_pr_auc"] > 0.5
