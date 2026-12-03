"""Integration tests. They need trained artifacts (python -m src.train) and are skipped otherwise."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import app
from serving.inference import Scorer, validate_frame
from serving.predict_batch import main as batch_main
from src import config as C

from .conftest import make_raw_frame, needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_valid(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["scoring_path"] == "primary" and body["degraded"] is False
    assert body["transaction_id"] == valid_payload["transaction_id"]


def test_predict_is_deterministic(client, valid_payload):
    a = client.post("/predict", json=valid_payload).json()["fraud_probability"]
    b = client.post("/predict", json=valid_payload).json()["fraud_probability"]
    assert a == b


def test_predict_missing_feature_is_imputed(client, valid_payload):
    valid_payload["V3"] = None
    body = client.post("/predict", json=valid_payload).json()
    assert body["n_imputed"] == 1


def test_predict_rejects_malformed(client, valid_payload):
    valid_payload["hour_of_day"] = 99
    assert client.post("/predict", json=valid_payload).status_code == 422
    assert client.post("/predict", content="{not json", headers={"Content-Type": "application/json"}).status_code == 422


def test_extreme_outlier_gives_finite_score(client, valid_payload):
    valid_payload["V14"] = 1e9
    body = client.post("/predict", json=valid_payload).json()
    assert np.isfinite(body["fraud_probability"])


@pytest.mark.parametrize("mode,path", [("primary", "fallback_baseline"), ("all", "fallback_prior")])
def test_fallback_chain(client, valid_payload, monkeypatch, mode, path):
    monkeypatch.setenv("FORCE_MODEL_FAILURE", mode)
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    assert r.json()["scoring_path"] == path and r.json()["degraded"] is True


def test_batch_scores_vectorised_and_matches_api(client, valid_payload):
    df = pd.DataFrame([{k: v for k, v in valid_payload.items() if k not in ("transaction_id", "amount")} | {"Amount": valid_payload["amount"]}])
    prob = Scorer().score_dataframe(df)["fraud_probability"].iloc[0]
    api = client.post("/predict", json=valid_payload).json()["fraud_probability"]
    assert prob == pytest.approx(api, abs=1e-9)


def test_batch_cli_writes_record_ids_and_rejects_bad_rows(tmp_path):
    df = make_raw_frame(6, seed=5)
    df.insert(0, "transaction_id", [f"id-{i}" for i in range(6)])
    df.loc[2, "Amount"] = -1          # rejected
    df.loc[4, "hour_of_day"] = 40     # rejected
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(inp, index=False)
    assert batch_main(["--input", str(inp), "--output", str(out)]) == 0
    res = pd.read_csv(out)
    assert list(res["transaction_id"]) == list(df["transaction_id"])
    assert list(res["status"]) == ["scored", "scored", "rejected", "scored", "rejected", "scored"]
    assert res.loc[res.status == "scored", "fraud_probability"].between(0, 1).all()


def test_batch_cli_missing_columns_exit_code(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    assert batch_main(["--input", str(p), "--output", str(tmp_path / "o.csv")]) == 2


def test_validate_frame_reasons():
    df = make_raw_frame(3)
    df.loc[0, "Amount"] = -1
    df.loc[1, "hour_of_day"] = 24
    reasons = validate_frame(df)
    assert reasons.iloc[0] == "amount_out_of_range" and reasons.iloc[1] == "invalid_hour_of_day" and reasons.iloc[2] == ""
