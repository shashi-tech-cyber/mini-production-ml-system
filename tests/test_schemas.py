import pytest
from pydantic import ValidationError

from serving.schemas import Transaction
from src import config as C


def test_valid_payload_accepted(valid_payload):
    assert Transaction(**valid_payload).transaction_id == "t-1"


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -1.0},
        {"amount": 1e12},
        {"hour_of_day": 24},
        {"hour_of_day": -1},
        {"hour_of_day": "noon"},
        {"transaction_id": ""},
        {"V1": float("nan")},
        {"V2": float("inf")},
        {"unexpected": 1},
    ],
)
def test_bad_values_rejected(valid_payload, change):
    valid_payload.update(change)
    with pytest.raises(ValidationError):
        Transaction(**valid_payload)


def test_missing_required_field_rejected(valid_payload):
    del valid_payload["amount"]
    with pytest.raises(ValidationError):
        Transaction(**valid_payload)


def test_missing_feature_limit(valid_payload):
    for c in C.V_COLS[: C.MAX_MISSING_FEATURES]:
        valid_payload[c] = None
    Transaction(**valid_payload)  # at the limit: still fine
    valid_payload[C.V_COLS[C.MAX_MISSING_FEATURES]] = None
    with pytest.raises(ValidationError):
        Transaction(**valid_payload)  # one over the limit
