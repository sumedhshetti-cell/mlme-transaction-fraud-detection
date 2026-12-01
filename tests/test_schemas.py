import pytest
from pydantic import ValidationError

from serving.schemas import TransactionRequest


def payload():
    return {
        "step": 250, "type": "TRANSFER", "amount": 90.0,
        "oldbalanceOrg": 1_000.0, "oldbalanceDest": 500.0,
    }


def test_valid_payload_is_accepted():
    assert TransactionRequest(**payload()).amount == 90.0


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        TransactionRequest(**payload(), newbalanceOrig=910.0)
