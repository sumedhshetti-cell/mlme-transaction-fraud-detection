import pandas as pd
import pytest

from src.dataset_download import find_transaction_csv


def test_find_transaction_csv_accepts_matching_schema(tmp_path):
    csv = tmp_path / "transactions.csv"
    pd.DataFrame({
        "step": [1], "type": ["TRANSFER"], "amount": [10.0],
        "oldbalanceOrg": [20.0], "oldbalanceDest": [0.0], "isFraud": [0],
    }).to_csv(csv, index=False)
    assert find_transaction_csv(tmp_path) == csv


def test_find_transaction_csv_rejects_wrong_schema(tmp_path):
    pd.DataFrame({"not_transactions": [1]}).to_csv(tmp_path / "other.csv", index=False)
    with pytest.raises(FileNotFoundError, match="Could not find"):
        find_transaction_csv(tmp_path)
