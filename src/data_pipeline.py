"""Leakage-safe preparation for the synthetic financial transaction dataset."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "isFraud"
TIME_COLUMN = "step"

# Excluded fields are either direct identities, post-transaction outcomes, or an
# existing fraud-system alert. None are accepted by the prediction API.
EXCLUDED_COLUMNS = {
    "nameOrig", "nameDest", "newbalanceOrig", "newbalanceDest", "isFlaggedFraud", TARGET,
}
RAW_NUMERIC_FEATURES = ["step", "amount", "oldbalanceOrg", "oldbalanceDest"]
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + [
    "log_amount", "log_origin_balance", "log_destination_balance",
    "amount_to_origin_ratio", "amount_to_destination_ratio",
    "origin_will_be_drained", "destination_is_empty",
]
CATEGORICAL_FEATURES = ["type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_transactions(path: str, max_rows: int | None = None) -> pd.DataFrame:
    """Load only fields available before a transaction is approved."""
    usecols = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    return prepare_frame(pd.read_csv(path, usecols=usecols, nrows=max_rows), require_target=True)


def prepare_frame(frame: pd.DataFrame, require_target: bool) -> pd.DataFrame:
    """Build safe features from pre-transaction state without fitting a transformer."""
    data = frame.copy()
    required = set(RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    if require_target:
        required.add(TARGET)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")

    for column in RAW_NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["type"] = data["type"].astype("string")
    amount = data["amount"].clip(lower=0)
    origin = data["oldbalanceOrg"].clip(lower=0)
    destination = data["oldbalanceDest"].clip(lower=0)
    data["log_amount"] = np.log1p(amount)
    data["log_origin_balance"] = np.log1p(origin)
    data["log_destination_balance"] = np.log1p(destination)
    data["amount_to_origin_ratio"] = amount / (origin + 1.0)
    data["amount_to_destination_ratio"] = amount / (destination + 1.0)
    data["origin_will_be_drained"] = (amount >= origin).astype("int8")
    data["destination_is_empty"] = (destination == 0).astype("int8")
    if require_target:
        data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
        data = data.dropna(subset=[TARGET]).copy()
        data[TARGET] = data[TARGET].astype(int)
    return data


def temporal_split(
    frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> TemporalSplit:
    """Create chronological splits by simulated transaction step."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train plus validation fractions must be less than one.")
    ordered = frame.dropna(subset=[TIME_COLUMN]).sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    if len(ordered) < 100:
        raise ValueError("At least 100 timestamped transactions are required.")
    train_end = int(len(ordered) * train_fraction)
    valid_end = int(len(ordered) * (train_fraction + validation_fraction))
    return TemporalSplit(ordered.iloc[:train_end], ordered.iloc[train_end:valid_end], ordered.iloc[valid_end:])


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, FEATURES].copy()
