"""Download and locate the public Kaggle dataset used by this project."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KAGGLE_DATASET = "sriharshaeedala/financial-fraud-detection-dataset"
REQUIRED_COLUMNS = {"step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"}


def find_transaction_csv(directory: str | Path) -> Path:
    """Return the CSV in *directory* that matches this project's schema."""
    root = Path(directory)
    candidates = sorted(root.rglob("*.csv"))
    for candidate in candidates:
        columns = set(pd.read_csv(candidate, nrows=0).columns)
        if REQUIRED_COLUMNS.issubset(columns):
            return candidate
    names = ", ".join(path.name for path in candidates) or "no CSV files"
    raise FileNotFoundError(
        f"Could not find a transaction CSV with {sorted(REQUIRED_COLUMNS)} in {root}. Found: {names}."
    )


def download_transaction_csv() -> Path:
    """Download the configured public Kaggle dataset and return its CSV path."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed. Run: pip install -r requirements.txt") from exc

    directory = kagglehub.dataset_download(KAGGLE_DATASET)
    return find_transaction_csv(directory)
