import pandas as pd

from src.data_pipeline import FEATURES, TARGET, TIME_COLUMN, feature_frame, prepare_frame, temporal_split


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "step": range(1, 121),
        "type": ["TRANSFER" if n % 2 else "PAYMENT" for n in range(120)],
        "amount": [float(n + 1) for n in range(120)],
        "oldbalanceOrg": [1000.0] * 120,
        "oldbalanceDest": [500.0] * 120,
        "isFraud": [1 if n % 20 == 0 else 0 for n in range(120)],
        "newbalanceOrig": [0.0] * 120,
        "isFlaggedFraud": [0] * 120,
    })


def test_preparation_excludes_target_and_post_transaction_fields():
    prepared = prepare_frame(sample_frame(), require_target=True)
    features = feature_frame(prepared)
    assert list(features.columns) == FEATURES
    assert TARGET not in features
    assert "newbalanceOrig" not in features
    assert prepared[TARGET].sum() == 6


def test_temporal_split_is_strictly_ordered():
    prepared = prepare_frame(sample_frame(), require_target=True)
    split = temporal_split(prepared)
    assert split.train[TIME_COLUMN].max() <= split.validation[TIME_COLUMN].min()
    assert split.validation[TIME_COLUMN].max() <= split.test[TIME_COLUMN].min()
