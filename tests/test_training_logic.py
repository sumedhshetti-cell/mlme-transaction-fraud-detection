import numpy as np

from src.train import threshold_at_review_capacity


def test_review_capacity_threshold_selects_upper_tail():
    probabilities = np.arange(100, dtype=float) / 100
    threshold = threshold_at_review_capacity(probabilities, 0.10)
    assert threshold == 0.9
    assert (probabilities >= threshold).mean() == 0.10
