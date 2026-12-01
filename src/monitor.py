"""Small, dependency-light feature drift utilities for batch monitoring."""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import ks_2samp

from src.dataset_download import download_transaction_csv
from src.data_pipeline import NUMERIC_FEATURES, load_transactions


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if not len(reference) or not len(current):
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    expected, _ = np.histogram(reference, bins=edges)
    actual, _ = np.histogram(current, bins=edges)
    expected = np.maximum(expected / expected.sum(), 1e-6)
    actual = np.maximum(actual / actual.sum(), 1e-6)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def run(args: argparse.Namespace) -> None:
    if args.data_from_kaggle:
        data_path = download_transaction_csv()
        reference_path = current_path = data_path
        print(f"Monitoring Kaggle data against itself: {data_path}")
    else:
        if not args.reference or not args.current:
            raise ValueError("Provide --reference and --current, or use --data-from-kaggle for a smoke test.")
        reference_path, current_path = args.reference, args.current
    reference = load_transactions(reference_path, args.max_rows)
    current = load_transactions(current_path, args.max_rows)
    results = {}
    for feature in NUMERIC_FEATURES:
        ref = reference[feature].to_numpy(dtype=float)
        cur = current[feature].to_numpy(dtype=float)
        valid_ref, valid_cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        ks = ks_2samp(valid_ref, valid_cur) if len(valid_ref) and len(valid_cur) else None
        psi = population_stability_index(ref, cur)
        results[feature] = {
            "psi": psi,
            "ks_statistic": None if ks is None else float(ks.statistic),
            "ks_pvalue": None if ks is None else float(ks.pvalue),
            "alert": bool(psi >= args.psi_threshold),
        }
    print(json.dumps({"psi_alert_threshold": args.psi_threshold, "features": results}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", help="Reference CSV, normally the training-period data.")
    parser.add_argument("--current", help="Current CSV to compare with the reference.")
    parser.add_argument("--data-from-kaggle", action="store_true",
                        help="Download the project dataset and compare it with itself as a smoke test.")
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
