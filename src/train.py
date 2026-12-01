"""Train, compare, evaluate, and serialize fraud-scoring candidates."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ml-engineering-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.dataset_download import download_transaction_csv
from src.data_pipeline import (CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, TIME_COLUMN,
                               feature_frame, load_transactions, temporal_split)


def make_linear_pipeline() -> Pipeline:
    """Interpretable class-weighted logistic-regression candidate."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
    ])
    return Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ])),
        ("model", LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)),
    ])


def make_tree_pipeline() -> Pipeline:
    """Non-linear candidate with categorical splits and class balancing."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    categorical_mask = [False] * len(NUMERIC_FEATURES) + [True] * len(CATEGORICAL_FEATURES)
    return Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ], sparse_threshold=0)),
        ("model", HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            categorical_features=categorical_mask, class_weight="balanced", random_state=42,
        )),
    ])


def threshold_at_review_capacity(probabilities: np.ndarray, review_rate: float) -> float:
    """Set an alert threshold for the fraction humans can review."""
    if not 0 < review_rate <= 1:
        raise ValueError("review_rate must be in (0, 1].")
    # ``higher`` prevents interpolation from producing a threshold below the
    # intended quantile, which would exceed review capacity unnecessarily.
    return float(np.quantile(probabilities, 1 - review_rate, method="higher"))


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "fraud_rate": float(np.mean(y_true)), "alert_rate": float(np.mean(predicted)),
        "alerts": int(predicted.sum()), "true_positives": int(tp), "false_positives": int(fp),
        "true_negatives": int(tn), "false_negatives": int(fn),
    }


def save_evidence(y_true: np.ndarray, probabilities: np.ndarray, threshold: float, directory: Path) -> None:
    """Save compact report-ready evaluation figures; test labels are used only here."""
    directory.mkdir(parents=True, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label="selected model")
    plt.axhline(float(np.mean(y_true)), linestyle="--", color="gray", label="no-skill prevalence")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
    plt.legend(); plt.tight_layout(); plt.savefig(directory / "precision_recall_curve.png", dpi=160); plt.close()
    display = ConfusionMatrixDisplay(confusion_matrix(y_true, probabilities >= threshold, labels=[0, 1]), display_labels=["legitimate", "fraud"])
    display.plot(values_format=",", colorbar=False)
    plt.title("Test Confusion Matrix at Review Capacity")
    plt.tight_layout(); plt.savefig(directory / "confusion_matrix.png", dpi=160); plt.close()


def run(args: argparse.Namespace) -> None:
    data_path = download_transaction_csv() if args.data_from_kaggle else Path(args.data)
    print(f"Loading data from: {data_path}")
    frame = load_transactions(data_path, args.max_rows)
    split = temporal_split(frame, args.train_fraction, args.validation_fraction)
    x_train, y_train = feature_frame(split.train), split.train[TARGET]
    x_valid, y_valid = feature_frame(split.validation), split.validation[TARGET]
    x_test, y_test = feature_frame(split.test), split.test[TARGET]
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    baseline_valid_pr_auc = average_precision_score(y_valid, baseline.predict_proba(x_valid)[:, 1])
    candidates = {"logistic_regression": make_linear_pipeline(), "hist_gradient_boosting": make_tree_pipeline()}
    candidate_metrics, fitted = {}, {}
    for name, pipeline in candidates.items():
        print(f"Training {name}...")
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_valid)[:, 1]
        threshold = threshold_at_review_capacity(probabilities, args.review_rate)
        candidate_metrics[name] = evaluate(y_valid.to_numpy(), probabilities, threshold) | {"threshold": threshold}
        fitted[name] = pipeline
    selected_name = max(candidate_metrics, key=lambda name: candidate_metrics[name]["pr_auc"])
    selected, threshold = fitted[selected_name], float(candidate_metrics[selected_name]["threshold"])
    test_probabilities = selected.predict_proba(x_test)[:, 1]
    test_metrics = evaluate(y_test.to_numpy(), test_probabilities, threshold)
    reports_dir = Path(args.reports_dir)
    save_evidence(y_test.to_numpy(), test_probabilities, threshold, reports_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": selected, "model_name": selected_name, "threshold": threshold, "review_rate": args.review_rate,
        "feature_names": FEATURES, "training_rows": len(split.train),
        "time_range": {"train_start_step": int(split.train[TIME_COLUMN].min()), "train_end_step": int(split.train[TIME_COLUMN].max())},
    }
    joblib.dump(artifact, output)
    metrics = {
        "baseline_validation_pr_auc": float(baseline_valid_pr_auc), "model_selection_metric": "validation PR-AUC",
        "selected_model": selected_name, "review_capacity": args.review_rate,
        "validation_candidates": candidate_metrics, "test": test_metrics, "threshold": threshold,
        "rows": {"train": len(split.train), "validation": len(split.validation), "test": len(split.test)},
        "leakage_exclusions": ["nameOrig", "nameDest", "newbalanceOrig", "newbalanceDest", "isFlaggedFraud"],
        "report_figures": [str(reports_dir / "precision_recall_curve.png"), str(reports_dir / "confusion_matrix.png")],
    }
    metrics_path = output.with_name("metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved selected model to {output} and metrics to {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="Synthetic_Financial_datasets_log.csv",
                        help="Path to a local CSV. Ignored when --data-from-kaggle is used.")
    parser.add_argument("--data-from-kaggle", action="store_true",
                        help="Download the configured public Kaggle dataset, then train from its cached CSV.")
    parser.add_argument("--output", default="artifacts/fraud_pipeline.joblib")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--max-rows", type=int, default=None, help="Development-only row cap; omit for final evidence.")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--review-rate", type=float, default=0.05, help="Maximum fraction routed to manual review.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
