"""Step 06: print a compact, report-friendly summary after training."""
from __future__ import annotations

import json
from pathlib import Path


if __name__ == "__main__":
    path = Path("artifacts/metrics.json")
    if not path.exists():
        raise SystemExit("No metrics file found. Run 01_train_model.py first.")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    test = metrics["test"]
    print(f"Selected model: {metrics['selected_model']}")
    print(f"Selection metric: {metrics['model_selection_metric']}")
    print(f"Review capacity: {metrics['review_capacity']:.1%}")
    print(f"Test PR-AUC: {test['pr_auc']:.4f}")
    print(f"Test ROC-AUC: {test['roc_auc']:.4f}")
    print(f"Precision / Recall: {test['precision']:.4f} / {test['recall']:.4f}")
    print(f"Alerts: {test['alerts']:,} ({test['alert_rate']:.2%})")
    print(f"TP={test['true_positives']:,}, FP={test['false_positives']:,}, "
          f"TN={test['true_negatives']:,}, FN={test['false_negatives']:,}")
    print("Figures:")
    for figure in metrics["report_figures"]:
        print(f"- {figure}")
