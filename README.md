
#Production ML System: Transaction Fraud Detection

This project scores financial transactions for fraud risk. It uses only
information available before a transaction is approved.

## Quick start from Git clone

The large dataset is deliberately not stored in Git. The project downloads the
public source dataset from Kaggle with `kagglehub` instead.

```bash
git clone https://github.com/sumedhshetti-cell/mlme-transaction-fraud-detection.git
cd mlme-transaction-fraud-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 00_download_dataset.py
python 01_train_model.py --data-from-kaggle
```

Dataset source: https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset

You may alternatively download the CSV manually and pass its path with
`--data /path/to/Synthetic_Financial_datasets_log.csv`.

## Data and leakage policy

The target is `isFraud`. The model uses `step`, `type`, `amount`,
`oldbalanceOrg`, and `oldbalanceDest`, plus safe derived ratios and log features.

It intentionally excludes `nameOrig` and `nameDest` (direct identities),
`newbalanceOrig` and `newbalanceDest` (post-transaction outcomes), and
`isFlaggedFraud` (an existing fraud-system alert). This keeps the project
defensible even though the source data is synthetic.

## Run order

Activate the environment first:

```bash
cd "/Users/deboshri/Desktop/MSc_Bits/Trimerster-3/ML_Engineering"
source .venv/bin/activate
```

1. Train and save the selected model:

   ```bash
   python 01_train_model.py --data-from-kaggle --review-rate 0.05
   ```

   For a fast smoke test only, add `--max-rows 250000`. Do not use capped-run
   metrics in the final report.

2. Inspect metrics and report figures:

   ```bash
   python 06_inspect_results.py
   open reports
   ```

3. Start the API after training:

   ```bash
   python 02_run_api.py
   ```

4. In a second terminal, test the running API:

   ```bash
   curl http://127.0.0.1:8000/health
   curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"step":250,"type":"TRANSFER","amount":123.45,"oldbalanceOrg":1000.0,"oldbalanceDest":500.0}'
   ```

5. Benchmark, monitor, and test:

   ```bash
   python 03_benchmark_api.py --requests 200
   python 04_monitor_drift.py --data-from-kaggle --max-rows 100000
   python 05_run_tests.py
   ```

## Deliverables produced

- `artifacts/fraud_pipeline.joblib`: serialized preprocessing and selected model.
- `artifacts/metrics.json`: baseline, candidate comparison, test metrics, and threshold.
- `reports/precision_recall_curve.png`: ranking quality against fraud prevalence.
- `reports/confusion_matrix.png`: manual-review outcome at the selected threshold.

## Operational policy

The model ranks transactions for manual review. It does not automatically block
transactions. `/predict` validates request data and returns HTTP 503 if scoring
fails, so the caller can route the transaction to a manual or rule-based fallback.

# mlme-transaction-fraud-detection
>>>>>>> 6d3eabfbdf19d14b9910f9ee7b8d44ebdbf42d42
