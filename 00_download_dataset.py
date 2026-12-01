"""Step 00: download the public Kaggle dataset and show its local cache path.
"""
from src.dataset_download import KAGGLE_DATASET, download_transaction_csv


if __name__ == "__main__":
    csv_path = download_transaction_csv()
    print(f"Downloaded Kaggle dataset: {KAGGLE_DATASET}")
    print(f"Transaction CSV ready at: {csv_path}")
    print("Next: python 01_train_model.py --data-from-kaggle")
