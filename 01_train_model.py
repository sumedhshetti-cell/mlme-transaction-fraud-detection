"""Step 01: train and save the fraud-detection model.
"""
from src.train import parse_args, run


if __name__ == "__main__":
    run(parse_args())
