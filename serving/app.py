"""FastAPI application for low-latency transaction scoring."""
from __future__ import annotations

import os
import time
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import PredictionResponse, TransactionRequest
from src.data_pipeline import feature_frame, prepare_frame

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/fraud_pipeline.joblib")
app = FastAPI(title="Fraud Scoring API", version="1.0.0")


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}. Run src.train first.") from exc


@app.get("/health")
def health() -> dict[str, str]:
    try:
        load_artifact()
        return {"status": "ok"}
    except RuntimeError as exc:
        return {"status": "degraded", "detail": str(exc)}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest) -> PredictionResponse:
    started = time.perf_counter()
    try:
        artifact = load_artifact()
        row = pd.DataFrame([transaction.model_dump()])
        prepared = prepare_frame(row, require_target=False)
        probability = float(artifact["pipeline"].predict_proba(feature_frame(prepared))[:, 1][0])
        threshold = float(artifact["threshold"])
        response = PredictionResponse(
            fraud_probability=round(probability, 6),
            decision="review" if probability >= threshold else "approve",
            model_threshold=threshold,
        )
        return response
    except Exception as exc:
        # Do not return a silent default prediction. The caller can route this
        # explicit failure to a manual-review or rule-based fallback.
        raise HTTPException(status_code=503, detail="Scoring unavailable; route to fallback review.") from exc
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        # Replace with structured logging / metrics export in deployment.
        print(f"prediction_latency_ms={elapsed_ms:.3f}")

