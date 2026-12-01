from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionRequest(BaseModel):
    """Pre-approval transaction fields; identities and post-state are excluded."""
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1, le=10_000)
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount: float = Field(ge=0, le=10_000_000)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    fraud_probability: float
    decision: Literal["review", "approve"]
    model_threshold: float
