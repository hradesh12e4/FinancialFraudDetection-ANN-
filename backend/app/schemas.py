from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from fraud.config import FEATURES


def _finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("must be a finite number")
    return v


_fields = {
    "Time": (float, Field(..., ge=0, description="Seconds since the first transaction in the source dataset")),
    "Amount": (float, Field(..., ge=0, description="Transaction amount")),
    **{f"V{i}": (float, Field(..., description=f"Anonymized PCA component {i}")) for i in range(1, 29)},
}

_TransactionBase = create_model(
    "_TransactionBase", __config__=ConfigDict(extra="forbid"), **{k: _fields[k] for k in FEATURES}
)


class Transaction(_TransactionBase):  # type: ignore[misc, valid-type]
    """Complete 30-feature vector. Unknown fields (including Class) are rejected."""

    @model_validator(mode="after")
    def _all_finite(self):
        for k in FEATURES:
            _finite(getattr(self, k))
        return self

    def vector(self) -> list[float]:
        return [float(getattr(self, k)) for k in FEATURES]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    transaction: Transaction
    model_id: str | None = None
    log: bool = True


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    transactions: list[Transaction] = Field(..., min_length=1)
    model_id: str | None = None
    log: bool = False


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    id: int | None = None
    model_id: str
    risk_score: float = Field(description="Raw model output in [0, 1]; ranks risk, not a probability")
    calibrated_probability: float | None = Field(
        None, description="Validation-calibrated fraud probability under the dataset's class prior; null when "
                          "the model has no validated calibrator")
    risk_level: Literal["low", "review", "high"]
    flagged: bool
    alert_threshold: float
    review_threshold: float


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    transaction: Transaction | None = None
    transaction_id: int | None = None
    model_id: str | None = None
    top_k: int = Field(10, ge=1, le=30)

    @model_validator(mode="after")
    def _one_of(self):
        if (self.transaction is None) == (self.transaction_id is None):
            raise ValueError("provide exactly one of transaction or transaction_id")
        return self


class ThresholdConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_id: str | None = None
    alert_threshold: float | None = Field(None, gt=0, lt=1)
    review_threshold: float | None = Field(None, gt=0, lt=1)
    reset_to_validated: bool = False

    @field_validator("alert_threshold", "review_threshold")
    @classmethod
    def _f(cls, v):
        return v if v is None else _finite(v)


class ReviewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review_status: Literal["unreviewed", "confirmed_fraud", "legitimate", "escalated"]
    analyst_note: str | None = Field(None, max_length=2000)
