"""
models.py — Pydantic request / response schemas for the scoring API.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ------------------------------------------------------------------ request

class TransactionRequest(BaseModel):
    """A single transaction to score."""

    # identifiers (required for velocity lookups; never logged to fraud output)
    customerId:         str   = Field(..., description="Customer identifier")
    cardLast4Digits:    str   = Field(..., description="Last 4 digits of the card")
    merchantName:       str   = Field(..., description="Merchant name")

    # transaction
    transactionDateTime: datetime = Field(..., description="ISO 8601 transaction timestamp")
    # ge=0, not gt=0: zero-value ADDRESS_VERIFICATION checks are real traffic
    # (found by the real-data parity test TC-S30) and are in the training data.
    transactionAmount:   float    = Field(..., ge=0, description="Transaction amount in USD")

    # card
    creditLimit:              float = Field(..., ge=0)
    availableMoney:           float
    currentBalance:           float
    cardPresent:              bool  = False
    expirationDateKeyInMatch: bool  = False
    posOnPremises:            bool  = False
    recurringAuthInd:         bool  = False

    # CVV
    cardCVV:    str = Field("", description="Card CVV")
    enteredCVV: str = Field("", description="Entered CVV")

    # categorical
    merchantCategoryCode: str = ""
    posEntryMode:         str = ""
    posConditionCode:     str = ""
    transactionType:      str = ""
    acqCountry:           str = ""
    merchantCountryCode:  str = ""

    # shadow flag
    shadow: bool = Field(False, description="If true, also score with the shadow model (SHADOW_MODE=request)")


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]


# ------------------------------------------------------------------ response

Decision = Literal["ALLOW", "REVIEW", "PREVENT"]


class ScoreResponse(BaseModel):
    """Scoring result for a single transaction."""

    decision:        Decision
    score_champion:  float = Field(..., ge=0.0, le=1.0,
                                   description="Champion model fraud probability")
    score_challenger: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Shadow model score (only when the request was shadow-scored)"
    )
    model_version:   str
    shadow_model_version: Optional[str] = None
    latency_ms:      float = Field(..., description="End-to-end latency in milliseconds")


class BatchResponse(BaseModel):
    results:     List[ScoreResponse]
    batch_size:  int
    total_ms:    float


class HealthResponse(BaseModel):
    status:        Literal["ok", "degraded"]
    model_version: str
    shadow_model_version: Optional[str] = None
    uptime_s:      float
