import asyncio
import random
from enum import Enum

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    high = "High"
    medium = "Medium"
    low = "Low"


class PredictRequest(BaseModel):
    sequence: str = Field(..., min_length=1, description="DNA sequence with A/T/C/G only")


class PredictResponse(BaseModel):
    expression_value: float
    risk_level: RiskLevel
    sequence_length: int


app = FastAPI(title="Gene Expression Mock API", version="0.1.0")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    sequence = payload.sequence.strip().upper()
    if not sequence:
        raise HTTPException(status_code=400, detail="Sequence cannot be empty.")

    invalid_chars = set(sequence) - {"A", "T", "C", "G"}
    if invalid_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sequence characters: {''.join(sorted(invalid_chars))}. Allowed: A,T,C,G.",
        )

    await asyncio.sleep(2)

    expression_value = round(random.uniform(0, 10), 2)
    if expression_value >= 7:
        risk_level = RiskLevel.high
    elif expression_value >= 3:
        risk_level = RiskLevel.medium
    else:
        risk_level = RiskLevel.low

    return PredictResponse(
        expression_value=expression_value,
        risk_level=risk_level,
        sequence_length=len(sequence),
    )
