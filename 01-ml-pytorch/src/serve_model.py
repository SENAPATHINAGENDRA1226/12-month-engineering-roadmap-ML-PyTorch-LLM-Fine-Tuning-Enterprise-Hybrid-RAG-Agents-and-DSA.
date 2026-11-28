"""Minimal typed prediction API; replace the placeholder with a trained model."""

import logging
import time
from collections.abc import Sequence
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="Model Prediction API", version="0.1.0")


class PredictionRequest(BaseModel):
    features: list[float] = Field(min_length=1)


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    latency_ms: float


class BinaryClassifier(Protocol):
    def predict_proba(
        self, features: list[list[float]]
    ) -> Sequence[Sequence[float]]: ...


model: BinaryClassifier | None = None


def configure_model(classifier: BinaryClassifier) -> None:
    global model
    model = classifier


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    started_at = time.perf_counter()
    try:
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="No model is configured. Load a trained model before serving.",
            )
        probabilities = model.predict_proba([request.features])
        if not probabilities or len(probabilities[0]) != 2:
            raise HTTPException(
                status_code=500,
                detail="The configured model must return two class probabilities.",
            )
        probability = float(probabilities[0][1])
        return PredictionResponse(
            prediction=int(probability >= 0.5),
            probability=probability,
            latency_ms=(time.perf_counter() - started_at) * 1_000,
        )
    finally:
        logger.info(
            "prediction latency_ms=%.2f",
            (time.perf_counter() - started_at) * 1_000,
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
