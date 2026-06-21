"""FastAPI application for support ticket triage."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.inference import IntentPredictor


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000, examples=["My USDT deposit on TRC20 has not arrived. TxID is abc123."])


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    entities: dict[str, Any]
    recommended_route: str
    explanation: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = IntentPredictor()
    yield


app = FastAPI(
    title="Support Ticket Intent & IE API",
    version="1.0.0",
    description="Intent classification and rule-based entity extraction for crypto exchange support tickets.",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model": request.app.state.predictor.model_path.name}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> dict[str, Any]:
    return request.app.state.predictor.predict(payload.text)

