"""Prediction API for the green taxi trip-duration model.

The model replays completed trips: `trip_distance` is the taximeter distance
measured during the trip, not an estimate available at pickup.
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "model.joblib"))
METRICS_PATH = ROOT_DIR / "reports" / "train_metrics.json"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once, when the API starts."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `uv run dvc repro` first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    state["train_rmse"] = (
        json.loads(METRICS_PATH.read_text()).get("rmse") if METRICS_PATH.exists() else None
    )
    yield
    state.clear()


app = FastAPI(
    title="Green Taxi Trip Duration API",
    version="1.0.0",
    description="Predicts the duration (minutes) of a completed NYC green taxi trip.",
    lifespan=lifespan,
)


class TripRequest(BaseModel):
    """One completed taxi trip."""

    PULocationID: int = Field(..., ge=1, le=265, description="Pickup TLC zone ID", examples=[74])
    DOLocationID: int = Field(..., ge=1, le=265, description="Drop-off TLC zone ID", examples=[75])
    trip_distance: float = Field(
        ..., ge=0.1, le=100, allow_inf_nan=False,
        description="Taximeter distance in miles", examples=[1.6],
    )


class PredictionResponse(BaseModel):
    predicted_duration_minutes: float


@app.get("/health")
def health() -> dict:
    """Liveness check: is the API up and the model loaded?"""
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info() -> dict:
    """Describe the model being served."""
    return {
        "model_file": MODEL_PATH.name,
        "features": ["PULocationID", "DOLocationID", "trip_distance"],
        "target": "duration (minutes)",
        "train_rmse": state.get("train_rmse"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(trip: TripRequest) -> PredictionResponse:
    """Predict the trip duration in minutes."""
    # Same preprocessing as training: location IDs are categories (strings).
    features = {
        "PULocationID": str(trip.PULocationID),
        "DOLocationID": str(trip.DOLocationID),
        "trip_distance": trip.trip_distance,
    }
    try:
        prediction = float(state["model"].predict([features])[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    return PredictionResponse(predicted_duration_minutes=round(prediction, 2))
