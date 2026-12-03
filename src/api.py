"""Prediction API for the green taxi trip-duration model.

The model replays completed trips: `trip_distance` is the taximeter distance
measured during the trip, not an estimate available at pickup.

Monitoring:
- `/metrics` exposes Prometheus metrics (traffic, latency, inputs, predictions).
- Every prediction is appended to a CSV request log for Evidently drift reports.
"""

import csv
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import joblib
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "model.joblib"))
METRICS_PATH = ROOT_DIR / "reports" / "train_metrics.json"
REQUEST_LOG_PATH = Path(
    os.getenv("REQUEST_LOG_PATH", ROOT_DIR / "monitoring" / "requests.csv")
)
LOG_COLUMNS = ["timestamp", "PULocationID", "DOLocationID", "trip_distance", "prediction"]

# --- Prometheus metrics ------------------------------------------------------
HTTP_REQUESTS = Counter(
    "taxi_api_requests_total",
    "HTTP requests handled by the API.",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "taxi_api_request_latency_seconds",
    "HTTP request latency in seconds.",
    ["path"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
PREDICTED_DURATION = Histogram(
    "taxi_predicted_duration_minutes",
    "Predicted trip duration in minutes (model output).",
    buckets=(2, 5, 10, 15, 20, 30, 45, 60, 90),
)
INPUT_TRIP_DISTANCE = Histogram(
    "taxi_input_trip_distance_miles",
    "trip_distance received in prediction requests (model input).",
    buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 50, 100),
)

state: dict = {}
log_lock = threading.Lock()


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
    version="1.1.0",
    description="Predicts the duration (minutes) of a completed NYC green taxi trip.",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count every request and time it, labelled by path and status code."""
    start = perf_counter()
    response = await call_next(request)
    path = request.url.path
    HTTP_LATENCY.labels(path=path).observe(perf_counter() - start)
    HTTP_REQUESTS.labels(method=request.method, path=path, status=response.status_code).inc()
    return response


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


def log_request(trip: TripRequest, prediction: float) -> None:
    """Append one row to the request log used by the Evidently report."""
    row = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "PULocationID": trip.PULocationID,
        "DOLocationID": trip.DOLocationID,
        "trip_distance": trip.trip_distance,
        "prediction": prediction,
    }
    with log_lock:
        REQUEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_file = not REQUEST_LOG_PATH.exists()
        with REQUEST_LOG_PATH.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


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


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus metrics in text format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
        prediction = round(float(state["model"].predict([features])[0]), 2)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    INPUT_TRIP_DISTANCE.observe(trip.trip_distance)
    PREDICTED_DURATION.observe(prediction)
    log_request(trip, prediction)
    return PredictionResponse(predicted_duration_minutes=prediction)
