"""Smoke test for the prediction API (runs in-process, no server needed)."""

import os
import tempfile
from pathlib import Path

# Keep the smoke test's requests out of the real monitoring log.
TMP_LOG = Path(tempfile.mkdtemp()) / "requests.csv"
os.environ["REQUEST_LOG_PATH"] = str(TMP_LOG)

from fastapi.testclient import TestClient  # noqa: E402

from src.api import app  # noqa: E402


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json()["model_loaded"] is True

        response = client.post(
            "/predict",
            json={"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.6},
        )
        assert response.status_code == 200, response.text
        minutes = response.json()["predicted_duration_minutes"]
        assert 0 < minutes < 120, minutes

        invalid = client.post("/predict", json={"PULocationID": 74, "trip_distance": -1})
        assert invalid.status_code == 422, invalid.text

        metrics = client.get("/metrics").text
        assert "taxi_api_requests_total" in metrics
        assert "taxi_predicted_duration_minutes_count 1.0" in metrics

        assert len(TMP_LOG.read_text().strip().splitlines()) == 2  # header + 1 row

    print(f"API smoke test passed: example trip -> {minutes} minutes")


if __name__ == "__main__":
    main()
