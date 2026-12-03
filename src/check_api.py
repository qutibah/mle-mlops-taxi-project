"""Smoke test for the prediction API (runs in-process, no server needed)."""

from fastapi.testclient import TestClient

from src.api import app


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

    print(f"API smoke test passed: example trip -> {minutes} minutes")


if __name__ == "__main__":
    main()
