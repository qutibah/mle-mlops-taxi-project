"""Replay real taxi trips against the running API to populate monitoring data.

Examples:
    uv run python -m src.send_requests                       # baseline: January 2024 trips
    uv run python -m src.send_requests --distance-factor 3   # deliberately shifted batch
"""

import click
import requests

from src.preprocess import FEATURES, download_data, load_data, preprocess


@click.command()
@click.option("--n", default=500, show_default=True, help="Number of trips to send.")
@click.option("--year", default=2024, show_default=True)
@click.option("--month", default=1, show_default=True)
@click.option("--color", default="green", show_default=True)
@click.option(
    "--distance-factor", default=1.0, show_default=True,
    help="Multiply trip_distance to simulate drift (1.0 = real data).",
)
@click.option("--seed", default=1, show_default=True)
@click.option("--url", default="http://127.0.0.1:8000/predict", show_default=True)
def main(n, year, month, color, distance_factor, seed, url):
    df = preprocess(load_data(download_data(year, month, color)))
    trips = df[FEATURES].sample(n=n, random_state=seed)
    trips["trip_distance"] = (trips["trip_distance"] * distance_factor).clip(0.1, 100).round(2)

    durations = []
    with requests.Session() as session:
        for i, trip in enumerate(trips.to_dict(orient="records"), start=1):
            payload = {
                "PULocationID": int(trip["PULocationID"]),
                "DOLocationID": int(trip["DOLocationID"]),
                "trip_distance": float(trip["trip_distance"]),
            }
            response = session.post(url, json=payload, timeout=5)
            response.raise_for_status()
            durations.append(response.json()["predicted_duration_minutes"])
            if i % 50 == 0:
                print(f"sent {i}/{n}")

    mean = sum(durations) / len(durations)
    print(f"Sent {n} trips ({color} {year}-{month:02d}, distance x{distance_factor}); "
          f"mean predicted duration {mean:.1f} min")


if __name__ == "__main__":
    main()
