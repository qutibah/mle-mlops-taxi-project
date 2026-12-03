# Step 5 – Monitoring: explanation

## What was added

| File | Purpose |
|---|---|
| `src/api.py` (updated) | New `/metrics` endpoint for Prometheus: request counts by status, response time, the trip distances coming in, and the predicted durations. Every prediction is also saved to `monitoring/requests.csv` for Evidently. |
| `src/send_requests.py` | Sends 500 real January 2024 trips to the API. `--distance-factor 3` sends a deliberately changed batch, which is the assignment's bonus idea. |
| `src/monitor.py` | Builds an Evidently HTML drift report comparing the training data with the logged requests (inputs and predictions). |
| `Dockerfile`, `docker-compose.yaml` | Run the API, Prometheus and Grafana together. |
| `monitoring/` | Prometheus config and a Grafana dashboard with 8 panels: predictions served, error rate, average prediction, average distance, request rate, response time, predictions over time, and distance over time. |
| `src/check_api.py` (updated) | Also checks `/metrics` and the request log. CI runs it automatically. |

## Drift results (Evidently)

| Batch | Drifted columns | Detail |
|---|---|---|
| Real data | **0 of 4** | no drift, as expected (`trip_distance` 0.038, `prediction` 0.039) |
| Distance ×3 | **2 of 4** | `trip_distance` (2.08) and `prediction` (1.91) drift; the pickup (0.19) and drop-off (0.24) zones don't |

Results from the Docker run (500 requests per batch, reference = 5,000 training trips). Mean predicted duration went from 13.5 min to 26.8 min.

## Drift settings

The pickup and drop-off zones have about 250 possible values. With only a few hundred requests, random sampling alone made them look "drifted" even on unchanged data (Jensen-Shannon distance 0.2–0.3). Their drift threshold is raised to 0.4 so they only count as drifted when they really change. The two numeric columns (`trip_distance`, `prediction`) keep Evidently's default threshold of 0.1.
