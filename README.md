# MLOps Project

Use this repository as a **template** for your MLOps project. You will turn a notebook-based taxi trip-duration model into a reproducible MLOps workflow. You version training data with DVC, track runs with MLflow, automate training with GitHub Actions, serve predictions through an API, and monitor the system with Evidently, Prometheus, and Grafana.

The training notebook is included so you can start from the model used in the monitoring lesson. Keep your project small and use pull requests in your own repository to track your work, even when working alone.

## Learning Objectives

By the end of this repository, you should be able to:

- Convert notebook experimentation into reusable training code.
- Automate retraining with GitHub Actions.
- Version training data and model artifacts with DVC and MLflow.
- Serve a trained model through an API.
- Monitor model behavior, data quality and operational metrics with an observability stack.

## Learning Path

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Assignment brief, deliverables, and suggested milestones. |
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied taxi training notebook to refactor into reusable Python code. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**solution/README.md**](solution/README.md) | Optional reference workflow using Iris, DVC, MLflow, FastAPI, and monitoring. |
| [**solution/src**](solution/src/) | Data preparation, training, API, and report scripts for the reference solution. |
| [**solution/monitoring**](solution/monitoring/) | Prometheus configuration and provisioned Grafana dashboard. |
| [**solution/docker-compose.yaml**](solution/docker-compose.yaml) | The three-service reference stack. |
| [**.github/workflows/reference-solution.yaml**](.github/workflows/reference-solution.yaml) | Existing workflow that validates the reference pipeline and API. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file shared by the notebook and reference solution. |

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb). The Iris solution illustrates the operational workflow; it is not a replacement for refactoring your taxi model.

## Project Flow

```mermaid
flowchart TD
    A["Training data"] --> B["DVC versioning"]
    B --> C["GitHub Actions training job"]
    C --> D["MLflow run tracking"]
    C --> E["Trained model artifact"]
    E --> F["Prediction API"]
    F --> G["Prometheus metrics"]
    F --> H["Evidently monitoring"]
    G --> I["Grafana dashboards"]
    H --> J["HTML drift report"]
```

## Local Data Services

The notebook uses a local MLflow SQLite tracking store. The reference solution provides an API, Prometheus, and Grafana through Docker Compose:

| Service | Local URL |
|---|---|
| Notebook MLflow UI (when started) | <http://127.0.0.1:5000> |
| Reference prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana | <http://127.0.0.1:3000> |

Grafana's initial local login is `admin` / `admin`. These services and default credentials are for local learning, not public deployment. Follow [solution/README.md](solution/README.md) to start the reference stack.

## Prerequisites

- **Docker Desktop**: required for the reference monitoring stack and for validating a containerized project. Follow the [installation instructions](https://docs.docker.com/get-docker/) if you do not have it yet. Make sure it is **installed and running** before starting the containers.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

Rebuild existing Docker images with `--pull --no-cache` after this update
to refresh their system certificates and dependencies.

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-mlops-project`.

### 1. Use This Repository as a Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This project uses Python 3.13. The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The notebook and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Keep the default local tracking URI for the taxi notebook. The Iris reference solution manages its own tracking store in `solution/mlflow.db`.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the kernel.

Run the notebook from the project root. Python commands use `uv run`, so the environment is selected automatically; no manual activation is needed.

## Project Progress

### Step 1 – Training code outside the notebook

The notebook logic now lives in reusable modules:

| File | Purpose |
|---|---|
| [`src/preprocess.py`](src/preprocess.py) | Downloads the green taxi parquet file, computes `duration`, removes outliers, and selects the features `PULocationID`, `DOLocationID`, `trip_distance`. |
| [`src/train.py`](src/train.py) | Splits the data, trains a `DictVectorizer` + `LinearRegression` pipeline, evaluates RMSE, saves `models/model.joblib`, and logs the run to MLflow. |

Train directly with:

```bash
uv run python -m src.train --year 2024 --month 1 --color green
```

> [!NOTE]
> `trip_distance` is the taximeter distance measured during the trip, so this model replays completed trips; it is not a pickup-time prediction.

### Step 2 – Data and experiment tracking

**DVC** versions the training data and pipeline. [`dvc.yaml`](dvc.yaml) defines two stages:

| Stage | Command | Output |
|---|---|---|
| `prepare_data` | `python -m src.preprocess` | `data/green_tripdata_2024-01.parquet` |
| `train_model` | `python -m src.train` | `models/model.joblib`, `reports/train_metrics.json` |

[`dvc.lock`](dvc.lock) records the hashes of every dependency and output, so the pipeline is only re-run when code, data or locked dependencies change:

```bash
uv run dvc repro      # run (or skip) stages
uv run dvc metrics show
```

**MLflow** tracks every training run in the `green-taxi-monitoring` experiment (local store `sqlite:///mlflow.db`). Each run logs its parameters, the `rmse` metric, tags and the model, and registers it as `green-taxi-ride-duration` with the `production` alias pointing to the latest version.

| Metric | Value |
|---|---|
| RMSE (test split, minutes) | 5.07 |

Open the UI with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

**Training runs** in the experiment:

![MLflow runs](assets/mlflow-runs.png)

**Run details** – parameters, metric and logged model:

![MLflow run detail](assets/mlflow-run-detail.png)

**Logged model**:

![MLflow logged model](assets/mlflow-model.png)

**Model registry** – four versions, `production` alias on the latest:

![MLflow model registry](assets/mlflow-registry.png)

### Step 3 – Automated training with GitHub Actions

[`.github/workflows/train.yaml`](.github/workflows/train.yaml) retrains the model in CI. It runs on pull requests and pushes to `main` that change training code, data versions or dependencies, and on demand via **Actions → Train taxi model → Run workflow**.

| Step | What happens |
|---|---|
| Install | uv 0.13.5, Python 3.13 from `.python-version`, `uv sync --locked` |
| Train | `uv run dvc repro` downloads the data, trains the model and logs the run to MLflow |
| Data check | Fails if the downloaded data's MD5 differs from the version recorded in `dvc.lock` |
| Report | RMSE is written to the run summary with `dvc metrics show --md` |
| Artifacts | `model.joblib`, `train_metrics.json`, `mlflow.db` and `mlruns/` are uploaded for 14 days |

The CI run reproduced the local result exactly (RMSE 5.06885), confirming that the locked dependencies and versioned data give the same model on a clean machine.

**Successful workflow run** with the training metrics summary:

![GitHub Actions run](assets/ci-run.png)

**Uploaded artifact** containing the model and MLflow store:

![GitHub Actions artifact](assets/ci-artifacts.png)

### Step 4 – Prediction API

[`src/api.py`](src/api.py) serves the trained model with FastAPI. The model is loaded once at startup from `models/model.joblib` (override with the `MODEL_PATH` environment variable).

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check, reports whether the model is loaded |
| `GET /model-info` | Features, target and training RMSE of the served model |
| `POST /predict` | Predicts the duration in minutes of one completed trip |

Request schema (validated by Pydantic, invalid input returns `422`):

| Field | Type | Allowed range |
|---|---|---|
| `PULocationID` | int | 1–265 (TLC pickup zone) |
| `DOLocationID` | int | 1–265 (TLC drop-off zone) |
| `trip_distance` | float | 0.1–100 miles (taximeter distance, same filter as training) |

Start the API and open the Swagger UI at <http://127.0.0.1:8000/docs>:

```bash
uv run uvicorn src.api:app --port 8000
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.6}'
```

```json
{"predicted_duration_minutes": 10.06}
```

[`src/check_api.py`](src/check_api.py) is a smoke test for `/health`, a valid prediction and an invalid request. It runs in the GitHub Actions workflow after training:

```bash
uv run python -m src.check_api
```

**Swagger UI** – example request and response:

![Prediction API Swagger UI](assets/api-docs.png)

### Step 5 – Monitoring

The API now reports live metrics to Prometheus and Grafana, and Evidently checks the incoming requests for data drift.

| File | Purpose |
|---|---|
| [`src/api.py`](src/api.py) (updated) | New `GET /metrics` endpoint for Prometheus: request count by status, response time, the trip distances sent in and the predicted durations. Every prediction is also saved to `monitoring/requests.csv` for Evidently. |
| [`src/send_requests.py`](src/send_requests.py) | Sends 500 real January 2024 green taxi trips to the API. `--distance-factor 3` multiplies every distance by 3 to simulate drift. |
| [`src/monitor.py`](src/monitor.py) | Builds an Evidently drift report that compares 5,000 training trips (reference) with the logged requests (current), inputs and predictions. |
| [`Dockerfile`](Dockerfile), [`docker-compose.yaml`](docker-compose.yaml) | Run the API, Prometheus and Grafana together. |
| [`monitoring/`](monitoring/) | Prometheus config (collects `/metrics` every 5 s) and a Grafana data source and dashboard that load automatically. |
| [`src/check_api.py`](src/check_api.py) (updated) | Also checks `/metrics` and the request log. CI runs it after training. |

Start the stack (needs `models/model.joblib` and `reports/` from training):

```bash
docker compose up -d --build
```

| Service | URL |
|---|---|
| Prediction API | <http://localhost:8000/docs> |
| Prometheus | <http://localhost:9090/targets> |
| Grafana (login `admin` / `admin`) | <http://localhost:3000>, dashboard **Green Taxi Prediction API** |

Send a normal batch and a changed batch, and make a drift report after each one:

```bash
uv run python -m src.send_requests
uv run python -m src.monitor --last 500 --name baseline
uv run python -m src.send_requests --distance-factor 3
uv run python -m src.monitor --last 500 --name shifted
```

The reports are written to `monitoring/reports/` (ignored by git, like `monitoring/requests.csv`).

**Drift results** (500 requests per batch, reference = 5,000 training trips):

| Batch | Drifted columns | `trip_distance` | `prediction` | `PULocationID` | `DOLocationID` |
|---|---|---|---|---|---|
| Real data | **0 of 4** | 0.038 | 0.039 | 0.187 | 0.240 |
| Distance ×3 | **2 of 4** | **2.078** | **1.908** | 0.187 | 0.240 |

The numeric columns use the Wasserstein distance with Evidently's default threshold of 0.1. The pickup and drop-off zones use the Jensen-Shannon distance with a threshold raised to 0.4. They have about 250 possible values, so with only a few hundred requests random sampling alone gives distances of 0.2–0.3 even on unchanged data. With the ×3 batch the mean predicted duration went from 13.5 to 26.8 minutes.

**Prometheus** – the API target is up:

![Prometheus targets](assets/prometheus-targets.png)

**Grafana** – the jump in trip distance and predicted duration during the ×3 batch:

![Grafana dashboard](assets/grafana-dashboard.png)

**Evidently** – real data, no drift:

![Evidently report, real data](assets/evidently-baseline.png)

**Evidently** – distance ×3, drift detected:

![Evidently report, distance x3](assets/evidently-shifted.png)

A PDF summary of this step is in [`docs/step5-monitoring.pdf`](docs/step5-monitoring.pdf).

### Bonus – Retraining on data drift

`src/monitor.py` can start retraining when the drift report finds enough drift. The training workflow already has a manual trigger (`workflow_dispatch`), so the script starts it with the GitHub CLI:

```bash
uv run python -m src.monitor --last 500 --name shifted --retrain-on-drift
```

| Option | Default | Meaning |
|---|---|---|
| `--retrain-on-drift` | off | Start the workflow when drift is detected. Without it, the script only reports whether retraining is needed. |
| `--drift-share` | `0.5` | Drift counts as detected when at least this share of the 4 columns drifted. |
| `--ref` | `main` | Branch the workflow runs on. |

With the results above, the real-data batch (0 of 4 columns) does not start retraining. The ×3 batch (2 of 4, share 50%) does. The workflow run shows the reason in its summary, for example *Evidently report 'shifted': 50% of columns drifted*. This needs `gh` installed and logged in (`gh auth login`).

**Retraining run started by drift** – the ×3 batch started the workflow on `main` (`workflow_dispatch`). The summary shows the reason and the new training RMSE (5.06885):

![Retraining run started by data drift](assets/retrain-on-drift.png)

> [!NOTE]
> The pipeline always trains on January 2024 data, so a run started this way rebuilds the same model. In a real setup the retraining run would use newer data, such as the requests logged in `monitoring/requests.csv` or the latest month of trips.

## References & Further Reading

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): Version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): Register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): Compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): Understand metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): Load data sources and dashboards from version-controlled files.
