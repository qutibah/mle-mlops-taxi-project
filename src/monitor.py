"""Evidently drift report: training data (reference) vs. logged API requests (current).

Examples:
    uv run python -m src.monitor                  # all logged requests
    uv run python -m src.monitor --last 200       # only the most recent batch
    uv run python -m src.monitor --last 500 --retrain-on-drift
        # start the GitHub Actions training workflow if enough columns drifted
"""

import shutil
import subprocess
from pathlib import Path

import click
import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.preprocess import FEATURES, download_data, load_data, preprocess

ROOT_DIR = Path(__file__).resolve().parents[1]
REQUEST_LOG_PATH = ROOT_DIR / "monitoring" / "requests.csv"
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
REPORT_DIR = ROOT_DIR / "monitoring" / "reports"

COLUMNS = FEATURES + ["prediction"]
DEFINITION = DataDefinition(
    numerical_columns=["trip_distance", "prediction"],
    categorical_columns=["PULocationID", "DOLocationID"],
)
# Location IDs have ~250 categories: with a few hundred requests, sampling noise
# alone gives Jensen-Shannon distances of 0.2-0.3, so the default 0.1 threshold
# flags drift on unchanged data. Numeric columns keep Evidently's default 0.1.
THRESHOLDS = {"PULocationID": 0.4, "DOLocationID": 0.4}
TRAIN_WORKFLOW = "train.yaml"


def reference_data(n: int, seed: int) -> pd.DataFrame:
    """Training-month trips plus the served model's predictions on them."""
    df = preprocess(load_data(download_data()))[FEATURES].sample(n=n, random_state=seed)
    model = joblib.load(MODEL_PATH)
    df["prediction"] = model.predict(df.to_dict(orient="records")).round(2)
    return df[COLUMNS]


def current_data(last: int | None) -> pd.DataFrame:
    """Logged API requests (inputs and predictions)."""
    if not REQUEST_LOG_PATH.exists():
        raise click.ClickException(
            f"No request log at {REQUEST_LOG_PATH}. Send requests to the API first "
            "(uv run python -m src.send_requests)."
        )
    df = pd.read_csv(REQUEST_LOG_PATH)
    if last:
        df = df.tail(last)
    if len(df) < 30:
        raise click.ClickException(f"Only {len(df)} logged requests; send at least 30.")
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(str)
    return df[COLUMNS]


def trigger_retraining(reason: str, ref: str) -> None:
    """Start the training workflow on GitHub Actions (needs the gh CLI, logged in)."""
    cmd = ["gh", "workflow", "run", TRAIN_WORKFLOW, "--ref", ref, "-f", f"reason={reason}"]
    if shutil.which("gh") is None:
        raise click.ClickException(
            "GitHub CLI (gh) not found. Install it or start the workflow by hand:\n  "
            + " ".join(cmd[:-1]) + f' "{cmd[-1]}"'
        )
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise click.ClickException(f"Could not start the workflow: {result.stderr.strip()}")
    print(f"Started the '{TRAIN_WORKFLOW}' workflow on '{ref}'. "
          "Follow it with: gh run list --workflow " + TRAIN_WORKFLOW)


@click.command()
@click.option("--last", type=int, default=None, help="Use only the last N logged requests.")
@click.option("--reference-size", default=5000, show_default=True)
@click.option("--name", default="drift_report", show_default=True, help="Report file name.")
@click.option("--seed", default=42, show_default=True)
@click.option("--retrain-on-drift", is_flag=True,
              help="Start the GitHub Actions training workflow if drift is detected.")
@click.option("--drift-share", default=0.5, show_default=True,
              help="Share of drifted columns that counts as drift (0-1).")
@click.option("--ref", default="main", show_default=True,
              help="Branch to run the training workflow on.")
def main(last, reference_size, name, seed, retrain_on_drift, drift_share, ref):
    reference = Dataset.from_pandas(reference_data(reference_size, seed), data_definition=DEFINITION)
    current = Dataset.from_pandas(current_data(last), data_definition=DEFINITION)

    report = Report(metrics=[DataDriftPreset(per_column_threshold=THRESHOLDS), DataSummaryPreset()])
    snapshot = report.run(current_data=current, reference_data=reference)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{name}.html"
    snapshot.save_html(str(path))

    share = 0.0
    for metric in snapshot.dict()["metrics"]:
        metric_name, value = metric["metric_name"], metric["value"]
        if metric_name.startswith("DriftedColumnsCount"):
            share = value["share"]
            print(f"Drifted columns: {int(value['count'])} of {len(COLUMNS)} "
                  f"(share {share:.0%})")
        elif metric_name.startswith("ValueDrift"):
            print(f"  {metric_name}: {value:.4f}")
    print(f"Report written to {path}")

    if share < drift_share:
        print(f"No retraining needed: drift share {share:.0%} is below {drift_share:.0%}.")
        return
    print(f"Drift detected: share {share:.0%} reaches the {drift_share:.0%} limit.")
    if retrain_on_drift:
        trigger_retraining(f"Evidently report '{name}': {share:.0%} of columns drifted", ref)
    else:
        print("Run again with --retrain-on-drift to start retraining.")


if __name__ == "__main__":
    main()
