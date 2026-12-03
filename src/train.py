import json
import logging
import os
from pathlib import Path

import click
import joblib
import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.preprocess import FEATURES, TARGET, download_data, load_data, preprocess

logging.getLogger("mlflow.utils").setLevel(logging.WARNING)

EXPERIMENT_NAME = "green-taxi-monitoring"
MODEL_NAME = "green-taxi-ride-duration"


def split_data(df, test_size=0.2, random_state=42):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train):
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)
    return pipeline


def evaluate_model(pipeline, X_test, y_test) -> float:
    y_pred = pipeline.predict(X_test.to_dict(orient="records"))
    return root_mean_squared_error(y_test, y_pred)


def save_model(pipeline, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)


def register_model(model_info, run_id: str) -> None:
    client = MlflowClient()
    try:
        client.create_registered_model(
            name=MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    mv = client.create_model_version(
        name=MODEL_NAME,
        source=model_info.model_uri,
        model_id=model_info.model_id,
        run_id=run_id,
    )
    client.set_registered_model_alias(name=MODEL_NAME, version=mv.version, alias="production")
    print(f"Registered {MODEL_NAME} version {mv.version} as 'production'")


@click.command()
@click.option("--year", default=2024, show_default=True)
@click.option("--month", default=1, show_default=True)
@click.option("--color", default="green", show_default=True)
@click.option("--model-path", default="models/model.joblib", show_default=True)
def main(year, month, color, model_path):
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    data_path = download_data(year, month, color)
    df = preprocess(load_data(data_path))
    X_train, X_test, y_train, y_test = split_data(df)

    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "developer": "Qutibah",
                "dataset": f"{color}-taxi",
                "year": year,
                "month": month,
            }
        )
        mlflow.log_params(
            {
                "features": ",".join(FEATURES),
                "target": TARGET,
                "test_size": 0.2,
                "random_state": 42,
                "n_rows": len(df),
            }
        )

        pipeline = train_model(X_train, y_train)
        rmse = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metric("rmse", rmse)
        print(f"RMSE: {rmse:.4f}")

        Path("reports").mkdir(exist_ok=True)
        Path("reports/train_metrics.json").write_text(json.dumps({"rmse": rmse}, indent=2))

        save_model(pipeline, Path(model_path))
        print(f"Model saved to {model_path}")

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        register_model(model_info, run.info.run_id)


if __name__ == "__main__":
    main()
