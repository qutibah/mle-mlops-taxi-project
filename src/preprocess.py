from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"
DATA_DIR = Path("data")


def download_data(year: int = 2024, month: int = 1, color: str = "green",
                  data_dir: Path = DATA_DIR) -> Path:
    """Download the taxi parquet file if it is not already there."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{color}_tripdata_{year}-{month:02d}.parquet"
    if not path.exists():
        url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{path.name}"
        urlretrieve(url, path)
    return path


def load_data(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute duration, remove outliers, treat location IDs as categories."""
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[(df[TARGET] >= 1) & (df[TARGET] <= 60)]
    df = df[df["trip_distance"].between(0.1, 100)].copy()
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(str)
    return df[FEATURES + [TARGET]]


if __name__ == "__main__":
    path = download_data()
    print(f"Data ready at {path}")