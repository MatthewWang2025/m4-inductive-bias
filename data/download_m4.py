from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


M4_MONTHLY_FILES = {
    "Monthly-train.csv": [
        "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Monthly-train.csv",
        "https://cdn.jsdelivr.net/gh/Mcompetitions/M4-methods@master/Dataset/Train/Monthly-train.csv",
    ],
}

OPTIONAL_M4_MONTHLY_FILES = {
    "Monthly-test.csv": [
        "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Monthly-test.csv",
        "https://cdn.jsdelivr.net/gh/Mcompetitions/M4-methods@master/Dataset/Test/Monthly-test.csv",
    ],
    "M4-info.csv": [
        "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/M4-info.csv",
        "https://cdn.jsdelivr.net/gh/Mcompetitions/M4-methods@master/Dataset/M4-info.csv",
    ],
}


def _dataset_dir(data_dir: Path) -> Path:
    return data_dir / "m4" / "datasets"


def _download_file(target_path: Path, urls: Iterable[str], retries: int = 3, timeout: int = 60) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urlopen(request, timeout=timeout) as response:
                    target_path.write_bytes(response.read())
                return
            except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(attempt)
    raise RuntimeError(f"Failed to download {target_path.name}.") from last_error


def _ensure_monthly_source_files(data_dir: Path) -> Path:
    dataset_dir = _dataset_dir(data_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for name, urls in M4_MONTHLY_FILES.items():
        file_path = dataset_dir / name
        if not file_path.exists():
            _download_file(file_path, urls)
    for name, urls in OPTIONAL_M4_MONTHLY_FILES.items():
        file_path = dataset_dir / name
        if not file_path.exists():
            try:
                _download_file(file_path, urls)
            except Exception:
                pass
    return dataset_dir


def _read_m4_wide_csv(file_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(file_path)
    frame.columns = ["unique_id"] + list(range(1, frame.shape[1]))
    frame = frame.melt(id_vars=["unique_id"], var_name="timestamp", value_name="value")
    frame = frame.dropna(subset=["value"])
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce").astype(int)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["value"]).sort_values(["unique_id", "timestamp"]).reset_index(drop=True)


def _load_from_local_m4_csvs(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dataset_dir = _ensure_monthly_source_files(data_dir)
    train_df = _read_m4_wide_csv(dataset_dir / "Monthly-train.csv")
    test_path = dataset_dir / "Monthly-test.csv"
    if not test_path.exists():
        return train_df, pd.DataFrame(columns=["unique_id", "timestamp", "value"])
    test_df = _read_m4_wide_csv(test_path)

    train_lengths = train_df.groupby("unique_id", as_index=False)["timestamp"].max()
    train_lengths = train_lengths.rename(columns={"timestamp": "train_length"})
    test_df = test_df.merge(train_lengths, on="unique_id", how="left")
    test_df["timestamp"] = test_df["timestamp"] + test_df["train_length"].fillna(0).astype(int)
    test_df = test_df.drop(columns=["train_length"])
    return train_df, test_df


def download_m4_monthly(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _load_from_local_m4_csvs(data_dir)
    except Exception as exc:
        dataset_dir = _dataset_dir(data_dir)
        missing = [name for name in M4_MONTHLY_FILES if not (dataset_dir / name).exists()]
        missing_str = ", ".join(missing) if missing else "Monthly-train.csv"
        raise RuntimeError(
            "Failed to prepare M4 Monthly source files. "
            f"You can manually place {missing_str} into {dataset_dir}."
        ) from exc


def load_m4_monthly(data_dir: Path, refresh: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = data_dir / "m4_monthly_train.csv"
    test_path = data_dir / "m4_monthly_test.csv"
    if refresh or not train_path.exists() or not test_path.exists():
        train_df, test_df = download_m4_monthly(data_dir)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        return train_df, test_df
    return pd.read_csv(train_path), pd.read_csv(test_path)