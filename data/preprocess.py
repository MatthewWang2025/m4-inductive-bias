from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator

import h5py
import numpy as np
import pandas as pd


def clean_series_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned = cleaned.dropna(subset=["unique_id", "timestamp", "value"])
    cleaned["value"] = pd.to_numeric(cleaned["value"], errors="coerce")
    cleaned = cleaned.dropna(subset=["value"])
    cleaned = cleaned.sort_values(["unique_id", "timestamp"]).reset_index(drop=True)
    return cleaned


def frame_to_series_dict(frame: pd.DataFrame) -> Dict[str, pd.Series]:
    series_dict: Dict[str, pd.Series] = {}
    for unique_id, group in frame.groupby("unique_id"):
        values = group["value"].astype(float).reset_index(drop=True)
        series_dict[str(unique_id)] = pd.Series(values.to_numpy(dtype=np.float64), name=str(unique_id))
    return series_dict


def series_h5_path(data_dir: Path) -> Path:
    return data_dir / "m4_monthly_series.h5"


def build_series_h5(frame: pd.DataFrame, h5_path: Path) -> Path:
    cleaned = clean_series_frame(frame)
    temp_path = h5_path.with_suffix(".tmp.h5")
    temp_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(temp_path, "w") as h5_file:
        series_group = h5_file.create_group("series")
        unique_ids: list[str] = []
        for unique_id, group in cleaned.groupby("unique_id", sort=True):
            values = group["value"].to_numpy(dtype=np.float64)
            dataset = series_group.create_dataset(str(unique_id), data=values, compression="gzip")
            dataset.attrs["length"] = len(values)
            unique_ids.append(str(unique_id))
        h5_file.create_dataset("unique_ids", data=np.asarray(unique_ids, dtype="S"))

    temp_path.replace(h5_path)
    return h5_path


def ensure_series_h5(data_dir: Path, refresh: bool = False) -> Path:
    h5_path = series_h5_path(data_dir)
    if h5_path.exists() and not refresh:
        return h5_path

    from .download_m4 import load_m4_monthly

    train_df, _ = load_m4_monthly(data_dir, refresh=refresh)
    return build_series_h5(train_df, h5_path)


def list_series_ids(h5_path: Path) -> list[str]:
    with h5py.File(h5_path, "r") as h5_file:
        return [value.decode("utf-8") for value in h5_file["unique_ids"][...].tolist()]


def load_series_by_id(h5_path: Path, unique_id: str) -> pd.Series:
    with h5py.File(h5_path, "r") as h5_file:
        values = h5_file["series"][unique_id][...]
    return pd.Series(np.asarray(values, dtype=np.float64), name=str(unique_id))


def iter_series_from_h5(h5_path: Path, unique_ids: Iterable[str] | None = None) -> Iterator[tuple[str, pd.Series]]:
    with h5py.File(h5_path, "r") as h5_file:
        ids = list(unique_ids) if unique_ids is not None else [value.decode("utf-8") for value in h5_file["unique_ids"][...].tolist()]
        for unique_id in ids:
            values = h5_file["series"][unique_id][...]
            yield unique_id, pd.Series(np.asarray(values, dtype=np.float64), name=str(unique_id))


def trim_series(series: pd.Series, min_length: int) -> pd.Series:
    if len(series) < min_length:
        raise ValueError(f"Series {series.name} shorter than required min_length={min_length}")
    return series.iloc[-min_length:].reset_index(drop=True)