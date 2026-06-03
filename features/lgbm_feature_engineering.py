from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _rolling_slope(values: pd.Series) -> float:
    x = np.arange(len(values), dtype=float)
    y = values.to_numpy(dtype=float)
    if len(values) <= 1:
        return 0.0
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def build_lgbm_frame(
    series: pd.Series,
    season_length: int,
    lags: Optional[Iterable[int]] = None,
    ets_components: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    lags = list(lags or [1, 2, 3, 6, 12, 18])
    frame = pd.DataFrame({"y": series.astype(float).reset_index(drop=True)})
    for lag in lags:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in (3, 6, 12):
        frame[f"roll_mean_{window}"] = frame["y"].shift(1).rolling(window).mean()
        frame[f"roll_std_{window}"] = frame["y"].shift(1).rolling(window).std()
        frame[f"roll_slope_{window}"] = frame["y"].shift(1).rolling(window).apply(_rolling_slope, raw=False)

    frame["month_sin"] = np.sin(2 * np.pi * frame.index / season_length)
    frame["month_cos"] = np.cos(2 * np.pi * frame.index / season_length)

    if ets_components is not None:
        for column in ("trend", "seasonal", "resid"):
            if column in ets_components.columns:
                frame[f"ets_{column}"] = ets_components[column].reset_index(drop=True)

    return frame.dropna().reset_index(drop=True)


def make_recursive_feature_row(history: pd.Series, season_length: int) -> pd.DataFrame:
    frame = build_lgbm_frame(history, season_length=season_length)
    if frame.empty:
        raise ValueError("Not enough history to build LightGBM features.")
    return frame.tail(1).drop(columns=["y"])