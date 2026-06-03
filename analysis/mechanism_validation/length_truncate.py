from __future__ import annotations

import pandas as pd


def truncate_series_by_length(series: pd.Series, target_length: int) -> pd.Series:
    if target_length >= len(series):
        return series.reset_index(drop=True)
    return series.iloc[-target_length:].reset_index(drop=True)