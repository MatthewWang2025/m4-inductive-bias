from __future__ import annotations

import pandas as pd

from ...features.ts_features import stl_components


def deseasonalize_series(series: pd.Series, season_length: int) -> pd.Series:
    trend, _, resid = stl_components(series, season_length)
    return pd.Series(trend + resid, name=series.name)