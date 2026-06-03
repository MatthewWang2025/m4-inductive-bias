from __future__ import annotations

import pandas as pd


def add_rolling_volatility_features(frame: pd.DataFrame, column: str = "y") -> pd.DataFrame:
    enriched = frame.copy()
    for window in (3, 6, 12):
        enriched[f"volatility_{window}"] = enriched[column].shift(1).rolling(window).std()
    return enriched