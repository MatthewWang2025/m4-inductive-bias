from __future__ import annotations

from typing import Dict

import pandas as pd

from .ts_features import (
    adf_pvalue,
    arch_lm_pvalue,
    coefficient_of_variation,
    hurst_exponent,
    lag1_autocorrelation,
    seasonality_strength,
    trend_strength,
)


def compute_feature_row(unique_id: str, series: pd.Series, season_length: int) -> dict:
    return {
        "unique_id": unique_id,
        "length": len(series),
        "Fs": seasonality_strength(series, season_length),
        "Ft": trend_strength(series, season_length),
        "CV": coefficient_of_variation(series),
        "ACF1": lag1_autocorrelation(series),
        "Hurst": hurst_exponent(series),
        "ARCH": arch_lm_pvalue(series),
        "ADF": adf_pvalue(series),
    }


def compute_feature_table(series_dict: Dict[str, pd.Series], season_length: int) -> pd.DataFrame:
    rows = []
    for unique_id, series in series_dict.items():
        rows.append(compute_feature_row(unique_id, series, season_length))
    return pd.DataFrame(rows)