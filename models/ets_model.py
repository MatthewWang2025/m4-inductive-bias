from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.ts_features import stl_components


@dataclass
class ETSForecaster:
    season_length: int = 12
    fitted_model: object | None = None
    fallback_mean: float = 0.0

    def fit(self, series: pd.Series) -> "ETSForecaster":
        values = series.astype(float).reset_index(drop=True)
        self.fallback_mean = float(values.mean()) if len(values) else 0.0
        
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        
        # 根据数据长度决定是否使用季节性和趋势
        seasonal = "add" if len(values) >= 2 * self.season_length else None
        trend = "add" if len(values) >= 6 else None
        
        try:
            self.fitted_model = ExponentialSmoothing(
                values.to_numpy(),
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=self.season_length if seasonal else None,
            ).fit(optimized=True)
        except Exception as e:
            print(f"[ETS] ExponentialSmoothing failed: {e}")
            self.fitted_model = None
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.fitted_model is None:
            return np.full(horizon, self.fallback_mean, dtype=float)
        try:
            forecast = self.fitted_model.forecast(horizon)
            return np.asarray(forecast, dtype=float).reshape(-1)
        except Exception:
            return np.full(horizon, self.fallback_mean, dtype=float)

    def decompose(self, series: pd.Series) -> pd.DataFrame:
        trend, seasonal, resid = stl_components(series, self.season_length)
        return pd.DataFrame({"trend": trend, "seasonal": seasonal, "resid": resid})