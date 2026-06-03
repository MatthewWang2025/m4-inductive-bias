from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..features.lgbm_feature_engineering import build_lgbm_frame, make_recursive_feature_row
from .ets_model import ETSForecaster


def smape_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-6
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))


@dataclass
class LightGBMForecaster:
    season_length: int = 12
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    model: object | None = None
    feature_columns: list[str] = field(default_factory=list)

    def _build_model(self) -> object:
        try:
            import lightgbm as lgb

            return lgb.LGBMRegressor(
                objective="regression",
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                verbose=-1,
            )
        except ImportError:
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(n_estimators=200, random_state=42)

    def fit(self, series: pd.Series) -> "LightGBMForecaster":
        ets = ETSForecaster(season_length=self.season_length).fit(series)
        components = ets.decompose(series)
        frame = build_lgbm_frame(series, season_length=self.season_length, ets_components=components)
        if frame.empty:
            raise ValueError("Not enough data to fit LightGBM forecaster.")
        x_train = frame.drop(columns=["y"])
        y_train = frame["y"]
        self.feature_columns = list(x_train.columns)
        self.model = self._build_model()
        self.model.fit(x_train, y_train)
        return self

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMForecaster must be fitted before prediction.")

        values = history.astype(float).reset_index(drop=True).copy()
        forecasts = []
        for _ in range(horizon):
            feature_row = make_recursive_feature_row(values, season_length=self.season_length)
            feature_row = feature_row.reindex(columns=self.feature_columns, fill_value=0.0)
            next_value = float(self.model.predict(feature_row)[0])
            forecasts.append(next_value)
            values.loc[len(values)] = next_value
        return np.asarray(forecasts, dtype=float)