from __future__ import annotations

from typing import Callable, Dict

import pandas as pd

from .metrics import mae, smape


def evaluate_models_on_series(
    unique_id: str,
    series: pd.Series,
    model_builders: Dict[str, Callable[[], object]],
    horizon: int,
    initial_window_ratio: float,
    rolling_step: int,
    min_patchtst_length: int,
) -> pd.DataFrame:
    records = []
    initial_window = max(24, int(len(series) * initial_window_ratio))
    max_origin = len(series) - horizon
    origin_values = list(range(initial_window, max_origin + 1, rolling_step))
    total_origins = len(origin_values)
    patchtst_skipped = False
    for origin_index, origin in enumerate(origin_values, start=1):
        train_series = series.iloc[:origin].reset_index(drop=True)
        future = series.iloc[origin : origin + horizon].reset_index(drop=True)
        for model_name, builder in model_builders.items():
            if model_name == "PatchTST" and len(train_series) < min_patchtst_length:
                if not patchtst_skipped:
                    print(
                        f"[skip] series={unique_id} model=PatchTST train_length={len(train_series)} < min_patchtst_length={min_patchtst_length}",
                        flush=True,
                    )
                    patchtst_skipped = True
                continue
            print(
                f"[train] series={unique_id} origin={origin_index}/{total_origins} train_length={len(train_series)} horizon={horizon} model={model_name}",
                flush=True,
            )
            model = builder()
            model.fit(train_series)
            if model_name == "LightGBM":
                forecast = model.predict(train_series, horizon)
            elif model_name == "PatchTST":
                forecast = model.predict(train_series)
            else:
                forecast = model.predict(horizon)
            current_smape = smape(future.to_numpy(), forecast)
            current_mae = mae(future.to_numpy(), forecast)
            print(
                f"[done]  series={unique_id} origin={origin_index}/{total_origins} model={model_name} smape={current_smape:.6f} mae={current_mae:.6f}",
                flush=True,
            )
            records.append(
                {
                    "unique_id": unique_id,
                    "origin": origin,
                    "model": model_name,
                    "smape": current_smape,
                    "mae": current_mae,
                }
            )
    return pd.DataFrame(records)