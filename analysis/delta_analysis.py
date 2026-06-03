from __future__ import annotations

import pandas as pd


def build_delta_table(result_summary: pd.DataFrame, metric: str = "smape") -> pd.DataFrame:
    pivot = result_summary.pivot(index="unique_id", columns="model", values=metric)
    pivot.columns.name = None
    delta = pivot.reset_index()[["unique_id"]].copy()
    if {"ETS", "LightGBM"}.issubset(pivot.columns):
        delta["delta_lgbm_minus_ets"] = (pivot["ETS"] - pivot["LightGBM"]).to_numpy()
    if {"ETS", "PatchTST"}.issubset(pivot.columns):
        delta["delta_patchtst_minus_ets"] = (pivot["ETS"] - pivot["PatchTST"]).to_numpy()
    if {"LightGBM", "PatchTST"}.issubset(pivot.columns):
        delta["delta_patchtst_minus_lgbm"] = (pivot["LightGBM"] - pivot["PatchTST"]).to_numpy()
    return delta.reset_index(drop=True)


def grouped_heatmap_table(feature_table: pd.DataFrame, delta_table: pd.DataFrame, x_col: str, y_col: str, delta_col: str) -> pd.DataFrame:
    merged = feature_table.merge(delta_table, on="unique_id", how="inner")
    if merged.empty or delta_col not in merged.columns:
        return pd.DataFrame()

    x_q = max(1, min(5, merged[x_col].nunique()))
    y_q = max(1, min(5, merged[y_col].nunique()))

    if x_q == 1:
        merged["x_bin"] = "all"
    else:
        merged["x_bin"] = pd.qcut(merged[x_col], q=x_q, duplicates="drop")

    if y_q == 1:
        merged["y_bin"] = "all"
    else:
        merged["y_bin"] = pd.qcut(merged[y_col], q=y_q, duplicates="drop")

    return merged.pivot_table(index="y_bin", columns="x_bin", values=delta_col, aggfunc="mean", observed=False)