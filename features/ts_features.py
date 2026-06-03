from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_variance(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.var(values, ddof=1))


def stl_components(series: pd.Series, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = series.astype(float).to_numpy()
    try:
        from statsmodels.tsa.seasonal import STL

        result = STL(values, period=period, robust=True).fit()
        return result.trend, result.seasonal, result.resid
    except Exception:
        trend = pd.Series(values).rolling(window=max(period, 3), min_periods=1, center=True).mean().to_numpy()
        seasonal = values - trend
        resid = values - trend - seasonal
        return trend, seasonal, resid


def seasonality_strength(series: pd.Series, period: int) -> float:
    _, seasonal, resid = stl_components(series, period)
    denom = _safe_variance(seasonal + resid)
    if denom == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - _safe_variance(resid) / denom)))


def trend_strength(series: pd.Series, period: int) -> float:
    trend, _, resid = stl_components(series, period)
    denom = _safe_variance(trend + resid)
    if denom == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - _safe_variance(resid) / denom)))


def coefficient_of_variation(series: pd.Series) -> float:
    values = series.astype(float).to_numpy()
    mean = float(np.mean(np.abs(values)))
    if mean == 0.0:
        return 0.0
    return float(np.std(values, ddof=1) / mean)


def lag1_autocorrelation(series: pd.Series) -> float:
    if len(series) < 3:
        return 0.0
    return float(pd.Series(series).autocorr(lag=1) or 0.0)


def hurst_exponent(series: pd.Series) -> float:
    values = series.astype(float).to_numpy()
    if len(values) < 20:
        return 0.5
    lags = np.arange(2, min(20, len(values) // 2))
    tau = []
    for lag in lags:
        diffs = values[lag:] - values[:-lag]
        tau.append(np.sqrt(np.std(diffs)))
    valid = np.array(tau) > 0
    if valid.sum() < 2:
        return 0.5
    slope = np.polyfit(np.log(lags[valid]), np.log(np.array(tau)[valid]), 1)[0]
    return float(np.clip(2.0 * slope, 0.0, 1.0))


def arch_lm_pvalue(series: pd.Series) -> float:
    try:
        from statsmodels.stats.diagnostic import het_arch

        _, pvalue, _, _ = het_arch(series.astype(float).to_numpy())
        return float(pvalue)
    except Exception:
        return 1.0


def adf_pvalue(series: pd.Series) -> float:
    try:
        from statsmodels.tsa.stattools import adfuller

        return float(adfuller(series.astype(float).to_numpy(), autolag="AIC")[1])
    except Exception:
        return 1.0