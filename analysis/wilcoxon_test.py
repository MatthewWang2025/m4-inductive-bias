from __future__ import annotations

import pandas as pd


def paired_wilcoxon(result_summary: pd.DataFrame, model_a: str, model_b: str, metric: str = "smape") -> dict:
    from scipy.stats import wilcoxon

    pivot = result_summary.pivot(index="unique_id", columns="model", values=metric).dropna()
    stat, pvalue = wilcoxon(pivot[model_a], pivot[model_b])
    return {"model_a": model_a, "model_b": model_b, "statistic": float(stat), "pvalue": float(pvalue)}