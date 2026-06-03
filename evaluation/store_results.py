from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_results(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)


def aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    return results.groupby(["unique_id", "model"], as_index=False)[["smape", "mae"]].mean()