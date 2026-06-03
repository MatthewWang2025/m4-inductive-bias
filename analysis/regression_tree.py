from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class RegressionTreeResult:
    model: object
    feature_columns: list[str]


def fit_shallow_regression_tree(feature_table: pd.DataFrame, target: pd.Series, max_depth: int = 3) -> RegressionTreeResult:
    from sklearn.tree import DecisionTreeRegressor

    feature_columns = [column for column in feature_table.columns if column != "unique_id"]
    model = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=500, random_state=42)
    model.fit(feature_table[feature_columns], target)
    return RegressionTreeResult(model=model, feature_columns=feature_columns)