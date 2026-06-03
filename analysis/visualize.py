from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def save_heatmap(table: pd.DataFrame, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    if table.empty:
        return

    cleaned = table.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if cleaned.empty:
        return

    plt.figure(figsize=(10, 6))
    sns.heatmap(cleaned, cmap="coolwarm", center=0.0)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_tree_plot(tree_result, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    plt.figure(figsize=(18, 10))
    plot_tree(tree_result.model, feature_names=tree_result.feature_columns, filled=True, rounded=True)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_feature_delta_grid(merged: pd.DataFrame, feature_columns: list[str], delta_col: str, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    if merged.empty or delta_col not in merged.columns:
        return

    plot_frame = merged.dropna(subset=[delta_col]).copy()
    if plot_frame.empty:
        return

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for axis, feature in zip(axes, feature_columns):
        feature_frame = plot_frame.dropna(subset=[feature])
        if feature_frame.empty:
            axis.set_visible(False)
            continue
        axis.scatter(feature_frame[feature], feature_frame[delta_col], alpha=0.7, s=28)
        axis.axhline(0.0, color="tab:red", linestyle="--", linewidth=1)
        if feature_frame[feature].nunique() > 1 and len(feature_frame) >= 2:
            x_values = feature_frame[feature].to_numpy(dtype=float)
            y_values = feature_frame[delta_col].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x_values, y_values, 1)
            x_line = np.linspace(x_values.min(), x_values.max(), 100)
            y_line = slope * x_line + intercept
            axis.plot(x_line, y_line, color="tab:blue", linewidth=1.5)
        axis.set_title(feature)
        axis.set_xlabel(feature)
        axis.set_ylabel(delta_col)

    for axis in axes[len(feature_columns) :]:
        axis.set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_feature_correlation_bar(merged: pd.DataFrame, feature_columns: list[str], delta_col: str, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    if merged.empty or delta_col not in merged.columns:
        return

    rows = []
    for feature in feature_columns:
        feature_frame = merged[[feature, delta_col]].dropna()
        if len(feature_frame) < 2 or feature_frame[feature].nunique() < 2:
            continue
        corr = feature_frame[feature].corr(feature_frame[delta_col], method="spearman")
        rows.append({"feature": feature, "spearman_corr": corr})

    corr_frame = pd.DataFrame(rows)
    if corr_frame.empty:
        return

    corr_frame = corr_frame.sort_values("spearman_corr")
    plt.figure(figsize=(10, 6))
    plt.barh(corr_frame["feature"], corr_frame["spearman_corr"], color="steelblue")
    plt.axvline(0.0, color="tab:red", linestyle="--", linewidth=1)
    plt.xlabel("Spearman correlation with delta")
    plt.ylabel("Feature")
    plt.title("Feature-Delta Correlations")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()