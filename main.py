from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hetero_ts_forecast.analysis.delta_analysis import build_delta_table, grouped_heatmap_table
from hetero_ts_forecast.analysis.regression_tree import fit_shallow_regression_tree
from hetero_ts_forecast.analysis.visualize import (
    save_feature_correlation_bar,
    save_feature_delta_grid,
    save_heatmap,
    save_tree_plot,
)
from hetero_ts_forecast.analysis.wilcoxon_test import paired_wilcoxon
from hetero_ts_forecast.config import get_config
from hetero_ts_forecast.data import ensure_series_h5, iter_series_from_h5, list_series_ids
from hetero_ts_forecast.evaluation.rolling_origin import evaluate_models_on_series
from hetero_ts_forecast.evaluation.store_results import aggregate_results, save_results
from hetero_ts_forecast.features.compute_features import compute_feature_row
from hetero_ts_forecast.models import ETSForecaster

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    #try:
        #import torch

        #torch.manual_seed(seed)
        #if torch.cuda.is_available():
            #torch.cuda.manual_seed_all(seed)
    #except ImportError:
        #pass


def build_models(config, include_patchtst: bool = False):
    models = {
        "ETS": lambda: ETSForecaster(season_length=config.season_length),
        #"LightGBM": lambda: LightGBMForecaster(
            #season_length=config.season_length,
            #n_estimators=config.lgbm_estimators,
            #learning_rate=config.lgbm_learning_rate,
            #num_leaves=config.lgbm_num_leaves,
        #),
    }
    if include_patchtst:
        models["PatchTST"] = lambda: PatchTSTForecaster(
            horizon=config.horizon,
            patch_len=config.patch_len,
            patch_stride=config.patch_stride,
            epochs=config.patch_epochs,
            batch_size=config.patch_batch_size,
        )
    return models


def run_analysis_only(config) -> None:
    feature_path = config.result_dir / "feature_table.csv"
    summary_path = config.result_dir / "model_summary.csv"

    if not feature_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Analysis-only mode requires existing files: {feature_path} and {summary_path}"
        )

    feature_table = pd.read_csv(feature_path)
    summary = pd.read_csv(summary_path)
    print(f"[analysis] feature_table={feature_path}", flush=True)
    print(f"[analysis] model_summary={summary_path}", flush=True)

    delta_table = build_delta_table(summary)
    save_results(delta_table, config.result_dir / "delta_table.csv")
    print(f"[save] delta_table={config.result_dir / 'delta_table.csv'}", flush=True)

    merged = feature_table.merge(delta_table, on="unique_id", how="inner")
    if "delta_lgbm_minus_ets" in merged.columns and not merged.empty:
        feature_columns = [column for column in feature_table.columns if column != "unique_id"]
        save_feature_delta_grid(
            merged,
            feature_columns,
            "delta_lgbm_minus_ets",
            config.figure_dir / "feature_delta_grid.png",
        )
        print(f"[save] feature_delta_grid={config.figure_dir / 'feature_delta_grid.png'}", flush=True)
        save_feature_correlation_bar(
            merged,
            feature_columns,
            "delta_lgbm_minus_ets",
            config.figure_dir / "feature_delta_correlation_bar.png",
        )
        print(f"[save] feature_delta_correlation_bar={config.figure_dir / 'feature_delta_correlation_bar.png'}", flush=True)

        heatmap_table = grouped_heatmap_table(feature_table, delta_table, "length", "Fs", "delta_lgbm_minus_ets")
        save_heatmap(heatmap_table, config.figure_dir / "delta_lgbm_vs_ets_heatmap.png", "LightGBM vs ETS Delta")
        if not heatmap_table.empty:
            print(f"[save] heatmap={config.figure_dir / 'delta_lgbm_vs_ets_heatmap.png'}", flush=True)
        tree_frame = merged.dropna(subset=["delta_lgbm_minus_ets"]).reset_index(drop=True)
        if len(tree_frame) >= 2:
            tree_feature_table = tree_frame[feature_table.columns]
            tree_target = tree_frame["delta_lgbm_minus_ets"]
            tree_result = fit_shallow_regression_tree(tree_feature_table, tree_target)
            save_tree_plot(tree_result, config.figure_dir / "delta_regression_tree.png")
            print(f"[save] tree={config.figure_dir / 'delta_regression_tree.png'}", flush=True)
        else:
            print("[skip] regression_tree insufficient non-null delta samples", flush=True)

    stats_rows = []
    available_models = set(summary["model"])
    for model_a, model_b in (("ETS", "LightGBM"), ("ETS", "PatchTST"), ("LightGBM", "PatchTST")):
        if {model_a, model_b}.issubset(available_models):
            try:
                stats_rows.append(paired_wilcoxon(summary, model_a, model_b))
            except ValueError:
                print(f"[skip] wilcoxon models={model_a},{model_b} insufficient paired samples", flush=True)
    if stats_rows:
        pd.DataFrame(stats_rows).to_csv(config.result_dir / "wilcoxon_tests.csv", index=False)
        print(f"[save] wilcoxon_tests={config.result_dir / 'wilcoxon_tests.csv'}", flush=True)


def run_pipeline(
    sample_limit: int | None,
    refresh_data: bool,
    prepare_only: bool = False,
    analysis_only: bool = False,
    include_patchtst: bool = False,
) -> None:
    config = get_config(sample_limit=sample_limit)
    set_seed(config.random_seed)

    h5_path = ensure_series_h5(config.data_dir, refresh=refresh_data)
    print(f"[data] h5_path={h5_path}", flush=True)
    if prepare_only:
        print(f"Prepared H5 dataset at: {h5_path}")
        return

    if analysis_only:
        run_analysis_only(config)
        return

    selected_ids = list_series_ids(h5_path)
    if config.sample_limit is not None:
        selected_ids = selected_ids[: config.sample_limit]
    model_builders = build_models(config, include_patchtst=include_patchtst)
    print(
        f"[run] total_selected_series={len(selected_ids)} models={','.join(model_builders.keys())} horizon={config.horizon} mode={'full' if include_patchtst else 'quick'}",
        flush=True,
    )
    if include_patchtst:
        try:
            import torch

            print(f"[device] torch_cuda_available={torch.cuda.is_available()}", flush=True)
            if torch.cuda.is_available():
                print(f"[device] torch_cuda_name={torch.cuda.get_device_name(0)}", flush=True)
        except Exception:
            print("[device] torch_cuda_status=unavailable", flush=True)

    feature_rows = []
    all_results = []
    for series_index, (unique_id, series) in enumerate(iter_series_from_h5(h5_path, selected_ids), start=1):
        print(
            f"[series] {series_index}/{len(selected_ids)} unique_id={unique_id} length={len(series)}",
            flush=True,
        )
        feature_rows.append(compute_feature_row(unique_id, series, season_length=config.season_length))
        series_results = evaluate_models_on_series(
            unique_id=unique_id,
            series=series,
            model_builders=model_builders,
            horizon=config.horizon,
            initial_window_ratio=config.initial_window_ratio,
            rolling_step=config.rolling_step,
            min_patchtst_length=config.min_patchtst_length,
        )
        all_results.append(series_results)
        print(f"[series-done] unique_id={unique_id} result_rows={len(series_results)}", flush=True)

    feature_table = pd.DataFrame(feature_rows)
    feature_output = config.result_dir / "feature_table.csv"
    feature_table.to_csv(feature_output, index=False)
    print(f"[save] feature_table={feature_output}", flush=True)

    results = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    save_results(results, config.result_dir / "rolling_origin_results.csv")
    print(f"[save] rolling_origin_results={config.result_dir / 'rolling_origin_results.csv'}", flush=True)

    summary = aggregate_results(results) if not results.empty else pd.DataFrame()
    save_results(summary, config.result_dir / "model_summary.csv")
    print(f"[save] model_summary={config.result_dir / 'model_summary.csv'}", flush=True)

    if summary.empty:
        return

    run_analysis_only(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Heterogeneous time-series forecasting framework.")
    parser.add_argument("--sample-limit", type=int, default=200, help="Limit the number of M4 Monthly series for debugging.")
    parser.add_argument("--refresh-data", action="store_true", help="Force re-download of the M4 Monthly dataset.")
    parser.add_argument("--prepare-only", action="store_true", help="Only build the H5 series store and exit.")
    parser.add_argument("--analysis-only", action="store_true", help="Reuse existing results to regenerate analysis tables and figures without retraining.")
    parser.add_argument("--include-patchtst", action="store_true", help="Include PatchTST in training. By default quick mode only runs ETS and LightGBM.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        sample_limit=args.sample_limit,
        refresh_data=args.refresh_data,
        prepare_only=args.prepare_only,
        analysis_only=args.analysis_only,
        include_patchtst=args.include_patchtst,
    )