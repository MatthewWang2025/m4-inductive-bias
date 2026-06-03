from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class AppConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    data_dir: Path = field(init=False)
    output_dir: Path = field(init=False)
    result_dir: Path = field(init=False)
    figure_dir: Path = field(init=False)
    random_seed: int = 42
    freq: str = "M"
    season_length: int = 12
    horizon: int = 18
    initial_window_ratio: float = 0.6
    rolling_step: int = 1
    min_patchtst_length: int = 300
    sample_limit: Optional[int] = 200
    patch_len: int = 16
    patch_stride: int = 8
    patch_epochs: int = 20
    patch_batch_size: int = 32
    lgbm_num_leaves: int = 31
    lgbm_learning_rate: float = 0.05
    lgbm_estimators: int = 200

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "data" / "raw"
        self.output_dir = self.project_root / "outputs"
        self.result_dir = self.output_dir / "results"
        self.figure_dir = self.output_dir / "figures"

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.result_dir, self.figure_dir):
            path.mkdir(parents=True, exist_ok=True)


def get_config(sample_limit: Optional[int] = None) -> AppConfig:
    config = AppConfig(sample_limit=sample_limit)
    config.ensure_directories()
    return config