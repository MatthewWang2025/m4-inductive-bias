from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PatchTSTForecaster:
    input_window: int = 96
    horizon: int = 18
    patch_len: int = 16
    patch_stride: int = 8
    epochs: int = 20
    batch_size: int = 32
    model: object | None = None
    device: str = "cpu"

    def _build_model(self):
        import torch
        from torch import nn

        patch_count = max(1, (self.input_window - self.patch_len) // self.patch_stride + 1)

        class _PatchTST(nn.Module):
            def __init__(self, patch_len: int, patch_count: int, horizon: int):
                super().__init__()
                self.patch_embed = nn.Linear(patch_len, 64)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=64,
                    nhead=4,
                    dim_feedforward=128,
                    dropout=0.1,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.head = nn.Linear(64 * patch_count, horizon)

            def forward(self, x):
                x = self.patch_embed(x)
                x = self.encoder(x)
                x = x.reshape(x.size(0), -1)
                return self.head(x)

        return _PatchTST(self.patch_len, patch_count, self.horizon)

    def _make_windows(self, series: pd.Series):
        import torch

        values = series.astype(float).to_numpy(dtype=np.float32)
        if len(values) < self.input_window + self.horizon:
            raise ValueError("Series is too short for PatchTST training.")

        x_data = []
        y_data = []
        for start in range(0, len(values) - self.input_window - self.horizon + 1):
            context = values[start : start + self.input_window]
            target = values[start + self.input_window : start + self.input_window + self.horizon]
            patches = []
            for patch_start in range(0, self.input_window - self.patch_len + 1, self.patch_stride):
                patches.append(context[patch_start : patch_start + self.patch_len])
            x_data.append(np.stack(patches))
            y_data.append(target)
        return (
            torch.tensor(np.stack(x_data), dtype=torch.float32),
            torch.tensor(np.stack(y_data), dtype=torch.float32),
        )

    def fit(self, series: pd.Series) -> "PatchTSTForecaster":
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[device] model=PatchTST device={self.device}", flush=True)
        x_tensor, y_tensor = self._make_windows(series)
        dataset = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.model = self._build_model().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.L1Loss()

        self.model.train()
        for _ in range(self.epochs):
            for features, target in loader:
                features = features.to(self.device)
                target = target.to(self.device)
                optimizer.zero_grad()
                prediction = self.model(features)
                loss = criterion(prediction, target)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, history: pd.Series) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("PatchTSTForecaster must be fitted before prediction.")
        context = history.astype(float).to_numpy(dtype=np.float32)[-self.input_window :]
        patches = []
        for patch_start in range(0, self.input_window - self.patch_len + 1, self.patch_stride):
            patches.append(context[patch_start : patch_start + self.patch_len])
        batch = torch.tensor(np.stack([patches]), dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(batch).cpu().numpy().reshape(-1)
        return prediction