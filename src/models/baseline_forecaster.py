from __future__ import annotations

import torch
from torch import nn


class MLPForecaster(nn.Module):
    def __init__(self, input_window: int, input_dim: int, output_window: int, hidden_dim: int, dropout: float):
        super().__init__()
        in_features = input_window * input_dim
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_window),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_window: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_window),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def build_baseline_model(cfg: dict) -> nn.Module:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    model_type = model_cfg.get("model_type", "mlp").lower()
    if model_type == "mlp":
        return MLPForecaster(
            input_window=data_cfg["input_window"],
            input_dim=model_cfg["input_dim"],
            output_window=data_cfg["output_window"],
            hidden_dim=model_cfg["hidden_dim"],
            dropout=model_cfg["dropout"],
        )
    if model_type == "lstm":
        return LSTMForecaster(
            input_dim=model_cfg["input_dim"],
            output_window=data_cfg["output_window"],
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
        )
    raise ValueError(f"Unknown model_type: {model_type}")
