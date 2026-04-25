
from __future__ import annotations

import torch
from torch import nn


class VTAConditionalForecaster(nn.Module):
    """
    Lightweight implementation of the paper's joint conditional training idea.

    The model produces:
    - unconditional forecast y_uncond = f(X, null-condition)
    - conditional forecast y_cond = f(X, reasoning attributes c)

    During training, c is randomly replaced with the unconditional identifier
    with probability p_uncond, similar to classifier-free guidance.
    """

    def __init__(
        self,
        input_window: int,
        input_dim: int,
        reasoning_dim: int,
        output_window: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()

        self.input_window = input_window
        self.input_dim = input_dim
        self.reasoning_dim = reasoning_dim
        self.output_window = output_window

        x_dim = input_window * input_dim

        self.time_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(x_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.condition_encoder = nn.Sequential(
            nn.Linear(reasoning_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_window),
        )

    def forward(self, X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        time_feat = self.time_encoder(X)
        cond_feat = self.condition_encoder(C)
        feat = torch.cat([time_feat, cond_feat], dim=-1)
        return self.head(feat)

    @torch.no_grad()
    def guided_forecast(self, X: torch.Tensor, C: torch.Tensor, guidance_scale: float) -> torch.Tensor:
        null_C = torch.zeros_like(C)
        y_uncond = self.forward(X, null_C)
        y_cond = self.forward(X, C)
        return y_uncond + guidance_scale * (y_cond - y_uncond)


def build_vta_model(cfg: dict) -> VTAConditionalForecaster:
    return VTAConditionalForecaster(
        input_window=cfg["data"]["input_window"],
        input_dim=cfg["model"]["input_dim"],
        reasoning_dim=cfg["vta"]["reasoning_feature_dim"],
        output_window=cfg["data"]["output_window"],
        hidden_dim=cfg["vta"]["hidden_dim"],
        dropout=cfg["vta"]["dropout"],
    )
