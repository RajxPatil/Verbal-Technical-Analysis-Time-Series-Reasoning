
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.conditional_forecaster import build_vta_model
from src.training.conditional_dataset import ConditionalWindowDataset
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.metrics import mse, mae


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    y_true_all, y_uncond_all, y_cond_all = [], [], []

    for X, C, y, _has_reasoning in loader:
        X = X.to(device)
        C = C.to(device)
        y = y.to(device)

        null_C = torch.zeros_like(C)
        y_uncond = model(X, null_C)
        y_cond = model(X, C)

        y_true_all.append(y.cpu().numpy())
        y_uncond_all.append(y_uncond.cpu().numpy())
        y_cond_all.append(y_cond.cpu().numpy())

    return (
        np.concatenate(y_true_all),
        np.concatenate(y_uncond_all),
        np.concatenate(y_cond_all),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["project"].get("device", "auto"))

    dataset = ConditionalWindowDataset(Path(cfg["data"]["processed_dir"]) / f"conditional_{args.split}.npz")
    loader = DataLoader(dataset, batch_size=cfg["vta"]["batch_size"], shuffle=False)

    model = build_vta_model(cfg).to(device)
    checkpoint_path = Path(cfg["vta"]["save_dir"]) / "best_vta.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_uncond, y_cond = collect_predictions(model, loader, device)

    scales = cfg.get("phase5", {}).get("guidance_scales", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0])

    rows = []
    for s in scales:
        y_guided = y_uncond + float(s) * (y_cond - y_uncond)
        rows.append({
            "split": args.split,
            "guidance_scale": float(s),
            "mse": mse(y_true, y_guided),
            "mae": mae(y_true, y_guided),
        })

    rows.append({
        "split": args.split,
        "guidance_scale": "conditional_direct",
        "mse": mse(y_true, y_cond),
        "mae": mae(y_true, y_cond),
    })

    df = pd.DataFrame(rows)
    print("\nGuidance Scale Tuning")
    print("=====================")
    print(df.to_string(index=False))

    report_dir = Path(cfg.get("phase5", {}).get("report_dir", "reports/phase5_small"))
    report_dir.mkdir(parents=True, exist_ok=True)

    out_path = report_dir / f"guidance_tuning_{args.split}.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved guidance tuning report to {out_path}")


if __name__ == "__main__":
    main()
