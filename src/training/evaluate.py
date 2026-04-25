from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.baseline_forecaster import build_baseline_model
from src.training.dataset import WindowDataset
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.metrics import mse, mae


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, trues = [], []

    for X, y in loader:
        X = X.to(device)
        pred = model(X).cpu().numpy()
        preds.append(pred)
        trues.append(y.numpy())

    return np.concatenate(trues, axis=0), np.concatenate(preds, axis=0)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    device = get_device(cfg["project"].get("device", "auto"))
    save_dir = Path(cfg["training"]["save_dir"])

    test_ds = WindowDataset(Path(cfg["data"]["processed_dir"]) / "windows_test.npz")
    test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    checkpoint_path = save_dir / "best_baseline.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_baseline_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred = predict(model, test_loader, device)

    metrics = {
        "test_mse": mse(y_true, y_pred),
        "test_mae": mae(y_true, y_pred),
        "num_samples": int(len(y_true)),
    }

    out_path = save_dir / "test_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    np.savez_compressed(save_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred)

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
