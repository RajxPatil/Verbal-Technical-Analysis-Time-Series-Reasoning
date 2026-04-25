
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.conditional_forecaster import build_vta_model
from src.training.conditional_dataset import ConditionalWindowDataset
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.metrics import mse, mae


@torch.no_grad()
def predict(model, loader, device, guidance_scale: float):
    model.eval()

    y_true_all = []
    y_cond_all = []
    y_guided_all = []
    y_uncond_all = []
    has_reasoning_all = []

    for X, C, y, has_reasoning in loader:
        X = X.to(device)
        C = C.to(device)
        y = y.to(device)

        null_C = torch.zeros_like(C)
        y_uncond = model(X, null_C)
        y_cond = model(X, C)
        y_guided = y_uncond + guidance_scale * (y_cond - y_uncond)

        y_true_all.append(y.cpu().numpy())
        y_uncond_all.append(y_uncond.cpu().numpy())
        y_cond_all.append(y_cond.cpu().numpy())
        y_guided_all.append(y_guided.cpu().numpy())
        has_reasoning_all.append(has_reasoning.numpy())

    return (
        np.concatenate(y_true_all),
        np.concatenate(y_uncond_all),
        np.concatenate(y_cond_all),
        np.concatenate(y_guided_all),
        np.concatenate(has_reasoning_all),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["project"].get("device", "auto"))

    processed = Path(cfg["data"]["processed_dir"])
    test_ds = ConditionalWindowDataset(processed / "conditional_test.npz")
    test_loader = DataLoader(test_ds, batch_size=cfg["vta"]["batch_size"], shuffle=False)

    model = build_vta_model(cfg).to(device)

    checkpoint_path = Path(cfg["vta"]["save_dir"]) / "best_vta.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_uncond, y_cond, y_guided, has_reasoning = predict(
        model,
        test_loader,
        device,
        guidance_scale=cfg["vta"]["guidance_scale"],
    )

    metrics = {
        "test_unconditional_mse": mse(y_true, y_uncond),
        "test_unconditional_mae": mae(y_true, y_uncond),
        "test_conditional_mse": mse(y_true, y_cond),
        "test_conditional_mae": mae(y_true, y_cond),
        "test_guided_mse": mse(y_true, y_guided),
        "test_guided_mae": mae(y_true, y_guided),
        "guidance_scale": float(cfg["vta"]["guidance_scale"]),
        "num_samples": int(len(y_true)),
        "num_samples_with_qwen_reasoning": int(has_reasoning.sum()),
    }

    out_dir = Path(cfg["vta"]["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        y_true=y_true,
        y_uncond=y_uncond,
        y_cond=y_cond,
        y_guided=y_guided,
        has_reasoning=has_reasoning,
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
