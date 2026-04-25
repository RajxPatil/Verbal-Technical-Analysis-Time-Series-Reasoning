from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.baseline_forecaster import build_baseline_model
from src.training.dataset import WindowDataset
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed


def run_epoch(model, loader, criterion, device, optimizer=None) -> float:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_items = 0

    for X, y in loader:
        X = X.to(device)
        y = y.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        pred = model(X)
        loss = criterion(pred, y)

        if is_train:
            loss.backward()
            optimizer.step()

        bs = X.size(0)
        total_loss += float(loss.item()) * bs
        total_items += bs

    return total_loss / max(total_items, 1)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["project"].get("device", "auto"))

    processed_dir = Path(cfg["data"]["processed_dir"])
    train_ds = WindowDataset(processed_dir / "windows_train.npz")
    val_ds = WindowDataset(processed_dir / "windows_val.npz")

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    model = build_baseline_model(cfg).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    save_dir = Path(cfg["training"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    patience = int(cfg["training"]["patience"])
    bad_epochs = 0
    history = []

    print(f"Training on {device}")
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)

        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        print(f"Epoch {epoch:03d} | train MSE={train_loss:.6f} | val MSE={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "best_val_mse": best_val,
            }, save_dir / "best_baseline.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

    pd.DataFrame(history).to_csv(save_dir / "train_history.csv", index=False)
    print(f"Best validation MSE: {best_val:.6f}")
    print(f"Saved checkpoint to {save_dir / 'best_baseline.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
