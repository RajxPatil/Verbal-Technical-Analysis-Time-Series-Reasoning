
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.conditional_forecaster import build_vta_model
from src.training.conditional_dataset import ConditionalWindowDataset
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed


def run_epoch(model, loader, criterion, device, p_uncond: float, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_items = 0

    for X, C, y, has_reasoning in loader:
        X = X.to(device)
        C = C.to(device)
        y = y.to(device)

        if is_train:
            mask = torch.rand(C.size(0), device=device) < p_uncond
            C_train = C.clone()
            C_train[mask] = 0.0
            optimizer.zero_grad(set_to_none=True)
        else:
            C_train = C

        pred = model(X, C_train)
        loss = criterion(pred, y)

        if is_train:
            loss.backward()
            optimizer.step()

        bs = X.size(0)
        total_loss += float(loss.item()) * bs
        total_items += bs

    return total_loss / max(total_items, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["project"].get("device", "auto"))

    processed = Path(cfg["data"]["processed_dir"])
    train_ds = ConditionalWindowDataset(processed / "conditional_train.npz")
    val_ds = ConditionalWindowDataset(processed / "conditional_val.npz")

    train_loader = DataLoader(train_ds, batch_size=cfg["vta"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["vta"]["batch_size"], shuffle=False)

    model = build_vta_model(cfg).to(device)
    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["vta"]["learning_rate"],
        weight_decay=cfg["vta"]["weight_decay"],
    )

    save_dir = Path(cfg["vta"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    bad_epochs = 0
    history = []

    print(f"Training VTA conditional forecaster on {device}")
    print(f"p_uncond={cfg['vta']['p_uncond']}")

    for epoch in range(1, cfg["vta"]["epochs"] + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            p_uncond=cfg["vta"]["p_uncond"],
            optimizer=optimizer,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            p_uncond=0.0,
            optimizer=None,
        )

        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        print(f"Epoch {epoch:03d} | train MSE={train_loss:.6f} | val MSE={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "best_val_mse": best_val,
                },
                save_dir / "best_vta.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["vta"]["patience"]:
                print("Early stopping triggered.")
                break

    pd.DataFrame(history).to_csv(save_dir / "train_history.csv", index=False)
    print(f"Best validation MSE: {best_val:.6f}")
    print(f"Saved checkpoint to {save_dir / 'best_vta.pt'}")


if __name__ == "__main__":
    main()
