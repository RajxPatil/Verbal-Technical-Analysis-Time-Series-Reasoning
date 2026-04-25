from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.annotation.textual_annotator import build_annotation_records
from src.utils.config import load_config


FEATURE_COLS = ["open", "high", "low", "volume", "close", "adj_close"]


def make_windows_for_stock(
    g: pd.DataFrame,
    input_window: int,
    output_window: int,
    target_col: str,
    stock_id: str,
    start_sample_id: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    Xs, ys, metas = [], [], []
    values = g[FEATURE_COLS].to_numpy(dtype=np.float32)
    target = g[target_col].to_numpy(dtype=np.float32)

    n = len(g)
    max_start = n - input_window - output_window + 1
    sample_id = start_sample_id

    for start in range(max_start):
        end_x = start + input_window
        end_y = end_x + output_window
        Xs.append(values[start:end_x])
        ys.append(target[end_x:end_y])
        metas.append({
            "sample_id": sample_id,
            "stock_id": stock_id,
            "start_idx": start,
            "x_start_date": str(g["date"].iloc[start]),
            "x_end_date": str(g["date"].iloc[end_x - 1]),
            "y_start_date": str(g["date"].iloc[end_x]),
            "y_end_date": str(g["date"].iloc[end_y - 1]),
        })
        sample_id += 1

    return Xs, ys, metas


def chronological_split_indices(n: int, train_ratio: float, val_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return np.arange(0, train_end), np.arange(train_end, val_end), np.arange(val_end, n)


def save_npz(path: Path, X: np.ndarray, y: np.ndarray, meta: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, meta=json.dumps(meta))


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    clean_path = processed_dir / "clean_prices.csv"

    df = pd.read_csv(clean_path)
    df["date"] = pd.to_datetime(df["date"])

    input_window = int(cfg["data"]["input_window"])
    output_window = int(cfg["data"]["output_window"])
    target_col = cfg["data"]["target_col"]

    splits = {"train": [], "val": [], "test": []}
    sample_counter = 0

    for stock_id, g in df.groupby("stock_id"):
        g = g.sort_values("date").reset_index(drop=True)
        Xs, ys, metas = make_windows_for_stock(
            g, input_window, output_window, target_col, stock_id, sample_counter
        )
        sample_counter += len(metas)

        if not Xs:
            continue

        train_idx, val_idx, test_idx = chronological_split_indices(
            len(Xs), cfg["data"]["train_ratio"], cfg["data"]["val_ratio"]
        )

        arrays = {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
        }

        for split, idxs in arrays.items():
            for i in idxs:
                splits[split].append((Xs[i], ys[i], metas[i]))

    for split, rows in splits.items():
        if not rows:
            raise RuntimeError(f"No rows for split {split}")

        X = np.stack([r[0] for r in rows]).astype(np.float32)
        y = np.stack([r[1] for r in rows]).astype(np.float32)
        meta = [r[2] for r in rows]

        save_npz(processed_dir / f"windows_{split}.npz", X, y, meta)
        annotations = build_annotation_records(df, meta, input_window)
        annotations.to_csv(processed_dir / f"annotations_{split}.csv", index=False)

        print(f"{split}: X={X.shape}, y={y.shape}, annotations={len(annotations)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
