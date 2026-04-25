
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config


def parse_list(value, expected_len: int = 10):
    if isinstance(value, str):
        arr = json.loads(value)
    else:
        arr = value
    arr = np.array(arr, dtype=np.float32)
    if len(arr) != expected_len or not np.all(np.isfinite(arr)):
        return None
    return arr


def prediction_to_features(pred: np.ndarray) -> np.ndarray:
    """
    Reasoning attributes c from the paper idea:
    descriptive classes extracted from reasoning-generated trajectory.

    We use:
    1. min
    2. max
    3. mean
    4. std
    5. trend = last - first
    """
    return np.array(
        [
            float(np.min(pred)),
            float(np.max(pred)),
            float(np.mean(pred)),
            float(np.std(pred)),
            float(pred[-1] - pred[0]),
        ],
        dtype=np.float32,
    )


def fallback_features_from_input(X_one: np.ndarray) -> np.ndarray:
    """
    Fallback if no Qwen reasoning exists for a sample.
    Uses the adjusted-close input sequence.
    """
    seq = X_one[:, 5].astype(np.float32)
    return prediction_to_features(seq)


def load_windows(path: Path):
    data = np.load(path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    meta = json.loads(str(data["meta"]))
    return X, y, meta


def build_for_split(cfg: dict, split: str) -> None:
    processed_dir = Path(cfg["data"]["processed_dir"])
    reasoning_dir = Path(cfg["reasoning"]["output_dir"])

    X, y, meta = load_windows(processed_dir / f"windows_{split}.npz")

    reasoning_path = reasoning_dir / f"reasoning_{split}.csv"
    reasoning_by_sample = {}

    if reasoning_path.exists():
        rdf = pd.read_csv(reasoning_path)
        for _, row in rdf.iterrows():
            sample_id = int(row["sample_id"])
            try:
                pred = parse_list(row["prediction"], expected_len=cfg["data"]["output_window"])
            except Exception:
                pred = None
            if pred is not None:
                reasoning_by_sample[sample_id] = prediction_to_features(pred)

    C = []
    has_reasoning = []

    for i, m in enumerate(meta):
        sid = int(m["sample_id"])
        if sid in reasoning_by_sample:
            C.append(reasoning_by_sample[sid])
            has_reasoning.append(1)
        else:
            C.append(fallback_features_from_input(X[i]))
            has_reasoning.append(0)

    C = np.stack(C).astype(np.float32)
    has_reasoning = np.array(has_reasoning, dtype=np.int64)

    out_path = processed_dir / f"conditional_{split}.npz"
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        C=C,
        has_reasoning=has_reasoning,
        meta=json.dumps(meta),
    )

    print(f"Saved {split} conditional data to {out_path}")
    print(f"X={X.shape}, y={y.shape}, C={C.shape}")
    print(f"Samples with Qwen reasoning: {int(has_reasoning.sum())} / {len(has_reasoning)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.split == "all":
        for split in ["train", "val", "test"]:
            build_for_split(cfg, split)
    else:
        build_for_split(cfg, args.split)


if __name__ == "__main__":
    main()
