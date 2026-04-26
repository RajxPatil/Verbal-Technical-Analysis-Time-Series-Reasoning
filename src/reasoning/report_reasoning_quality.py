
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.config import load_config


def summarize_split(cfg: dict, split: str) -> dict:
    path = Path(cfg["reasoning"]["output_dir"]) / f"reasoning_{split}.csv"
    if not path.exists():
        return {
            "split": split,
            "rows": 0,
            "parse_success": None,
            "reasoning_trace_rate": None,
            "repair_rate": None,
            "mse_mean": None,
            "mse_median": None,
            "mae_mean": None,
            "mae_median": None,
            "reward_mean": None,
        }

    df = pd.read_csv(path)
    return {
        "split": split,
        "rows": len(df),
        "parse_success": float(df["parse_ok"].mean()) if "parse_ok" in df else None,
        "reasoning_trace_rate": float(df["reasoning_trace"].fillna("").astype(str).str.len().gt(0).mean()) if "reasoning_trace" in df else None,
        "repair_rate": float(df["was_repaired"].mean()) if "was_repaired" in df else None,
        "mse_mean": float(df["mse"].mean()) if "mse" in df else None,
        "mse_median": float(df["mse"].median()) if "mse" in df else None,
        "mae_mean": float(df["mae"].mean()) if "mae" in df else None,
        "mae_median": float(df["mae"].median()) if "mae" in df else None,
        "reward_mean": float(df["reward"].mean()) if "reward" in df else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report_dir = Path(cfg.get("phase5", {}).get("report_dir", "reports/phase5_small"))
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = [summarize_split(cfg, split) for split in ["train", "val", "test"]]
    out = pd.DataFrame(rows)

    print("\nReasoning Quality Report")
    print("========================")
    print(out.to_string(index=False))

    out_path = report_dir / "reasoning_quality.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved reasoning quality report to {out_path}")

    # Save best examples per split
    examples = []
    for split in ["train", "val", "test"]:
        path = Path(cfg["reasoning"]["output_dir"]) / f"reasoning_{split}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "mse" not in df:
            continue
        keep_cols = [
            "sample_id", "stock_id", "mse", "mae", "reasoning_trace",
            "prediction", "target", "repair_reason"
        ]
        keep_cols = [c for c in keep_cols if c in df.columns]
        best = df.sort_values("mse").head(5)[keep_cols].copy()
        best.insert(0, "split", split)
        examples.append(best)

    if examples:
        examples_df = pd.concat(examples, ignore_index=True)
        examples_path = report_dir / "best_reasoning_examples.csv"
        examples_df.to_csv(examples_path, index=False)
        print(f"Saved best reasoning examples to {examples_path}")


if __name__ == "__main__":
    main()
