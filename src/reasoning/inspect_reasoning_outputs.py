from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.utils.config import load_config


def short(value, n: int = 1200) -> str:
    text = str(value)
    return text if len(text) <= n else text[:n] + "\n... [truncated]"


def existing_columns(df: pd.DataFrame, desired: list[str]) -> list[str]:
    return [col for col in desired if col in df.columns]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    path = Path(cfg["reasoning"]["output_dir"]) / f"reasoning_{args.split}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Reasoning file not found: {path}")

    df = pd.read_csv(path)

    print("\nQwen Reasoning Output Inspection")
    print("================================")
    print(f"File: {path}")
    print(f"Rows: {len(df)}")

    if "parse_ok" in df.columns:
        print(f"Raw parse success rate: {df['parse_ok'].mean():.4f}")
    else:
        print("Raw parse success rate: unavailable")

    if "was_repaired" in df.columns:
        print(f"Repaired/clipped rate: {df['was_repaired'].mean():.4f}")
        if "repair_reason" in df.columns:
            print("\nRepair reasons:")
            print(df["repair_reason"].value_counts().to_string())
    else:
        print("Repaired/clipped rate: unavailable for this older reasoning file")

    print("\nMetrics:")
    for col in ["mse", "mae", "reward"]:
        if col in df.columns:
            print(f"{col.upper()} mean:   {df[col].mean():.6f}")
            print(f"{col.upper()} median: {df[col].median():.6f}")

    parseable = df[df["parse_ok"] == True].copy() if "parse_ok" in df.columns else df.copy()

    desired_cols = [
        "stock_id",
        "sample_id",
        "mse",
        "mae",
        "raw_prediction",
        "prediction",
        "target",
        "was_repaired",
        "repair_reason",
    ]
    cols = existing_columns(parseable, desired_cols)

    if len(parseable) > 0 and "mse" in parseable.columns:
        print(f"\nBest {args.n} parseable samples:")
        print(parseable.sort_values("mse")[cols].head(args.n).to_string(index=False))

        print(f"\nWorst {args.n} parseable samples:")
        print(parseable.sort_values("mse", ascending=False)[cols].head(args.n).to_string(index=False))

    print(f"\nFirst {args.n} raw Qwen outputs:")
    for _, row in df.head(args.n).iterrows():
        print("\n" + "=" * 80)
        print(
            f"sample_id={row.get('sample_id', 'NA')} "
            f"stock_id={row.get('stock_id', 'NA')} "
            f"mse={row.get('mse', 'NA')} "
            f"repaired={row.get('was_repaired', 'NA')}"
        )
        print("- RAW OUTPUT -")
        print(short(row.get("raw_output", "NA")))
        print("- RAW PREDICTION -")
        print(row.get("raw_prediction", "NA"))
        print("- FINAL PREDICTION USED FOR REWARD -")
        print(row.get("prediction", "NA"))
        print("- TARGET -")
        print(row.get("target", "NA"))


if __name__ == "__main__":
    main()
