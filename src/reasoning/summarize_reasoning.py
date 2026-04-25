
import argparse
from pathlib import Path
import pandas as pd
from src.utils.config import load_config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    cfg = load_config(args.config)
    path = Path(cfg["reasoning"]["output_dir"]) / f"reasoning_{args.split}.csv"
    df = pd.read_csv(path)

    print("\nReasoning Summary")
    print("-----------------")
    print(f"Rows: {len(df)}")
    print(f"Parse success rate: {df['parse_ok'].mean():.4f}")
    print(f"MSE mean: {df['mse'].mean():.6f}")
    print(f"MAE mean: {df['mae'].mean():.6f}")
    print(f"Reward mean: {df['reward'].mean():.6f}")

if __name__ == "__main__":
    main()
