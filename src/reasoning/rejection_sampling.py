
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
    out_dir = Path(cfg["reasoning"]["output_dir"])
    df = pd.read_csv(out_dir / f"reasoning_{args.split}.csv")
    df = df[df["parse_ok"] == True].dropna(subset=["mse"]).copy()

    kept = []
    pct = cfg["reasoning"]["rejection_keep_percentile"] / 100.0
    for stock_id, g in df.groupby("stock_id"):
        cutoff = g["mse"].quantile(pct)
        kept.append(g[g["mse"] <= cutoff])

    selected = pd.concat(kept, ignore_index=True)
    out = out_dir / f"reasoning_{args.split}_selected.csv"
    selected.to_csv(out, index=False)
    print(f"Selected {len(selected)} best traces from {len(df)} parseable rows")
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
