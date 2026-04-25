from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.indicators.technical_indicators import add_technical_indicators
from src.utils.config import load_config


COLUMN_ALIASES = {
    "Date": "date", "date": "date",
    "Open": "open", "open": "open",
    "High": "high", "high": "high",
    "Low": "low", "low": "low",
    "Close": "close", "close": "close",
    "Adj Close": "adj_close", "Adj_Close": "adj_close", "adjclose": "adj_close", "adj_close": "adj_close",
    "Volume": "volume", "volume": "volume",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        clean = str(col).strip()
        renamed[col] = COLUMN_ALIASES.get(clean, COLUMN_ALIASES.get(clean.replace(" ", "_"), clean.lower()))
    return df.rename(columns=renamed)


def find_price_csvs(root: Path) -> list[Path]:
    csvs = []
    for path in root.rglob("*.csv"):
        parts = [p.lower() for p in path.parts]
        if any(x in parts for x in ["price", "prices", "raw_price"]):
            csvs.append(path)
    if not csvs:
        csvs = list(root.rglob("*.csv"))
    return sorted(csvs)


def read_price_file(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    df = standardize_columns(df)
    required = {"date", "open", "high", "low", "close", "adj_close", "volume"}
    if not required.issubset(df.columns):
        return None

    out = df[list(required)].copy()
    out["stock_id"] = path.stem
    return out


def clean_one_stock(df: pd.DataFrame, min_rows: int, indicators_cfg: dict) -> pd.DataFrame | None:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"])
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    df = df.dropna(subset=numeric_cols)

    if len(df) < min_rows:
        return None

    df = add_technical_indicators(df, indicators_cfg)
    df = df.ffill().bfill().fillna(0)
    return df


def normalize_per_stock(df: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        "open", "high", "low", "volume", "close", "adj_close",
        "sma", "ema", "momentum", "rsi", "macd", "williams_r",
        "cci", "adx", "bollinger_upper", "bollinger_lower", "stochastic_k",
    ]

    chunks = []
    for stock_id, g in df.groupby("stock_id"):
        g = g.copy()
        for col in value_cols:
            mean = g[col].mean()
            std = g[col].std(ddof=0)
            g[col] = (g[col] - mean) / (std + 1e-8)
        chunks.append(g)
    return pd.concat(chunks, ignore_index=True)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    root = Path(cfg["data"]["stocknet_extract_dir"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    csvs = find_price_csvs(root)
    print(f"Found {len(csvs)} candidate CSV files")

    cleaned = []
    skipped = 0
    for path in csvs:
        raw = read_price_file(path)
        if raw is None:
            skipped += 1
            continue
        one = clean_one_stock(raw, cfg["data"]["min_rows_per_stock"], cfg["indicators"])
        if one is None:
            skipped += 1
            continue
        cleaned.append(one)

    if not cleaned:
        raise RuntimeError("No usable OHLCV files found. Check dataset path and file format.")

    df = pd.concat(cleaned, ignore_index=True)
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)

    if cfg["data"].get("normalize_per_stock", True):
        df = normalize_per_stock(df)

    out_path = processed_dir / "clean_prices.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} cleaned rows from {df['stock_id'].nunique()} stocks to {out_path}")
    print(f"Skipped {skipped} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
