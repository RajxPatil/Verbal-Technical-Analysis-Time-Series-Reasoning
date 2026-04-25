from __future__ import annotations

import numpy as np
import pandas as pd


INDICATOR_COLS = [
    "sma", "ema", "momentum", "rsi", "macd", "williams_r",
    "cci", "adx", "bollinger_upper", "bollinger_lower", "stochastic_k",
]


def _fmt(values: np.ndarray, precision: int = 4, max_items: int = 10) -> str:
    values = values[:max_items]
    return "[" + ", ".join(f"{float(v):.{precision}f}" for v in values) + "]"


def annotate_window(stock_id: str, start_date: str, end_date: str, window_df: pd.DataFrame) -> str:
    close = window_df["close"].to_numpy(dtype=float)
    adj_close = window_df["adj_close"].to_numpy(dtype=float)
    volume = window_df["volume"].to_numpy(dtype=float)

    lines = [
        f"Stock: {stock_id}",
        f"Window: {start_date} to {end_date}",
        f"Close min: {np.nanmin(close):.4f}",
        f"Close max: {np.nanmax(close):.4f}",
        f"Close mean: {np.nanmean(close):.4f}",
        f"Adjusted close sequence: {_fmt(adj_close)}",
        f"Volume mean: {np.nanmean(volume):.4f}",
    ]

    for col in INDICATOR_COLS:
        if col in window_df.columns:
            arr = window_df[col].ffill().bfill().fillna(0).to_numpy(dtype=float)
            lines.append(f"{col}: {_fmt(arr)}")

    trend = "upward" if close[-1] > close[0] else "downward" if close[-1] < close[0] else "flat"
    lines.append(f"Observed short-term trend: {trend}")
    return "\n".join(lines)


def build_annotation_records(
    clean_df: pd.DataFrame,
    samples_meta: list[dict],
    input_window: int,
) -> pd.DataFrame:
    grouped = {sid: g.reset_index(drop=True) for sid, g in clean_df.groupby("stock_id")}
    rows = []

    for meta in samples_meta:
        stock_id = meta["stock_id"]
        start_idx = int(meta["start_idx"])
        window_df = grouped[stock_id].iloc[start_idx:start_idx + input_window]
        rows.append({
            "sample_id": meta["sample_id"],
            "stock_id": stock_id,
            "start_date": str(window_df["date"].iloc[0]),
            "end_date": str(window_df["date"].iloc[-1]),
            "annotation": annotate_window(
                stock_id=stock_id,
                start_date=str(window_df["date"].iloc[0]),
                end_date=str(window_df["date"].iloc[-1]),
                window_df=window_df,
            ),
        })

    return pd.DataFrame(rows)
