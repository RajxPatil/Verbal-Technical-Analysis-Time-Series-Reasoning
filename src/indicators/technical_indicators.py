from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-8


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=1).mean()


def momentum(series: pd.Series, window: int) -> pd.Series:
    return series - series.shift(window)


def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window, min_periods=1).mean()
    rs = gain / (loss + EPS)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, short_span: int = 12, long_span: int = 26) -> pd.Series:
    return ema(close, short_span) - ema(close, long_span)


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    highest_high = high.rolling(window=window, min_periods=1).max()
    lowest_low = low.rolling(window=window, min_periods=1).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low + EPS)


def cci(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    typical_price = (high + low + close) / 3.0
    ma = typical_price.rolling(window=window, min_periods=1).mean()
    mean_dev = typical_price.rolling(window=window, min_periods=1).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    return (typical_price - ma) / (0.015 * mean_dev + EPS)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=window, min_periods=1).mean()
    plus_di = 100 * plus_dm.rolling(window=window, min_periods=1).mean() / (atr + EPS)
    minus_di = 100 * minus_dm.rolling(window=window, min_periods=1).mean() / (atr + EPS)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    return dx.rolling(window=window, min_periods=1).mean()


def bollinger_bands(close: pd.Series, window: int, k: float = 2.0) -> tuple[pd.Series, pd.Series]:
    ma = close.rolling(window=window, min_periods=1).mean()
    std = close.rolling(window=window, min_periods=1).std(ddof=0)
    upper = ma + k * std
    lower = ma - k * std
    return upper, lower


def stochastic_oscillator(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    lowest_low = low.rolling(window=window, min_periods=1).min()
    highest_high = high.rolling(window=window, min_periods=1).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low + EPS)


def add_technical_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    required = {"open", "high", "low", "volume", "close", "adj_close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for indicators: {sorted(missing)}")

    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    out["sma"] = sma(close, cfg["sma_window"])
    out["ema"] = ema(close, cfg["ema_span"])
    out["momentum"] = momentum(close, cfg["momentum_window"])
    out["rsi"] = rsi(close, cfg["rsi_window"])
    out["macd"] = macd(close, cfg["macd_short"], cfg["macd_long"])
    out["williams_r"] = williams_r(high, low, close, cfg["williams_window"])
    out["cci"] = cci(high, low, close, cfg["cci_window"])
    out["adx"] = adx(high, low, close, cfg["adx_window"])
    upper, lower = bollinger_bands(close, cfg["bollinger_window"], cfg["bollinger_k"])
    out["bollinger_upper"] = upper
    out["bollinger_lower"] = lower
    out["stochastic_k"] = stochastic_oscillator(high, low, close, cfg["stochastic_window"])

    out = out.replace([np.inf, -np.inf], np.nan)
    return out
