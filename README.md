# VTA Milestone 1 & 2: Data Pipeline + Baseline Forecaster

This project implements the first two milestones for the paper **Reasoning on Time-Series for Financial Technical Analysis**.

## What is included

Milestone 1:
- Download StockNet dataset.
- Locate and clean OHLCV price CSV files.
- Standardize columns.
- Create sliding windows:
  - `X`: past 10 trading days with `[open, high, low, volume, close, adj_close]`
  - `y`: next 10 adjusted-close values
- Compute technical indicators:
  - SMA, EMA, Momentum, RSI, MACD, Williams %R, CCI, ADX, Bollinger Bands, Stochastic Oscillator
- Generate textual annotations for each window.

Milestone 2:
- Train a baseline PyTorch forecaster.
- Evaluate MSE and MAE.
- Save best model checkpoint and evaluation metrics.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Run

```bash
bash scripts/download_data.sh
bash scripts/preprocess.sh
bash scripts/train_baseline.sh
```

Or run directly:

```bash
python -m src.data.download_stocknet --config configs/config.yaml
python -m src.data.clean_stock_data --config configs/config.yaml
python -m src.data.window_dataset --config configs/config.yaml
python -m src.training.train_baseline --config configs/config.yaml
python -m src.training.evaluate --config configs/config.yaml
```

## Outputs

After preprocessing:

```text
data/processed/clean_prices.csv
data/processed/windows_train.npz
data/processed/windows_val.npz
data/processed/windows_test.npz
data/processed/annotations_train.csv
data/processed/annotations_val.csv
data/processed/annotations_test.csv
```

After training:

```text
checkpoints/best_baseline.pt
checkpoints/train_history.csv
checkpoints/test_metrics.json
```

## Notes

The original paper uses a heavier VTA architecture involving LLM reasoning, Time-GRPO, LoRA, and a GPT-2-style cross-modal forecaster. This milestone intentionally builds a clean and runnable foundation first. Milestone 3 can add reasoning prompts, inverse-MSE rewards, and rejection sampling on top of these windowed samples.
