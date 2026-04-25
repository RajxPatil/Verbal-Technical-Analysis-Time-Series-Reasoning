#!/usr/bin/env bash
set -euo pipefail
python -m src.data.clean_stock_data --config configs/config.yaml
python -m src.data.window_dataset --config configs/config.yaml
