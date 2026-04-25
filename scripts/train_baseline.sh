#!/usr/bin/env bash
set -euo pipefail
python -m src.training.train_baseline --config configs/config.yaml
python -m src.training.evaluate --config configs/config.yaml
