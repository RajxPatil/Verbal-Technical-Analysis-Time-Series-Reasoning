#!/usr/bin/env bash
set -euo pipefail
python -m src.data.download_stocknet --config configs/config.yaml
