#!/usr/bin/env bash
set -euo pipefail

python -m src.reasoning.generate_reasoning --config configs/config.yaml --split train
python -m src.reasoning.rejection_sampling --config configs/config.yaml --split train
python -m src.reasoning.summarize_reasoning --config configs/config.yaml --split train
python -m src.reasoning.inspect_reasoning_outputs --config configs/config.yaml --split train --n 3
