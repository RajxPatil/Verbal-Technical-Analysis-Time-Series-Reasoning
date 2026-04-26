
#!/usr/bin/env bash
set -euo pipefail

echo "Phase 6: robust Qwen reasoning with retries"

PYTHONUNBUFFERED=1 python -u -m src.reasoning.generate_reasoning --config configs/config.yaml --split train
PYTHONUNBUFFERED=1 python -u -m src.reasoning.rejection_sampling --config configs/config.yaml --split train

PYTHONUNBUFFERED=1 python -u -m src.reasoning.generate_reasoning --config configs/config.yaml --split val
PYTHONUNBUFFERED=1 python -u -m src.reasoning.rejection_sampling --config configs/config.yaml --split val

PYTHONUNBUFFERED=1 python -u -m src.reasoning.generate_reasoning --config configs/config.yaml --split test
PYTHONUNBUFFERED=1 python -u -m src.reasoning.rejection_sampling --config configs/config.yaml --split test

PYTHONUNBUFFERED=1 python -u -m src.reasoning.report_reasoning_quality --config configs/config.yaml

echo "Phase 6: rebuild conditional datasets"
PYTHONUNBUFFERED=1 python -u -m src.data.build_reasoning_features --config configs/config.yaml --split all

echo "Phase 6: train VTA"
PYTHONUNBUFFERED=1 python -u -m src.training.train_vta --config configs/config.yaml

echo "Phase 6: evaluate VTA"
PYTHONUNBUFFERED=1 python -u -m src.training.evaluate_vta --config configs/config.yaml

echo "Phase 6: tune guidance"
PYTHONUNBUFFERED=1 python -u -m src.training.tune_guidance --config configs/config.yaml --split val
PYTHONUNBUFFERED=1 python -u -m src.training.tune_guidance --config configs/config.yaml --split test

echo "Phase 6: compare experiments"
PYTHONUNBUFFERED=1 python -u -m src.training.compare_experiments --config configs/config.yaml
