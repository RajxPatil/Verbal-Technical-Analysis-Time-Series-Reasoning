
#!/usr/bin/env bash
set -euo pipefail

echo "Phase 5: generating local Qwen reasoning for train/val/test small subsets"
python -m src.reasoning.generate_reasoning --config configs/config.yaml --split train
python -m src.reasoning.rejection_sampling --config configs/config.yaml --split train

python -m src.reasoning.generate_reasoning --config configs/config.yaml --split val
python -m src.reasoning.rejection_sampling --config configs/config.yaml --split val

python -m src.reasoning.generate_reasoning --config configs/config.yaml --split test
python -m src.reasoning.rejection_sampling --config configs/config.yaml --split test

python -m src.reasoning.report_reasoning_quality --config configs/config.yaml

echo "Phase 5: rebuilding conditional datasets"
python -m src.data.build_reasoning_features --config configs/config.yaml --split all

echo "Phase 5: training VTA conditional forecaster"
python -m src.training.train_vta --config configs/config.yaml

echo "Phase 5: evaluating VTA"
python -m src.training.evaluate_vta --config configs/config.yaml

echo "Phase 5: tuning guidance scale"
python -m src.training.tune_guidance --config configs/config.yaml --split val
python -m src.training.tune_guidance --config configs/config.yaml --split test

echo "Phase 5: comparing experiments"
python -m src.training.compare_experiments --config configs/config.yaml
