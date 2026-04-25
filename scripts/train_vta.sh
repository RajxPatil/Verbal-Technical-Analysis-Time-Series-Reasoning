
#!/usr/bin/env bash
set -euo pipefail

python -m src.data.build_reasoning_features --config configs/config.yaml --split all
python -m src.training.train_vta --config configs/config.yaml
python -m src.training.evaluate_vta --config configs/config.yaml
