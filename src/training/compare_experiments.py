
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.config import load_config


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report_dir = Path(cfg.get("phase5", {}).get("report_dir", "reports/phase5_small"))
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    baseline = load_json(Path(cfg["training"]["save_dir"]) / "test_metrics.json")
    if baseline:
        rows.append({
            "model": "baseline_mlp",
            "mse": baseline.get("test_mse"),
            "mae": baseline.get("test_mae"),
            "notes": "Milestone 2 baseline forecaster",
        })

    vta = load_json(Path(cfg["vta"]["save_dir"]) / "test_metrics.json")
    if vta:
        rows.extend([
            {
                "model": "vta_unconditional",
                "mse": vta.get("test_unconditional_mse"),
                "mae": vta.get("test_unconditional_mae"),
                "notes": "VTA model with null condition",
            },
            {
                "model": "vta_conditional",
                "mse": vta.get("test_conditional_mse"),
                "mae": vta.get("test_conditional_mae"),
                "notes": "VTA model using reasoning attributes",
            },
            {
                "model": f"vta_guided_s={vta.get('guidance_scale')}",
                "mse": vta.get("test_guided_mse"),
                "mae": vta.get("test_guided_mae"),
                "notes": "Classifier-free style guidance",
            },
        ])

    tuning_path = report_dir / "guidance_tuning_test.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path)
        for _, row in tuning.iterrows():
            rows.append({
                "model": f"vta_guided_tuned_s={row['guidance_scale']}",
                "mse": row["mse"],
                "mae": row["mae"],
                "notes": "Guidance tuning sweep",
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("mse").reset_index(drop=True)

    print("\nExperiment Comparison")
    print("=====================")
    print(df.to_string(index=False))

    out_path = report_dir / "experiment_comparison.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved experiment comparison to {out_path}")


if __name__ == "__main__":
    main()
