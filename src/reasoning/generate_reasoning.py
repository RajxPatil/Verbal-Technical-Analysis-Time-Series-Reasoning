
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.config import load_config
from src.reasoning.prompt_builder import build_reasoning_prompt
from src.reasoning.llm_reasoner import build_reasoner
from src.reasoning.parser import extract_prediction, extract_think_text, repair_prediction
from src.reasoning.rewards import mse_value, mae_value, mse_reward


def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)
    return data["X"], data["y"], json.loads(str(data["meta"]))


def run_split(cfg: dict, split: str) -> None:
    processed = Path(cfg["data"]["processed_dir"])
    out_dir = Path(cfg["reasoning"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(processed / f"annotations_{split}.csv")
    X, y, meta = load_npz(processed / f"windows_{split}.npz")

    max_n = int(cfg["reasoning"].get("max_samples_per_split", len(annotations)))
    annotations = annotations.head(max_n)
    X = X[:max_n]
    y = y[:max_n]

    reasoner = build_reasoner(cfg)
    rows = []

    for i, row in tqdm(annotations.iterrows(), total=len(annotations), desc=f"Reasoning {split}"):
        prompt = build_reasoning_prompt(row["annotation"])
        raw_output = reasoner.generate(prompt, fallback_sequence=X[i, :, 5])

        raw_pred = extract_prediction(raw_output, expected_len=cfg["data"]["output_window"])
        raw_parse_ok = raw_pred is not None

        repaired_pred, was_repaired, repair_reason = repair_prediction(
            raw_pred,
            fallback_sequence=X[i, :, 5],
            expected_len=cfg["data"]["output_window"],
        )

        reasoning_trace = extract_think_text(raw_output)

        mse = mse_value(y[i], repaired_pred)
        mae = mae_value(y[i], repaired_pred)
        reward = mse_reward(y[i], repaired_pred, cfg["reasoning"]["inverse_mse_lambda"])

        rows.append({
            "sample_id": int(row["sample_id"]),
            "stock_id": row["stock_id"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "prompt": prompt,
            "raw_output": raw_output,
            "reasoning_trace": reasoning_trace,
            "raw_prediction": json.dumps(None if raw_pred is None else raw_pred.tolist()),
            "prediction": json.dumps(repaired_pred.tolist()),
            "target": json.dumps(y[i].tolist()),
            "parse_ok": bool(raw_parse_ok),
            "has_reasoning_trace": bool(len(reasoning_trace.strip()) > 0),
            "was_repaired": bool(was_repaired),
            "repair_reason": repair_reason,
            "mse": mse,
            "mae": mae,
            "reward": reward,
        })

    out = out_dir / f"reasoning_{split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()
    run_split(load_config(args.config), args.split)


if __name__ == "__main__":
    main()
