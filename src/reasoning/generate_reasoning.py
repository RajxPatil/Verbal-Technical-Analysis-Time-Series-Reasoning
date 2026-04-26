
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.config import load_config
from src.reasoning.prompt_builder import build_reasoning_prompt, build_retry_prompt
from src.reasoning.llm_reasoner import build_reasoner
from src.reasoning.parser import (
    extract_prediction,
    extract_think_text,
    repair_prediction,
    validate_generation,
)
from src.reasoning.rewards import mse_value, mae_value, mse_reward


def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)
    return data["X"], data["y"], json.loads(str(data["meta"]))


def split_limit(cfg: dict, split: str, default: int) -> int:
    phase6 = cfg.get("phase6", {})
    key = f"{split}_samples"
    if key in phase6:
        return int(phase6[key])
    return int(cfg["reasoning"].get("max_samples_per_split", default))


def generate_with_retries(cfg, reasoner, annotation: str):
    phase6 = cfg.get("phase6", {})

    max_retries = int(phase6.get("max_retries", 0))
    min_reasoning_chars = int(phase6.get("min_reasoning_chars", 40))
    reject_abs_value_above = float(phase6.get("reject_abs_value_above", 8.0))
    reject_years = bool(phase6.get("reject_years", True))

    prompt = build_reasoning_prompt(annotation)

    raw_output = ""
    raw_pred = None
    reasoning_trace = ""
    valid = False
    validation_reason = "not_generated"
    attempts_used = 0

    for attempt in range(max_retries + 1):
        attempts_used = attempt + 1

        raw_output = reasoner.generate(prompt)
        raw_pred = extract_prediction(raw_output, expected_len=cfg["data"]["output_window"])
        reasoning_trace = extract_think_text(raw_output)

        valid, validation_reason = validate_generation(
            raw_output=raw_output,
            pred=raw_pred,
            reasoning_trace=reasoning_trace,
            expected_len=cfg["data"]["output_window"],
            min_reasoning_chars=min_reasoning_chars,
            reject_abs_value_above=reject_abs_value_above,
            reject_years=reject_years,
        )

        if valid:
            break

        prompt = build_retry_prompt(
            annotation=annotation,
            bad_output=raw_output,
            reason=validation_reason,
        )

    return raw_output, raw_pred, reasoning_trace, valid, validation_reason, attempts_used


def run_split(cfg: dict, split: str) -> None:
    processed = Path(cfg["data"]["processed_dir"])
    out_dir = Path(cfg["reasoning"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(processed / f"annotations_{split}.csv")
    X, y, meta = load_npz(processed / f"windows_{split}.npz")

    max_n = split_limit(cfg, split, len(annotations))
    annotations = annotations.head(max_n)
    X = X[:max_n]
    y = y[:max_n]

    print(f"Running split={split} with {len(annotations)} samples")

    reasoner = build_reasoner(cfg)
    rows = []

    for i, row in tqdm(annotations.iterrows(), total=len(annotations), desc=f"Reasoning {split}"):
        annotation = row["annotation"]

        raw_output, raw_pred, reasoning_trace, valid, validation_reason, attempts_used = generate_with_retries(
            cfg=cfg,
            reasoner=reasoner,
            annotation=annotation,
        )

        repaired_pred, was_repaired, repair_reason = repair_prediction(
            raw_pred,
            fallback_sequence=X[i, :, 5],
            expected_len=cfg["data"]["output_window"],
        )

        mse = mse_value(y[i], repaired_pred)
        mae = mae_value(y[i], repaired_pred)
        reward = mse_reward(y[i], repaired_pred, cfg["reasoning"]["inverse_mse_lambda"])

        rows.append({
            "sample_id": int(row["sample_id"]),
            "stock_id": row["stock_id"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "prompt": build_reasoning_prompt(annotation),
            "raw_output": raw_output,
            "reasoning_trace": reasoning_trace,
            "raw_prediction": json.dumps(None if raw_pred is None else raw_pred.tolist()),
            "prediction": json.dumps(repaired_pred.tolist()),
            "target": json.dumps(y[i].tolist()),
            "parse_ok": bool(raw_pred is not None),
            "strict_valid": bool(valid),
            "validation_reason": validation_reason,
            "attempts_used": int(attempts_used),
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
