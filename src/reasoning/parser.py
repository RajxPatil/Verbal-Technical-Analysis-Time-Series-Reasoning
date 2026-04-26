
from __future__ import annotations

import re
import numpy as np


def extract_think_text(text: str) -> str:
    if text is None:
        return ""

    text = str(text)

    tag_patterns = [
        r"<think>(.*?)</think>",
        r"<thought>(.*?)</thought>",
        r"<reasoning>(.*?)</reasoning>",
        r"<analysis>(.*?)</analysis>",
    ]

    for pattern in tag_patterns:
        match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

    fallback_patterns = [
        r"Reasoning:(.*?)(?:Prediction:|<prediction>|$)",
        r"Analysis:(.*?)(?:Prediction:|<prediction>|$)",
        r"Thought:(.*?)(?:Prediction:|<prediction>|$)",
    ]

    for pattern in fallback_patterns:
        match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return ""


def extract_prediction(text: str, expected_len: int = 10):
    if text is None:
        return None

    text = str(text)

    pred_match = re.search(r"<prediction>(.*?)</prediction>", text, flags=re.DOTALL | re.IGNORECASE)
    target_text = pred_match.group(1) if pred_match else text

    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", target_text)
    if len(nums) < expected_len:
        return None

    values = np.array([float(x) for x in nums[:expected_len]], dtype=np.float32)

    if not np.all(np.isfinite(values)):
        return None

    return values


def repair_prediction(pred, fallback_sequence, expected_len: int = 10):
    fallback_sequence = np.asarray(fallback_sequence, dtype=np.float32)

    if pred is None:
        last = float(fallback_sequence[-1])
        trend = float(fallback_sequence[-1] - fallback_sequence[0]) / max(len(fallback_sequence) - 1, 1)
        pred = np.array([last + trend * (i + 1) for i in range(expected_len)], dtype=np.float32)
        return pred, True, "missing_prediction_replaced_with_trend"

    pred = np.asarray(pred, dtype=np.float32)

    if len(pred) != expected_len or not np.all(np.isfinite(pred)):
        last = float(fallback_sequence[-1])
        pred = np.full(expected_len, last, dtype=np.float32)
        return pred, True, "invalid_prediction_replaced_with_last"

    recent_min = float(np.min(fallback_sequence))
    recent_max = float(np.max(fallback_sequence))
    recent_std = float(np.std(fallback_sequence))
    recent_mean = float(np.mean(fallback_sequence))

    margin = max(0.75, 2.5 * recent_std)
    lower = max(-8.0, recent_min - margin)
    upper = min(8.0, recent_max + margin)

    clipped = np.clip(pred, lower, upper).astype(np.float32)

    # If model flips signs absurdly while the whole recent window is one-sided,
    # pull prediction back toward the recent mean.
    if recent_max < 0 and float(np.mean(clipped)) > 0:
        clipped = np.full(expected_len, recent_mean, dtype=np.float32)
        return clipped, True, "positive_flip_replaced_with_recent_mean"

    if recent_min > 0 and float(np.mean(clipped)) < 0:
        clipped = np.full(expected_len, recent_mean, dtype=np.float32)
        return clipped, True, "negative_flip_replaced_with_recent_mean"

    was_repaired = bool(np.any(np.abs(clipped - pred) > 1e-6))

    if was_repaired:
        return clipped, True, f"clipped_to_range_[{lower:.4f},{upper:.4f}]"

    return clipped, False, "ok"
