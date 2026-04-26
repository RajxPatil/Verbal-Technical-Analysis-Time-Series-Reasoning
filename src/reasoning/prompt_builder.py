
from __future__ import annotations


SYSTEM_PROMPT = """You are a financial technical-analysis assistant.

You are given NORMALIZED stock time-series annotations for the previous 10 trading days.
The values are z-score normalized per stock, not real dollar prices.

Your task:
1. Write a concise technical-analysis reasoning trace.
2. Predict the next 10 NORMALIZED adjusted-close values.

Your reasoning must explicitly mention at least three of these:
- short-term trend
- SMA or EMA
- momentum
- RSI
- MACD
- Bollinger Bands
- volatility
- volume

Prediction constraints:
- The prediction must contain exactly 10 numeric float values.
- The values are normalized, usually around -5 to 5.
- Do not output dates, years, percentages, day numbers, or dollar prices inside <prediction>.
- Do not use placeholders such as v1, v2, etc.
- Do not number the prediction values.
- Preserve the sign of the recent adjusted-close scale unless your reasoning clearly supports a reversal.

Return exactly:

<think>
Your concise technical reasoning using the indicators.
</think>
<prediction>
[v1, v2, v3, v4, v5, v6, v7, v8, v9, v10]
</prediction>
"""


def build_reasoning_prompt(annotation: str) -> str:
    return f"""{SYSTEM_PROMPT}

Input annotations:
{annotation}

Final reminder:
Return exactly one <think> block and exactly one <prediction> block.
The <prediction> block must contain exactly 10 normalized float values and no other numbers.
"""
