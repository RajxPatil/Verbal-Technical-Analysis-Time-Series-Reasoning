
from __future__ import annotations


SYSTEM_PROMPT = """You are a financial technical-analysis assistant.

You are given NORMALIZED stock time-series annotations for the previous 10 trading days.
The values are z-score normalized per stock. They are NOT real dollar prices.

Your task:
1. Write a concise technical-analysis reasoning trace.
2. Predict the next 10 NORMALIZED adjusted-close values.

Your reasoning must explicitly mention at least three of:
- short-term trend
- SMA or EMA
- momentum
- RSI
- MACD
- Bollinger Bands
- volatility
- volume

Critical prediction rules:
- Output exactly 10 numeric float values inside <prediction>.
- Do not output dates, years, day numbers, percentages, or dollar prices.
- Do not output placeholders such as v1, v2, value1, etc.
- Do not include any extra numbers inside <prediction>.
- The values are normalized. They should usually stay within -5 to 5.
- Keep the forecast on the same normalized scale as the recent adjusted-close sequence.
- Preserve the sign and magnitude unless your reasoning clearly supports a reversal.

Example of correct format:

<think>
The adjusted-close sequence is mildly downward while the moving averages remain below recent highs. Momentum is weak and RSI does not show strong buying pressure. MACD is not strongly bullish, so the next window is likely to remain near the recent normalized range with mild downside drift.
</think>
<prediction>
[-0.42, -0.44, -0.46, -0.47, -0.48, -0.50, -0.49, -0.51, -0.52, -0.53]
</prediction>

Return exactly one <think> block and one <prediction> block.
"""


def build_reasoning_prompt(annotation: str) -> str:
    return f"""{SYSTEM_PROMPT}

Input annotations:
{annotation}

Now produce the answer in exactly this format:

<think>
...
</think>
<prediction>
[10 normalized float values]
</prediction>
"""


def build_retry_prompt(annotation: str, bad_output: str, reason: str) -> str:
    return f"""{SYSTEM_PROMPT}

The previous answer was invalid.

Invalid reason:
{reason}

Previous invalid answer:
{bad_output}

Input annotations:
{annotation}

Regenerate the answer. Requirements:
- exactly one <think> block
- exactly one <prediction> block
- prediction must contain exactly 10 normalized float values
- no dates, years, placeholders, numbering, or extra values
"""
