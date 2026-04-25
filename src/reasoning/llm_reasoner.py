from __future__ import annotations

import os
import numpy as np


class MockReasoner:
    def generate(self, prompt: str, fallback_sequence=None) -> str:
        if fallback_sequence is None:
            values = np.linspace(0, 0.1, 10, dtype=np.float32)
        else:
            last = float(fallback_sequence[-1])
            trend = float(fallback_sequence[-1] - fallback_sequence[0]) / max(len(fallback_sequence) - 1, 1)
            values = np.array([last + trend * (i + 1) for i in range(10)], dtype=np.float32)

        vals = ", ".join(f"{v:.6f}" for v in values)
        return f"""<think>
The recent adjusted-close sequence suggests a short-term continuation pattern.
</think>
<prediction>
[{vals}]
</prediction>"""


class LocalHFReasoner:
    def __init__(self, model_name: str, max_new_tokens: int, temperature: float, top_p: float):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)

        print(f"Loading local Hugging Face model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        self.device = torch.device(device)
        print(f"Using device for local LLM: {self.device}")

        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _format_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate(self, prompt: str, fallback_sequence=None) -> str:
        text = self._format_prompt(prompt)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        do_sample = self.temperature > 0

        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


class OpenAIReasoner:
    def __init__(self, model_name: str, max_new_tokens: int, temperature: float):
        from openai import OpenAI

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")

        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_name = model_name
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

    def generate(self, prompt: str, fallback_sequence=None) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""


def build_reasoner(cfg: dict):
    r_cfg = cfg["reasoning"]
    provider = r_cfg.get("provider", "mock").lower()

    if provider == "mock":
        return MockReasoner()

    if provider == "local":
        return LocalHFReasoner(
            model_name=r_cfg["local_model_name"],
            max_new_tokens=r_cfg["max_new_tokens"],
            temperature=r_cfg["temperature"],
            top_p=r_cfg["top_p"],
        )

    if provider == "openai":
        return OpenAIReasoner(
            model_name=r_cfg["openai_model_name"],
            max_new_tokens=r_cfg["max_new_tokens"],
            temperature=r_cfg["temperature"],
        )

    raise ValueError(f"Unknown reasoning provider: {provider}")
