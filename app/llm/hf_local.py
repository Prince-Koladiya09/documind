"""Local open-source LLM, optionally 4-bit quantised with bitsandbytes (FR-37 / experiment E9)."""

from __future__ import annotations

import time
from collections.abc import Iterator

from app.llm.base import LLMClient, LLMResponse


class HFLocalClient(LLMClient):
    def __init__(self, model: str, load_in_4bit: bool = True, max_new_tokens: int = 400) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model = model
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        kwargs: dict = {"device_map": "auto"}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        self.lm = AutoModelForCausalLM.from_pretrained(model, **kwargs)

    def _chat(self, prompt: str, system: str | None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1, json_schema: dict | None = None
    ) -> LLMResponse:
        text_in = self._chat(prompt, system)
        inputs = self.tokenizer(text_in, return_tensors="pt").to(self.lm.device)
        start = time.perf_counter()
        out = self.lm.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=temperature > 0, temperature=max(temperature, 1e-5)
        )
        latency = (time.perf_counter() - start) * 1000
        new = out[0][inputs["input_ids"].shape[1] :]
        return LLMResponse(
            text=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
            tokens_in=int(inputs["input_ids"].shape[1]),
            tokens_out=int(new.shape[0]),
            latency_ms=latency,
            cost_usd=0.0,
            model=self.model,
        )

    def stream(self, prompt: str, *, system: str | None = None, temperature: float = 0.1) -> Iterator[str]:
        yield self.generate(prompt, system=system, temperature=temperature).text

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text)["input_ids"])
