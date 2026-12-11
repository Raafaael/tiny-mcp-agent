"""Planejador: Qwen3-0.6B (base ou com adaptador LoRA) gerando planos em lote."""
from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# id no Hugging Face ou pasta local com os pesos
BASE_MODEL = os.environ.get("TINY_BASE_MODEL", "Qwen/Qwen3-0.6B")


class Planner:
    def __init__(self, base: str = BASE_MODEL, adapter: str | None = None, device: str | None = None,
                 batch_size: int = 16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, use_kernels=False).to(self.device)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.eval()

    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = 384, sample: bool = False, n: int = 1,
                 temperature: float = 0.8, batch_size: int | None = None) -> list[list[str]]:
        batch_size = batch_size or self.batch_size
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[list[str]] = [[] for _ in prompts]
        bs = max(1, batch_size // n) if sample else batch_size
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=50) if sample else \
                dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, num_return_sequences=n if sample else 1,
                                      pad_token_id=self.tok.pad_token_id, **kw)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            k = n if sample else 1
            for j, i in enumerate(idx):
                out[i] = texts[j * k:(j + 1) * k]
        return out
