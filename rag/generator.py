"""Générateurs : Qwen (transformers, streaming) et un générateur extractif factice pour les tests."""
from __future__ import annotations

import re
from threading import Thread

from .text_utils import NO_ANSWER, analyze_word, split_sentences


class QwenGenerator:
    def __init__(self, model_name: str, load_4bit: bool = False, max_new_tokens: int = 600,
                 temperature: float = 0.1, top_p: float = 0.9, repetition_penalty: float = 1.05):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.top_p, self.rep = top_p, repetition_penalty
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kw = {}
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
            kw["torch_dtype"] = torch.float16
            if load_4bit:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            kw["torch_dtype"] = torch.float32
            print("[Qwen] Pas de GPU détecté : la génération sera lente (CPU).")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        print(f"[Qwen] {model_name} chargé (4bit={load_4bit})")

    def _inputs(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok([text], return_tensors="pt").to(self.model.device)

    def _gen_kwargs(self, inputs, **extra):
        sample = self.temperature > 0
        kw = dict(**inputs, max_new_tokens=self.max_new_tokens, do_sample=sample,
                  repetition_penalty=self.rep, pad_token_id=self.tok.eos_token_id)
        if sample:
            kw.update(temperature=self.temperature, top_p=self.top_p)
        kw.update(extra)
        return kw

    def generate(self, messages, max_new_tokens: int | None = None) -> str:
        inputs = self._inputs(messages)
        extra = {"max_new_tokens": max_new_tokens} if max_new_tokens else {}
        with self.torch.no_grad():
            out = self.model.generate(**self._gen_kwargs(inputs, **extra))
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def stream(self, messages):
        from transformers import TextIteratorStreamer

        inputs = self._inputs(messages)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        t = Thread(target=self.model.generate, kwargs=self._gen_kwargs(inputs, streamer=streamer))
        t.start()
        for piece in streamer:
            yield piece
        t.join()


class MockGenerator:
    """Générateur extractif (aucun modèle) : renvoie les phrases du contexte les plus proches de la question."""

    def _answer(self, messages) -> str:
        user = messages[-1]["content"]
        if "اكتب السؤال فقط" in user:
            passage = user.split("المقطع:")[-1].split("السؤال:")[0].strip()
            words = passage.split()[:7]
            return "ما المقصود بما يلي: " + " ".join(words) + " ؟"
        ctx, _, q = user.partition("السؤال:")
        question = q.split("الإجابة:")[0].strip()
        qt = set(analyze_word(question))
        best = []
        for m in re.finditer(r"\[(\d+)\] \(المصدر:[^\n]*\)\n(.*?)(?=\n\n\[\d+\] \(المصدر:|\Z)", ctx, re.S):
            n, body = m.group(1), m.group(2)
            for s in split_sentences(body):
                sc = len(qt & set(analyze_word(s)))
                if sc:
                    best.append((sc, int(n), s))
        if not best:
            return NO_ANSWER
        best.sort(key=lambda x: -x[0])
        return " ".join(f"{s} [{n}]" for _, n, s in best[:2])

    def generate(self, messages, max_new_tokens=None) -> str:
        return self._answer(messages)

    def stream(self, messages):
        for w in self._answer(messages).split(" "):
            yield w + " "


def make_generator(cfg):
    if cfg.llm_backend == "mock":
        return MockGenerator()
    try:
        return QwenGenerator(cfg.llm_model, cfg.load_4bit, cfg.max_new_tokens, cfg.temperature,
                             cfg.top_p, cfg.repetition_penalty)
    except Exception as e:  # noqa: BLE001
        if not cfg.load_4bit:
            raise
        print(f"[Qwen] chargement 4-bit impossible ({e}) -> repli sur Qwen2.5-3B-Instruct (fp16)")
        cfg.llm_model, cfg.load_4bit = "Qwen/Qwen2.5-3B-Instruct", False
        return QwenGenerator(cfg.llm_model, False, cfg.max_new_tokens, cfg.temperature,
                             cfg.top_p, cfg.repetition_penalty)
