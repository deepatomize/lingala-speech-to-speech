from __future__ import annotations

import gc
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .config import LLMConfig, resolve_device


@dataclass
class LLMResult:
    text: str
    latency_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    backend: str = "mock"


class LLMAdapter(Protocol):
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult: ...


def _build_chat_messages(
    system_prompt: str,
    user_prompt: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construit la liste de messages chat en filtrant strictement les rôles (user/assistant)."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history or []:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_prompt})
    return messages


class MockLLMAdapter:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        t0 = time.perf_counter()
        if self.cfg.simulated_latency_ms > 0:
            time.sleep(self.cfg.simulated_latency_ms / 1000.0)
        sys_low = (system_prompt or "").lower()
        if "react reasoning" in sys_low:
            if "OBSERVATION:" not in user_prompt and "today" in user_prompt.lower():
                text = "THOUGHT: Need up-to-date information.\nACTION: web_search | INPUT: Kinshasa weather today"
            else:
                text = (
                    "THOUGHT: Enough information to answer.\n"
                    "FINAL: 1. Drink clean water and rest.\n"
                    "2. Monitor body temperature (e.g., 38 C or higher).\n"
                    "3. Visit a clinic if symptoms persist."
                )
        elif "reformat the following answer" in sys_low:
            text = (
                "Drink clean water and rest well. "
                "Keep an eye on your temperature, and visit a clinic if the fever stays high."
            )
        else:
            text = (
                "1. Drink plenty of clean water and rest.\n"
                "2. Monitor temperature (above 38 C is a fever).\n"
                "3. Consult a doctor if it lasts more than 48 hours."
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        hist_tokens = sum(len(str(m.get("content") or "").split()) for m in (history or []))
        return LLMResult(
            text=text,
            latency_ms=round(latency_ms, 2),
            ttft_ms=round(latency_ms, 2),
            prompt_tokens=len(user_prompt.split()) + hist_tokens,
            completion_tokens=len(text.split()),
            backend="mock",
        )


class OllamaLLMAdapter:
    """Adaptateur HTTP natif (stdlib) vers Ollama en 1 passe — remplace CodeAgent."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        """Précharge le modèle dans Ollama (1 token) pour éviter le cold start sur la 1re requête."""
        url = f"{self.cfg.api_base.rstrip('/')}/api/chat"
        options: dict = {"num_predict": 1, "num_ctx": min(self.cfg.num_ctx, 512)}
        if self.cfg.ollama_num_gpu is not None:
            options["num_gpu"] = int(self.cfg.ollama_num_gpu)
        payload: dict = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": "ok"}],
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": options,
        }
        if self.cfg.think is not None:
            payload["think"] = bool(self.cfg.think)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                resp.read()
        except Exception:
            # Si Ollama est inaccessible pendant un warmup non critique, le vrai appel remontera l'erreur.
            return None

    def unload(self) -> None:
        return None

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        sys_prompt = system_prompt or self.cfg.system_prompt
        url = f"{self.cfg.api_base.rstrip('/')}/api/chat"
        options: dict = {
            "temperature": self.cfg.temperature,
            "num_predict": self.cfg.max_new_tokens,
            "num_ctx": self.cfg.num_ctx,
        }
        if self.cfg.ollama_num_gpu is not None:
            options["num_gpu"] = int(self.cfg.ollama_num_gpu)
        payload = {
            "model": self.cfg.model,
            "messages": _build_chat_messages(sys_prompt, user_prompt, history=history),
            "stream": self.cfg.stream,
            "keep_alive": self.cfg.keep_alive,
            "options": options,
        }
        if self.cfg.think is not None:
            payload["think"] = bool(self.cfg.think)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        if self.cfg.stream:
            chunks: list[str] = []
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                for raw_line in resp:
                    if not raw_line.strip():
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    piece = (event.get("message") or {}).get("content") or ""
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(piece)
                    if event.get("done"):
                        prompt_tokens = event.get("prompt_eval_count")
                        completion_tokens = event.get("eval_count")
                        break
            text = "".join(chunks).strip()
        else:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = ((data.get("message") or {}).get("content") or "").strip()
            prompt_tokens = data.get("prompt_eval_count")
            completion_tokens = data.get("eval_count")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResult(
            text=text,
            latency_ms=round(latency_ms, 2),
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=f"ollama:{self.cfg.model}",
        )


class OpenAICompatLLMAdapter:
    """Adaptateur HTTP natif compatible llama.cpp server / vLLM / LM Studio / OpenAI."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        sys_prompt = system_prompt or self.cfg.system_prompt
        url = f"{self.cfg.api_base.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.cfg.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self.cfg.model,
            "messages": _build_chat_messages(sys_prompt, user_prompt, history=history),
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_new_tokens,
            "stream": self.cfg.stream,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        if self.cfg.stream:
            chunks: list[str] = []
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    choices = event.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            chunks.append(delta)
                    usage = event.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens")
                        completion_tokens = usage.get("completion_tokens")
            text = "".join(chunks).strip()
        else:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResult(
            text=text,
            latency_ms=round(latency_ms, 2),
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=f"openai_compat:{self.cfg.model}",
        )


class TransformersLLMAdapter:
    """Adaptateur local 1 passe (remplace smolagents.CodeAgent pour le mode vocal rapide)."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self._tokenizer = None
        self._model = None
        self.device = resolve_device(cfg.device, cfg.device_index)

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.cfg.dtype, torch.float16)

        self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model, local_files_only=True)
        model_kwargs = {
            "local_files_only": True,
            "dtype": torch_dtype if self.device == "cuda" else torch.float32,
        }
        if self.device == "cuda":
            model_kwargs["device_map"] = f"cuda:{self.cfg.device_index}"
            if self.cfg.load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_quant_type="nf4",
                )

        try:
            self._model = AutoModelForCausalLM.from_pretrained(self.cfg.model, **model_kwargs)
        except ValueError:
            # Certains checkpoints Qwen 3.5 sont enregistrés en multimodal plutôt que CausalLM.
            from transformers import AutoModelForImageTextToText

            self._model = AutoModelForImageTextToText.from_pretrained(self.cfg.model, **model_kwargs)
        if self.device == "cpu":
            self._model.to("cpu")
        self._model.eval()

    def unload(self) -> None:
        if self._model is None and self._tokenizer is None:
            return
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch

        sys_prompt = system_prompt or self.cfg.system_prompt
        messages = _build_chat_messages(sys_prompt, user_prompt, history=history)

        if hasattr(self._tokenizer, "apply_chat_template"):
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            hist_str = "\n".join(f"{m['role']}: {m['content']}" for m in messages[1:-1])
            prefix = f"{sys_prompt}\n\n{hist_str}\n" if hist_str else f"{sys_prompt}\n\n"
            rendered = f"{prefix}Question : {user_prompt}\nRéponse :"

        t0 = time.perf_counter()
        target_device = next(self._model.parameters()).device
        inputs = self._tokenizer(rendered, return_tensors="pt").to(target_device)
        prompt_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs = {
            "max_new_tokens": self.cfg.max_new_tokens,
            "do_sample": self.cfg.temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.cfg.temperature > 0:
            gen_kwargs["temperature"] = self.cfg.temperature

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return LLMResult(
            text=text,
            latency_ms=round(latency_ms, 2),
            ttft_ms=None,
            prompt_tokens=prompt_len,
            completion_tokens=int(new_tokens.shape[-1]),
            backend=f"transformers:{self.device}",
        )


def build_llm_adapter(cfg: LLMConfig) -> LLMAdapter:
    if cfg.backend == "mock":
        return MockLLMAdapter(cfg)
    if cfg.backend == "ollama":
        return OllamaLLMAdapter(cfg)
    if cfg.backend == "openai_compat":
        return OpenAICompatLLMAdapter(cfg)
    if cfg.backend == "transformers":
        return TransformersLLMAdapter(cfg)
    raise ValueError(f"Backend LLM non supporté : {cfg.backend}")
