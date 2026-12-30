from __future__ import annotations

import gc
import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import LLMConfig, resolve_device

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def _env_flag_false(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("0", "false", "no")


def _effective_ollama_timeout(cfg: LLMConfig) -> float:
    raw = os.environ.get("OLLAMA_TIMEOUT_S", "").strip()
    if raw:
        try:
            return max(10.0, float(raw))
        except ValueError:
            pass
    return max(10.0, float(cfg.timeout_seconds))


def _ollama_max_retries() -> int:
    raw = os.environ.get("OLLAMA_MAX_RETRIES", "2").strip()
    try:
        return max(0, min(4, int(raw)))
    except ValueError:
        return 2


def _wait_ollama_ready(api_base: str, max_wait_s: float = 12.0) -> None:
    tags_url = f"{api_base.rstrip('/')}/api/tags"
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)


@dataclass
class LLMResult:
    text: str
    latency_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    backend: str = "mock"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class LLMAdapter(Protocol):
    supports_native_tools: bool = False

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
    supports_native_tools: bool = False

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
    """Adaptateur HTTP natif (stdlib) vers Ollama (chat 1 passe + tool calling natif)."""

    supports_native_tools: bool = True

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def _base_options(self, *, num_predict: int, num_ctx: int, temperature: float | None = None) -> dict:
        options: dict = {"num_predict": num_predict, "num_ctx": num_ctx}
        if temperature is not None:
            options["temperature"] = temperature
        if self.cfg.ollama_num_gpu is not None:
            options["num_gpu"] = int(self.cfg.ollama_num_gpu)
        if _env_flag_false("OLLAMA_USE_MMAP"):
            # Évite les blocages / erreurs mmap lors du 1er chargement GGUF sur GCS FUSE.
            options["use_mmap"] = False
        return options

    def load(self) -> None:
        """Précharge le modèle dans Ollama (1 token) avec le même num_ctx pour éviter un rechargement au 1er tour."""
        url = f"{self.cfg.api_base.rstrip('/')}/api/chat"
        options = self._base_options(num_predict=1, num_ctx=self.cfg.num_ctx)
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
            with urllib.request.urlopen(req, timeout=_effective_ollama_timeout(self.cfg)) as resp:
                resp.read()
        except Exception as exc:
            # Si Ollama est inaccessible pendant un warmup non critique, le vrai appel remontera l'erreur.
            logger.warning("Warmup Ollama ignoré (%s): %s", self.cfg.model, exc)
            return None

    def unload(self) -> None:
        return None

    def _call_once(self, req: urllib.request.Request, timeout_s: float, *, stream: bool) -> LLMResult:
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        tool_calls: list[dict[str, Any]] = []

        if stream:
            chunks: list[str] = []
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    if not raw_line.strip():
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    if event.get("error"):
                        raise RuntimeError(f"Ollama error: {event['error']}")
                    msg = event.get("message") or {}
                    piece = msg.get("content") or ""
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(piece)
                    if msg.get("tool_calls"):
                        tool_calls.extend(msg["tool_calls"])
                    if event.get("done"):
                        prompt_tokens = event.get("prompt_eval_count")
                        completion_tokens = event.get("eval_count")
                        break
            text = "".join(chunks).strip()
        else:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("error"):
                raise RuntimeError(f"Ollama error: {data['error']}")
            msg = data.get("message") or {}
            text = (msg.get("content") or "").strip()
            tool_calls = list(msg.get("tool_calls") or [])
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
            tool_calls=tool_calls,
        )

    def _post_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        url = f"{self.cfg.api_base.rstrip('/')}/api/chat"
        # Ollama retourne message.tool_calls de façon atomique et universelle avec stream=False.
        use_stream = False if tools else self.cfg.stream
        options = self._base_options(
            num_predict=self.cfg.max_new_tokens,
            num_ctx=self.cfg.num_ctx,
            temperature=self.cfg.temperature,
        )
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": use_stream,
            "keep_alive": self.cfg.keep_alive,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        if self.cfg.think is not None:
            payload["think"] = bool(self.cfg.think)
        body = json.dumps(payload).encode("utf-8")
        timeout_s = _effective_ollama_timeout(self.cfg)
        max_retries = _ollama_max_retries()

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                return self._call_once(req, timeout_s=timeout_s, stream=use_stream)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                last_exc = exc
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt >= max_retries:
                    logger.error(
                        "Ollama HTTP %s (%s, tentative %d/%d): %s",
                        exc.code,
                        self.cfg.model,
                        attempt + 1,
                        max_retries + 1,
                        err_body,
                    )
                    raise
                delay = 2.0 * (attempt + 1)
                logger.warning(
                    "Ollama cold-start HTTP %s (%s, tentative %d/%d) — nouvel essai dans %.0fs : %s",
                    exc.code,
                    self.cfg.model,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                    err_body,
                )
                time.sleep(delay)
                _wait_ollama_ready(self.cfg.api_base, max_wait_s=12.0)
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    logger.error(
                        "Ollama échec réseau/timeout (%s, tentative %d/%d): %s",
                        self.cfg.model,
                        attempt + 1,
                        max_retries + 1,
                        exc,
                    )
                    raise
                delay = 2.0 * (attempt + 1)
                logger.warning(
                    "Ollama cold-start transitoire (%s, tentative %d/%d) — nouvel essai dans %.0fs : %s",
                    self.cfg.model,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                    exc,
                )
                time.sleep(delay)
                _wait_ollama_ready(self.cfg.api_base, max_wait_s=12.0)

        assert last_exc is not None
        raise last_exc

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        """Appel natif Ollama `/api/chat` avec schémas d'outils JSON optionnels."""
        return self._post_chat(messages, tools=tools)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        sys_prompt = system_prompt or self.cfg.system_prompt
        messages = _build_chat_messages(sys_prompt, user_prompt, history=history)
        return self._post_chat(messages, tools=None)


class OpenAICompatLLMAdapter:
    """Adaptateur HTTP natif compatible llama.cpp server / vLLM / LM Studio / OpenAI."""

    supports_native_tools: bool = False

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

    supports_native_tools: bool = False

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
