from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ASRConfig:
    backend: str = "mock"  # mock | faster_whisper
    model_path: str = ""
    language: str = "ln"
    device: str = "auto"  # auto | cuda | cpu
    device_index: int = 0
    compute_type: str = "auto"  # auto | int8_float16 | int8 | float16 | float32
    beam_size: int = 1
    vad_filter: bool = True
    vad_min_silence_duration_ms: int = 500
    vad_speech_pad_ms: int = 400
    vad_threshold: float = 0.35
    condition_on_previous_text: bool = False
    without_timestamps: bool = True  # Crucial pour SunflowerASR (fine-tuné sans timestamps : évite de rogner le 1er token BPE)
    detect_non_lingala_voice: bool = True  # Pass 2 conditionnelle FR/EN uniquement si Pass 1 != "ln" (0 ms sur Lingala)
    non_lingala_min_prob: float = 0.50
    non_lingala_max_ln_prob: float = 0.20
    cpu_threads: int = 4
    sample_rate: int = 16000


@dataclass
class TranslatorConfig:
    backend: str = "mock"  # disabled | mock | nllb_ct2
    model_path: str = ""
    src_lang: str = "lin_Latn"
    tgt_lang: str = "eng_Latn"  # pivot anglais par défaut (lin_Latn <-> eng_Latn)
    device: str = "auto"  # auto | cuda | cpu
    device_index: int = 0
    compute_type: str = "auto"  # auto | int8_float16 | int8 | float16 | float32
    beam_size: int = 3
    max_decoding_length: int = 160
    no_repeat_ngram_size: int = 3
    repetition_penalty: float = 1.0
    split_sentences: bool = True
    batch_size: int = 4
    cpu_threads: int = 4
    fix_mistral_regex: bool = False  # DOIT rester False pour NLLB (sinon ▁ -> Ġ et mojibake UTF-8 sous transformers 5.x)


@dataclass
class LLMConfig:
    backend: str = "mock"  # mock | ollama | openai_compat | transformers
    model: str = "qwen3.5:4b"
    api_base: str = "http://localhost:11434"
    api_key_env: str = "LLM_API_KEY"
    device: str = "auto"  # utilisé seulement par transformers
    device_index: int = 0
    dtype: str = "float16"
    load_in_4bit: bool = False
    max_new_tokens: int = 220
    temperature: float = 0.2
    num_ctx: int = 3072
    timeout_seconds: float = 60.0
    keep_alive: str = "10m"
    stream: bool = False
    think: bool | None = False  # Ollama: désactive le mode thinking de Qwen3/3.5 pour la basse latence
    ollama_num_gpu: int | None = None  # Optionnel : 0 pour forcer Ollama sur CPU pur (simulation GCP sans GPU)
    system_prompt: str = (
        "You are a helpful, concise everyday QA assistant. "
        "Give a clear, accurate answer in plain English. Do not fabricate facts."
    )
    simulated_latency_ms: float = 0.0


@dataclass
class AgentConfig:
    mode: str = "auto"  # off | auto (routeur intelligent) | react (toujours ReAct borné)
    max_react_steps: int = 3
    enable_web_search: bool = True
    enable_calculator: bool = True
    web_max_results: int = 3
    default_timezone: str = "Africa/Kinshasa"
    # Phase 2 : reformatage de la réponse pour lecture orale (+ description verbale d'info graphique)
    reformat_mode: str = "auto"  # off | auto | always
    auto_skip_reformat_chars: int = 220
    speech_max_sentences: int = 3
    # Mémoire conversationnelle multi-tour (côté Agent uniquement, en langue pivot)
    max_history_turns: int = 6
    tool_trace_recent_turns: int = 2
    mock_tools: bool = False


@dataclass
class TTSConfig:
    backend: str = "mock"  # disabled | mock | vits_mms | onnx_vits
    model_path: str = ""
    onnx_path: str = ""  # optionnel pour onnx_vits (défaut: <model_path>/model.onnx)
    device: str = "cpu"  # cpu recommandé pour libérer la VRAM (ou cuda si >=12 Go)
    device_index: int = 0
    cpu_threads: int = 4  # utilisé par onnx_vits (intra_op_num_threads)
    sample_rate: int = 16000
    max_chars: int = 420
    chunk_max_chars: int = 180
    chunk_pause_ms: int = 180
    output_dir: str = "data/outputs"


@dataclass
class TextCleanConfig:
    max_sentences: int = 3
    max_chars: int = 420
    strip_markdown: bool = True
    normalize_punctuation: bool = True
    expand_common_abbreviations: bool = True


@dataclass
class PipelineConfig:
    name: str = "default"
    mode: str = "pivot"  # pivot | direct
    warmup: bool = True
    save_audio: bool = True
    low_vram_sequential: bool = False
    translate_display: bool = False  # si True, traduit aussi la réponse écran (coût NLLB x1 en plus)
    asr: ASRConfig = field(default_factory=ASRConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    text_clean: TextCleanConfig = field(default_factory=TextCleanConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    allowed = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValueError(f"Clés inconnues dans {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> PipelineConfig:
    """Charge un fichier YAML de profil et applique d'éventuelles surcharges imbriquées."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(raw.get(key), dict):
                raw[key] = {**raw[key], **value}
            else:
                raw[key] = value

    mode = raw.get("mode", "pivot")
    if mode not in ("pivot", "direct"):
        raise ValueError(f"mode invalide '{mode}' (attendu: 'pivot' ou 'direct')")

    return PipelineConfig(
        name=raw.get("name", cfg_path.stem),
        mode=mode,
        warmup=bool(raw.get("warmup", True)),
        save_audio=bool(raw.get("save_audio", True)),
        low_vram_sequential=bool(raw.get("low_vram_sequential", False)),
        translate_display=bool(raw.get("translate_display", False)),
        asr=_merge_dataclass(ASRConfig, raw.get("asr")),
        translator=_merge_dataclass(TranslatorConfig, raw.get("translator")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        agent=_merge_dataclass(AgentConfig, raw.get("agent")),
        tts=_merge_dataclass(TTSConfig, raw.get("tts")),
        text_clean=_merge_dataclass(TextCleanConfig, raw.get("text_clean")),
    )


def detect_hardware() -> dict[str, Any]:
    """Détecte les ressources CPU / CUDA disponibles sans imposer torch."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
    }
    try:
        import torch

        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            info["cuda_available"] = True
            info["gpu_count"] = count
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_mb": round(props.total_memory / (1024 * 1024)),
                    }
                )
    except Exception:
        pass

    # Fallback sans PyTorch (ex. conteneur léger CTranslate2 + ONNX sur Cloud Run GPU)
    if not info["cuda_available"]:
        try:
            import ctranslate2

            ct2_gpus = int(ctranslate2.get_cuda_device_count())
            if ct2_gpus > 0:
                info["cuda_available"] = True
                info["gpu_count"] = ct2_gpus
                for idx in range(ct2_gpus):
                    info["gpus"].append({"index": idx, "name": "CUDA GPU (CTranslate2)", "total_vram_mb": 0})
        except Exception:
            pass

    return info


def resolve_device(requested: str, device_index: int = 0) -> str:
    if requested != "auto":
        return requested
    hw = detect_hardware()
    return "cuda" if hw["cuda_available"] and device_index < hw["gpu_count"] else "cpu"


def resolve_compute_type(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    return "int8_float16" if device == "cuda" else "int8"


def config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(cfg)
