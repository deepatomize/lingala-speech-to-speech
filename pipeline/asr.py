from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .audio import add_leading_silence, get_audio_duration_s
from .config import ASRConfig, resolve_compute_type, resolve_device
from .lang_detect import detect_language
from .text_clean import normalize_lingala_asr_text


def _extract_lang_prob(all_probs: object, target_lang: str) -> float:
    """Extrait la probabilité d'une langue cible depuis la sortie de faster-whisper.detect_language."""
    target = target_lang.strip().lower()
    if isinstance(all_probs, dict):
        val = all_probs.get(target)
        return float(val) if isinstance(val, (int, float)) else 0.0
    if all_probs is not None:
        try:
            for item in all_probs:  # type: ignore[union-attr]
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    lang_key = str(item[0] or "").strip().lower()
                    if lang_key == target:
                        return float(item[1])
        except Exception:
            return 0.0
    return 0.0


@dataclass
class ASRResult:
    text: str
    audio_duration_s: float
    latency_ms: float
    language: str
    segments_count: int = 0
    first_segment_start_s: float | None = None
    backend: str = "mock"
    language_probability: float | None = None

    @property
    def rtf(self) -> float:
        if self.audio_duration_s <= 0:
            return 0.0
        return (self.latency_ms / 1000.0) / self.audio_duration_s


class ASRAdapter(Protocol):
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult: ...


class MockASRAdapter:
    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        t0 = time.perf_counter()
        duration = get_audio_duration_s(audio, sample_rate)
        # Simule un léger coût proportionnel à l'audio sans bloquer les tests.
        text = "basango ya neurobiologie epesaka bilembeteli mpona kosala bolandela ya mayele ya koyekola."
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            text=text,
            audio_duration_s=duration,
            latency_ms=round(latency_ms, 2),
            language=self.cfg.language,
            segments_count=1,
            first_segment_start_s=0.0,
            backend="mock",
        )


class FasterWhisperASRAdapter:
    """Adaptateur faster-whisper (CTranslate2) corrigé pour ne plus couper la 1re syllabe."""

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self._model = None
        self.device = resolve_device(cfg.device, cfg.device_index)
        self.compute_type = resolve_compute_type(cfg.compute_type, self.device)

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        kwargs = {
            "device": self.device,
            "compute_type": self.compute_type,
            "local_files_only": True,
        }
        if self.device == "cuda":
            kwargs["device_index"] = self.cfg.device_index
        else:
            kwargs["cpu_threads"] = self.cfg.cpu_threads

        self._model = WhisperModel(self.cfg.model_path, **kwargs)

    def unload(self) -> None:
        if self._model is None:
            return
        del self._model
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        self.load()
        assert self._model is not None

        raw_audio = np.asarray(audio, dtype=np.float32).squeeze()
        duration = get_audio_duration_s(raw_audio, sample_rate)

        # Léger silence en tête pour empêcher Silero VAD de rogner l'attaque de la 1re syllabe.
        padded = (
            add_leading_silence(raw_audio, pad_ms=250, sample_rate=sample_rate)
            if self.cfg.vad_filter
            else raw_audio
        )

        vad_params = {
            "min_silence_duration_ms": self.cfg.vad_min_silence_duration_ms,
            "speech_pad_ms": self.cfg.vad_speech_pad_ms,
            "threshold": self.cfg.vad_threshold,
        }

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            padded,
            language=self.cfg.language,
            task="transcribe",
            beam_size=self.cfg.beam_size,
            vad_filter=self.cfg.vad_filter,
            vad_parameters=vad_params if self.cfg.vad_filter else None,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
            without_timestamps=self.cfg.without_timestamps,
        )
        seg_list = list(segments)

        text = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip()).strip()
        first_start = round(float(seg_list[0].start), 3) if seg_list else None
        detected_lang = getattr(info, "language", self.cfg.language)
        raw_prob = getattr(info, "language_probability", None)
        lang_prob = round(float(raw_prob), 4) if isinstance(raw_prob, (int, float)) else None

        # Pass 2 conditionnelle FR/EN (Lingala-first : 0 ms de surcoût lorsque Pass 1 est détecté en Lingala).
        if (
            self.cfg.detect_non_lingala_voice
            and self.cfg.language == "ln"
            and text
            and detect_language(normalize_lingala_asr_text(text)) != "ln"
        ):
            detect_fn = getattr(self._model, "detect_language", None)
            if callable(detect_fn):
                try:
                    dl_lang, dl_prob, dl_all = detect_fn(padded)
                    dl_lang_norm = str(dl_lang or "").strip().lower()
                    dl_prob_val = float(dl_prob or 0.0)
                    ln_prob_val = _extract_lang_prob(dl_all, "ln")
                    if (
                        dl_lang_norm in ("fr", "en")
                        and dl_prob_val >= self.cfg.non_lingala_min_prob
                        and ln_prob_val < self.cfg.non_lingala_max_ln_prob
                    ):
                        segments2, _info2 = self._model.transcribe(
                            padded,
                            language=dl_lang_norm,
                            task="transcribe",
                            beam_size=self.cfg.beam_size,
                            vad_filter=self.cfg.vad_filter,
                            vad_parameters=vad_params if self.cfg.vad_filter else None,
                            condition_on_previous_text=self.cfg.condition_on_previous_text,
                            without_timestamps=self.cfg.without_timestamps,
                        )
                        seg_list2 = list(segments2)
                        text2 = " ".join(seg.text.strip() for seg in seg_list2 if seg.text.strip()).strip()
                        if text2:
                            text = text2
                            seg_list = seg_list2
                            first_start = round(float(seg_list2[0].start), 3) if seg_list2 else first_start
                            detected_lang = dl_lang_norm
                            lang_prob = round(dl_prob_val, 4)
                except Exception:
                    # Fallback sûr : conserve le résultat Pass 1 (language="ln").
                    pass

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ASRResult(
            text=text,
            audio_duration_s=round(duration, 3),
            latency_ms=round(latency_ms, 2),
            language=detected_lang,
            segments_count=len(seg_list),
            first_segment_start_s=first_start,
            backend=f"faster_whisper:{self.device}:{self.compute_type}:b{self.cfg.beam_size}",
            language_probability=lang_prob,
        )


def build_asr_adapter(cfg: ASRConfig) -> ASRAdapter:
    if cfg.backend == "mock":
        return MockASRAdapter(cfg)
    if cfg.backend == "faster_whisper":
        return FasterWhisperASRAdapter(cfg)
    raise ValueError(f"Backend ASR non supporté : {cfg.backend}")
