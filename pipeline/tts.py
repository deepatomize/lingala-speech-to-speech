from __future__ import annotations

import gc
import json
import time
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import get_audio_duration_s, write_wav_pcm16
from .config import TTSConfig, resolve_device
from .text_clean import split_into_tts_chunks, verbalize_lingala_for_tts


@dataclass
class TTSResult:
    wav_path: str | None
    sample_rate: int
    audio_duration_s: float
    latency_ms: float
    chunks_count: int = 0
    backend: str = "mock"

    @property
    def rtf(self) -> float:
        if self.audio_duration_s <= 0:
            return 0.0
        return (self.latency_ms / 1000.0) / self.audio_duration_s


class TTSAdapter(Protocol):
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def synthesize(self, text: str, output_path: str | Path | None = None) -> TTSResult: ...


class DisabledTTSAdapter:
    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def synthesize(self, text: str, output_path: str | Path | None = None) -> TTSResult:
        return TTSResult(
            wav_path=None,
            sample_rate=0,
            audio_duration_s=0.0,
            latency_ms=0.0,
            chunks_count=0,
            backend="disabled",
        )


class MockTTSAdapter:
    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def synthesize(self, text: str, output_path: str | Path | None = None) -> TTSResult:
        t0 = time.perf_counter()
        chunks = split_into_tts_chunks(text, max_chars=self.cfg.chunk_max_chars)
        # Durée fictive proportionnelle au texte (≈ 14 chars/s)
        duration_s = max(0.5, min(8.0, len(text) / 14.0))
        sr = self.cfg.sample_rate
        t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
        wave_arr = 0.05 * np.sin(2.0 * np.pi * 220.0 * t)

        wav_path: str | None = None
        if output_path is not None:
            dst = write_wav_pcm16(output_path, wave_arr, sample_rate=sr)
            wav_path = str(dst)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TTSResult(
            wav_path=wav_path,
            sample_rate=sr,
            audio_duration_s=round(duration_s, 3),
            latency_ms=round(latency_ms, 2),
            chunks_count=len(chunks),
            backend="mock",
        )


def normalize_lingala_for_vits(text: str) -> str:
    """Normalise les voyelles ouvertes (ɛ/ɔ) et diacritiques (á/é/ó) absents de vocab.json de Simba-TTS."""
    out = (text or "").lower().replace("ɛ", "e").replace("ε", "e").replace("ɔ", "o")
    return "".join(c for c in unicodedata.normalize("NFD", out) if unicodedata.category(c) != "Mn")


class VitsMMSTTSAdapter:
    """Adaptateur VITS MMS avec découpage par phrases et exécution CPU par défaut."""

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._tokenizer = None
        self._model = None
        self.device = resolve_device(cfg.device, cfg.device_index)

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoTokenizer, VitsModel

        target = f"cuda:{self.cfg.device_index}" if self.device == "cuda" else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_path, local_files_only=True)
        self._model = VitsModel.from_pretrained(self.cfg.model_path, local_files_only=True).to(target)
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

    def synthesize(self, text: str, output_path: str | Path | None = None) -> TTSResult:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch

        spoken_text = verbalize_lingala_for_tts(text or "")
        capped = spoken_text.strip()[: self.cfg.max_chars]
        chunks = split_into_tts_chunks(capped, max_chars=self.cfg.chunk_max_chars)
        sr = int(getattr(self._model.config, "sampling_rate", self.cfg.sample_rate))
        if not chunks:
            return TTSResult(
                wav_path=None,
                sample_rate=sr,
                audio_duration_s=0.0,
                latency_ms=0.0,
                chunks_count=0,
                backend=f"vits_mms:{self.device}",
            )

        target = next(self._model.parameters()).device
        pause = np.zeros(int(sr * self.cfg.chunk_pause_ms / 1000.0), dtype=np.float32)

        t0 = time.perf_counter()
        audio_parts: list[np.ndarray] = []
        with torch.inference_mode():
            for idx, chunk in enumerate(chunks):
                clean_chunk = normalize_lingala_for_vits(chunk)
                inputs = self._tokenizer(clean_chunk, return_tensors="pt").to(target)
                waveform = self._model(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
                if idx > 0 and len(pause) > 0:
                    audio_parts.append(pause)
                audio_parts.append(waveform)

        full_wave = np.concatenate(audio_parts) if audio_parts else np.zeros(1, dtype=np.float32)
        duration_s = get_audio_duration_s(full_wave, sr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        dst = output_path or (Path(self.cfg.output_dir) / f"tts_{uuid.uuid4().hex[:8]}.wav")
        wav_path = str(write_wav_pcm16(dst, full_wave, sample_rate=sr))

        return TTSResult(
            wav_path=wav_path,
            sample_rate=sr,
            audio_duration_s=round(duration_s, 3),
            latency_ms=round(latency_ms, 2),
            chunks_count=len(chunks),
            backend=f"vits_mms:{self.device}",
        )


class _LiteVitsTokenizer:
    """Tokenizer VITS autonome (0 dépendance PyTorch/transformers) depuis vocab.json + tokenizer_config.json."""

    def __init__(self, model_dir: Path) -> None:
        vocab_path = model_dir / "vocab.json"
        cfg_path = model_dir / "tokenizer_config.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"vocab.json introuvable dans {model_dir}")
        self.vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        tok_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.add_blank = bool(tok_cfg.get("add_blank", True))
        pad_tok = str(tok_cfg.get("pad_token", "2"))
        self.pad_id = int(self.vocab.get(pad_tok, 0))

    def encode_np(self, text: str) -> dict[str, np.ndarray]:
        # Normalisation compatible VitsTokenizer (minuscules + décomposition accents non présents dans vocab)
        normalized = (text or "").lower().strip()
        ids: list[int] = []
        for ch in normalized:
            if ch in self.vocab:
                ids.append(self.vocab[ch])
                continue
            # Tente de retirer les diacritiques (ex: é -> e, á -> a) si absent du vocab
            stripped = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
            if stripped in self.vocab:
                ids.append(self.vocab[stripped])
            elif ch == "ɛ" and "e" in self.vocab:
                ids.append(self.vocab["e"])
            elif ch == "ɔ" and "o" in self.vocab:
                ids.append(self.vocab["o"])
        if not ids:
            ids = [self.vocab.get(" ", self.pad_id)]
        if self.add_blank:
            interleaved = [self.pad_id]
            for tid in ids:
                interleaved.append(tid)
                interleaved.append(self.pad_id)
            ids = interleaved
        arr = np.asarray([ids], dtype=np.int64)
        mask = np.ones_like(arr, dtype=np.int64)
        return {"input_ids": arr, "attention_mask": mask}


class OnnxVitsTTSAdapter:
    """Adaptateur VITS ONNX Runtime CPU — ~1.5-1.8x plus rapide que PyTorch CPU et sans dépendance torch."""

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._session = None
        self._tokenizer = None
        self._lite_tokenizer: _LiteVitsTokenizer | None = None
        self._sampling_rate = cfg.sample_rate

    def _resolve_paths(self) -> tuple[Path, Path]:
        if self.cfg.onnx_path:
            onnx_file = Path(self.cfg.onnx_path)
            tok_dir = Path(self.cfg.model_path) if self.cfg.model_path else onnx_file.parent
            return onnx_file, tok_dir
        base = Path(self.cfg.model_path)
        if base.is_file() and base.suffix == ".onnx":
            return base, base.parent
        return base / "model.onnx", base

    def load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort

        onnx_file, tok_dir = self._resolve_paths()
        if not onnx_file.exists():
            raise FileNotFoundError(
                f"Modèle ONNX TTS introuvable : {onnx_file}. Lancez scripts/export_tts_onnx.py."
            )

        cfg_json = tok_dir / "config.json"
        if cfg_json.exists():
            meta = json.loads(cfg_json.read_text(encoding="utf-8"))
            self._sampling_rate = int(meta.get("sampling_rate", self.cfg.sample_rate))

        # Utilise d'abord le tokenizer léger (0 import PyTorch/transformers = -700 Mo RAM en prod CPU).
        if (tok_dir / "vocab.json").exists():
            self._lite_tokenizer = _LiteVitsTokenizer(tok_dir)
        else:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(self.cfg.cpu_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def unload(self) -> None:
        if self._session is None:
            return
        del self._session
        self._session = None
        self._tokenizer = None
        self._lite_tokenizer = None
        gc.collect()

    def _tokenize(self, chunk: str) -> dict[str, np.ndarray]:
        if self._tokenizer is not None:
            out = self._tokenizer(chunk, return_tensors="np")
            return {
                "input_ids": np.asarray(out["input_ids"], dtype=np.int64),
                "attention_mask": np.asarray(out["attention_mask"], dtype=np.int64),
            }
        assert self._lite_tokenizer is not None
        return self._lite_tokenizer.encode_np(chunk)

    def synthesize(self, text: str, output_path: str | Path | None = None) -> TTSResult:
        self.load()
        assert self._session is not None

        spoken_text = verbalize_lingala_for_tts(text or "")
        capped = spoken_text.strip()[: self.cfg.max_chars]
        chunks = split_into_tts_chunks(capped, max_chars=self.cfg.chunk_max_chars)
        sr = self._sampling_rate
        if not chunks:
            return TTSResult(
                wav_path=None,
                sample_rate=sr,
                audio_duration_s=0.0,
                latency_ms=0.0,
                chunks_count=0,
                backend=f"onnx_vits:cpu:t{self.cfg.cpu_threads}",
            )

        pause = np.zeros(int(sr * self.cfg.chunk_pause_ms / 1000.0), dtype=np.float32)
        t0 = time.perf_counter()
        audio_parts: list[np.ndarray] = []
        for idx, chunk in enumerate(chunks):
            feeds = self._tokenize(chunk)
            waveform = self._session.run(["waveform"], feeds)[0].squeeze().astype(np.float32)
            if idx > 0 and len(pause) > 0:
                audio_parts.append(pause)
            audio_parts.append(waveform)

        full_wave = np.concatenate(audio_parts) if audio_parts else np.zeros(1, dtype=np.float32)
        duration_s = get_audio_duration_s(full_wave, sr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        dst = output_path or (Path(self.cfg.output_dir) / f"tts_{uuid.uuid4().hex[:8]}.wav")
        wav_path = str(write_wav_pcm16(dst, full_wave, sample_rate=sr))

        return TTSResult(
            wav_path=wav_path,
            sample_rate=sr,
            audio_duration_s=round(duration_s, 3),
            latency_ms=round(latency_ms, 2),
            chunks_count=len(chunks),
            backend=f"onnx_vits:cpu:t{self.cfg.cpu_threads}",
        )


def build_tts_adapter(cfg: TTSConfig) -> TTSAdapter:
    if cfg.backend == "disabled":
        return DisabledTTSAdapter()
    if cfg.backend == "mock":
        return MockTTSAdapter(cfg)
    if cfg.backend == "vits_mms":
        return VitsMMSTTSAdapter(cfg)
    if cfg.backend == "onnx_vits":
        return OnnxVitsTTSAdapter(cfg)
    raise ValueError(f"Backend TTS non supporté : {cfg.backend}")
