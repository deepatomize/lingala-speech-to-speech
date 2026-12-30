from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .agent import QAAgentRunner
from .asr import build_asr_adapter
from .audio import load_wav_mono_float32, normalize_audio_ffmpeg
from .config import PipelineConfig
from .llm import build_llm_adapter
from .metrics import cer, check_start_truncation, get_memory_snapshot, wer
from .text_clean import (
    clean_for_display_translation,
    clean_for_speech,
    count_markdown_residues,
    detect_source_leaks,
    normalize_lingala_asr_text,
    restore_proper_noun_casing,
)
from .translator import build_translator_adapter
from .tts import build_tts_adapter


@dataclass
class StageTiming:
    stage: str
    latency_ms: float
    backend: str
    rtf: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    sample_id: str
    mode: str
    config_name: str
    pivot_lang: str = "eng_Latn"
    reference_text: str | None = None
    asr_text: str = ""
    asr_audio_duration_s: float = 0.0
    asr_first_segment_start_s: float | None = None
    asr_wer: float | None = None
    asr_cer: float | None = None
    asr_start_truncated: bool | None = None
    ttt_fwd_text: str = ""
    # Sortie QA en 2 phases :
    qa_route: str = "fast_qa"
    react_steps: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    display_answer_pivot: str = ""
    display_answer_ln: str = ""
    speech_answer_pivot: str = ""
    speech_clean_pivot: str = ""
    ttt_bwd_raw_text: str = ""
    final_ln_text: str = ""
    tts_wav_path: str | None = None
    tts_audio_duration_s: float = 0.0
    source_leaks: list[str] = field(default_factory=list)
    markdown_residues_display: int = 0
    markdown_residues_speech: int = 0
    total_latency_ms: float = 0.0
    end_to_end_rtf: float | None = None
    stages: list[StageTiming] = field(default_factory=list)
    memory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _lang_display_name(nllb_code: str) -> str:
    if nllb_code.startswith("eng"):
        return "English"
    if nllb_code.startswith("fra"):
        return "French"
    if nllb_code.startswith("lin"):
        return "Lingala"
    return nllb_code


class LingalaPipeline:
    """Orchestrateur configurable : pivot anglais (défaut) / français, ou mode direct Lingala.

    Chaîne QA V1 :
      - Phase 1 : réponse affichée structurée (`display_answer_pivot` / `display_answer_ln`)
      - Phase 2 : version reformattée pour écoute vocale (`speech_answer_pivot` -> `final_ln_text` -> TTS)
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.asr = build_asr_adapter(cfg.asr)
        self.translator = build_translator_adapter(cfg.translator)
        self.llm = build_llm_adapter(cfg.llm)
        self.tts = build_tts_adapter(cfg.tts)
        mock_tools = cfg.agent.mock_tools or cfg.llm.backend == "mock"
        self.agent = QAAgentRunner(self.llm, cfg.agent, mock_tools=mock_tools)

    def warmup(self) -> dict[str, float]:
        timings: dict[str, float] = {}
        if self.cfg.low_vram_sequential:
            return timings
        for name, adapter in (
            ("asr", self.asr),
            ("translator", self.translator),
            ("llm", self.llm),
            ("tts", self.tts),
        ):
            t0 = time.perf_counter()
            adapter.load()
            timings[name] = round((time.perf_counter() - t0) * 1000.0, 2)
        return timings

    def unload_all(self) -> None:
        for adapter in (self.asr, self.translator, self.llm, self.tts):
            adapter.unload()

    def run_from_audio_file(
        self,
        audio_path: str | Path,
        sample_id: str = "sample",
        reference_text: str | None = None,
        tts_output_path: str | Path | None = None,
    ) -> PipelineResult:
        t_norm = time.perf_counter()
        normalized = normalize_audio_ffmpeg(audio_path, sample_rate=self.cfg.asr.sample_rate)
        norm_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)
        try:
            waveform, sr = load_wav_mono_float32(normalized, expected_sr=self.cfg.asr.sample_rate)
        finally:
            try:
                normalized.unlink(missing_ok=True)
            except OSError:
                pass
        result = self.run(
            audio=waveform,
            sample_rate=sr,
            sample_id=sample_id,
            reference_text=reference_text,
            tts_output_path=tts_output_path,
        )
        result.stages.insert(0, StageTiming(stage="ffmpeg_norm", latency_ms=norm_ms, backend="ffmpeg"))
        result.total_latency_ms = round(result.total_latency_ms + norm_ms, 2)
        return result

    def run(
        self,
        audio: np.ndarray | None = None,
        text_input: str | None = None,
        sample_rate: int = 16000,
        sample_id: str = "sample",
        reference_text: str | None = None,
        tts_output_path: str | Path | None = None,
    ) -> PipelineResult:
        if audio is None and text_input is None:
            raise ValueError("Fournir soit 'audio', soit 'text_input'.")

        t_total = time.perf_counter()
        pivot_lang = self.cfg.translator.tgt_lang if self.cfg.mode == "pivot" else self.cfg.translator.src_lang
        res = PipelineResult(
            sample_id=sample_id,
            mode=self.cfg.mode,
            config_name=self.cfg.name,
            pivot_lang=pivot_lang,
            reference_text=reference_text,
        )

        # 1) ASR — utilise TOUJOURS la sortie réelle (pas la vérité terrain FLEURS)
        if audio is not None:
            asr_out = self.asr.transcribe(audio, sample_rate=sample_rate)
            res.asr_text = asr_out.text
            res.asr_audio_duration_s = asr_out.audio_duration_s
            res.asr_first_segment_start_s = asr_out.first_segment_start_s
            res.stages.append(
                StageTiming(
                    stage="asr",
                    latency_ms=asr_out.latency_ms,
                    backend=asr_out.backend,
                    rtf=round(asr_out.rtf, 3),
                    extra={
                        "segments": asr_out.segments_count,
                        "first_start_s": asr_out.first_segment_start_s,
                    },
                )
            )
            if self.cfg.low_vram_sequential:
                self.asr.unload()
        else:
            res.asr_text = (text_input or "").strip()

        if reference_text:
            res.asr_wer = round(wer(reference_text, res.asr_text), 4)
            res.asr_cer = round(cer(reference_text, res.asr_text), 4)
            res.asr_start_truncated = check_start_truncation(reference_text, res.asr_text)

        # 2) TTT forward (lin_Latn -> eng_Latn par défaut, ou fra_Latn)
        if self.cfg.mode == "pivot":
            ttt_f = self.translator.translate(
                restore_proper_noun_casing(normalize_lingala_asr_text(res.asr_text)),
                src_lang=self.cfg.translator.src_lang,
                tgt_lang=self.cfg.translator.tgt_lang,
            )
            res.ttt_fwd_text = ttt_f.text
            qa_question = res.ttt_fwd_text
            target_lang_name = _lang_display_name(self.cfg.translator.tgt_lang)
            res.stages.append(
                StageTiming(
                    stage="ttt_fwd",
                    latency_ms=ttt_f.latency_ms,
                    backend=ttt_f.backend,
                    extra={"src": ttt_f.src_lang, "tgt": ttt_f.tgt_lang},
                )
            )
        else:
            qa_question = res.asr_text
            target_lang_name = "Lingala"

        # 3) Agent QA (routeur rapide / ReAct borné + outils) avec sortie en 2 phases
        qa_out = self.agent.answer(qa_question, target_lang_name=target_lang_name)
        res.qa_route = qa_out.route
        res.react_steps = qa_out.react_steps
        res.tool_calls = qa_out.tool_calls
        res.display_answer_pivot = qa_out.display_answer
        res.speech_answer_pivot = qa_out.speech_answer
        res.markdown_residues_display = count_markdown_residues(qa_out.display_answer)
        res.speech_clean_pivot = clean_for_speech(qa_out.speech_answer, self.cfg.text_clean)
        res.markdown_residues_speech = count_markdown_residues(res.speech_clean_pivot)

        res.stages.append(
            StageTiming(
                stage="qa_llm",
                latency_ms=qa_out.llm_latency_ms,
                backend=qa_out.backend,
                extra={
                    "route": qa_out.route,
                    "react_steps": qa_out.react_steps,
                    "ttft_ms": qa_out.ttft_ms,
                    "prompt_tokens": qa_out.prompt_tokens,
                    "completion_tokens": qa_out.completion_tokens,
                },
            )
        )
        if qa_out.tool_calls:
            res.stages.append(
                StageTiming(
                    stage="qa_tools",
                    latency_ms=qa_out.tool_latency_ms,
                    backend="tools",
                    extra={"calls": len(qa_out.tool_calls)},
                )
            )
        if qa_out.reformat_latency_ms > 0:
            res.stages.append(
                StageTiming(
                    stage="speech_reformat",
                    latency_ms=qa_out.reformat_latency_ms,
                    backend=qa_out.backend,
                )
            )
        if self.cfg.low_vram_sequential:
            self.llm.unload()

        # 4) TTT backward : toujours pour la phase 2 (orale -> TTS), optionnel pour la phase 1 (écran)
        if self.cfg.mode == "pivot":
            ttt_b_speech = self.translator.translate(
                res.speech_clean_pivot,
                src_lang=self.cfg.translator.tgt_lang,
                tgt_lang=self.cfg.translator.src_lang,
            )
            res.ttt_bwd_raw_text = ttt_b_speech.text
            res.final_ln_text = clean_for_speech(res.ttt_bwd_raw_text, self.cfg.text_clean)
            res.stages.append(
                StageTiming(
                    stage="ttt_bwd",
                    latency_ms=ttt_b_speech.latency_ms,
                    backend=ttt_b_speech.backend,
                    extra={"src": ttt_b_speech.src_lang, "tgt": ttt_b_speech.tgt_lang, "target": "speech"},
                )
            )
            if self.cfg.translate_display:
                disp_for_mt = clean_for_display_translation(res.display_answer_pivot)
                ttt_b_disp = self.translator.translate(
                    disp_for_mt,
                    src_lang=self.cfg.translator.tgt_lang,
                    tgt_lang=self.cfg.translator.src_lang,
                )
                res.display_answer_ln = ttt_b_disp.text
                res.stages.append(
                    StageTiming(
                        stage="ttt_bwd_display",
                        latency_ms=ttt_b_disp.latency_ms,
                        backend=ttt_b_disp.backend,
                        extra={"src": ttt_b_disp.src_lang, "tgt": ttt_b_disp.tgt_lang, "target": "display"},
                    )
                )
            if self.cfg.low_vram_sequential:
                self.translator.unload()
        else:
            res.final_ln_text = res.speech_clean_pivot
            res.display_answer_ln = res.display_answer_pivot

        res.source_leaks = detect_source_leaks(res.final_ln_text, pivot_lang=pivot_lang)

        # 5) TTS
        if self.cfg.tts.backend != "disabled":
            target_wav = tts_output_path if (self.cfg.save_audio and tts_output_path) else None
            if self.cfg.save_audio and target_wav is None:
                target_wav = Path(self.cfg.tts.output_dir) / f"{self.cfg.name}_{sample_id}.wav"
            tts_out = self.tts.synthesize(res.final_ln_text, output_path=target_wav)
            res.tts_wav_path = tts_out.wav_path
            res.tts_audio_duration_s = tts_out.audio_duration_s
            res.stages.append(
                StageTiming(
                    stage="tts",
                    latency_ms=tts_out.latency_ms,
                    backend=tts_out.backend,
                    rtf=round(tts_out.rtf, 3),
                    extra={"chunks": tts_out.chunks_count, "wav_path": tts_out.wav_path},
                )
            )
            if self.cfg.low_vram_sequential:
                self.tts.unload()

        res.total_latency_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        if res.asr_audio_duration_s > 0:
            res.end_to_end_rtf = round((res.total_latency_ms / 1000.0) / res.asr_audio_duration_s, 3)
        res.memory = get_memory_snapshot()
        return res
