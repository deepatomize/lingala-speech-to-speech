from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass
from typing import Protocol

from .config import TranslatorConfig, resolve_compute_type, resolve_device
from .text_clean import detect_morphological_degeneration

# Découpage par phrases compatible NLLB (sans couper après "1.", "2.", "Dr.", "Mr.", "e.g.", "p. ex.").
_RE_NLLB_SENT_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bSt\.)(?<!\betc\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+"
)
_RE_CLAUSE_SPLIT = re.compile(r"\s*[;,]\s+")


def split_text_for_nllb(text: str) -> tuple[list[str], list[int]]:
    """Découpe un texte multi-lignes / multi-phrases en phrases indépendantes pour NLLB-200.

    NLLB-200 étant entraîné par phrases, traduire chaque phrase dans un batch unique évite :
    - les troncatures liées à max_decoding_length sur un long paragraphe ;
    - la contamination morphologique inter-phrases (ex: bokoluka bokolanda...).
    Retourne (segments_plats, nombre_de_segments_par_ligne_non_vide).
    """
    flat_segments: list[str] = []
    line_counts: list[int] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in _RE_NLLB_SENT_SPLIT.split(line) if p.strip()]
        if not parts:
            continue
        flat_segments.extend(parts)
        line_counts.append(len(parts))
    return flat_segments, line_counts


def is_degenerate_translation(src_text: str, out_text: str) -> bool:
    """Détecte une sortie NLLB dégénérée (boucle morphologique, répétition, expansion anormale ou vide)."""
    src = (src_text or "").strip()
    out = (out_text or "").strip()
    if src and not out:
        return True
    if detect_morphological_degeneration(out):
        return True
    src_words = len(src.split())
    out_words = len(out.split())
    if src_words >= 4 and out_words > max(24, int(src_words * 2.8) + 8):
        return True
    return False


@dataclass
class TranslationResult:
    text: str
    src_lang: str
    tgt_lang: str
    latency_ms: float
    backend: str = "mock"


class TranslatorAdapter(Protocol):
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def translate(self, text: str, src_lang: str, tgt_lang: str) -> TranslationResult: ...


class DisabledTranslatorAdapter:
    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> TranslationResult:
        return TranslationResult(
            text=text,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            latency_ms=0.0,
            backend="disabled",
        )


class MockTranslatorAdapter:
    def __init__(self, cfg: TranslatorConfig) -> None:
        self.cfg = cfg

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> TranslationResult:
        t0 = time.perf_counter()
        low = (text or "").lower()
        if src_lang.startswith("lin") and tgt_lang.startswith("eng"):
            if "fievre" in low or "maladi" in low or "lopitalo" in low:
                out = "Hello, if someone has a fever, what should they do before going to the hospital?"
            elif "mayi" in low or "komela" in low:
                out = "How can we keep drinking water clean in the village?"
            elif "lelo" in low or "ntalo" in low or "sango" in low and "latest" in low:
                out = "What is the latest weather and news today in Kinshasa?"
            else:
                out = "Neurobiology reports provide evidence to study learning capabilities accurately."
        elif src_lang.startswith("eng") and tgt_lang.startswith("lin"):
            out = (
                "Soki moto azali na fièvre, asengeli komela mayi mingi mpe kopema liboso ya "
                "kokende epai ya munganga soki maladi ezali kowumela."
            )
        elif src_lang.startswith("lin") and tgt_lang.startswith("fra"):
            out = (
                "Les médias neurobiologiques fournissent des données probantes pour "
                "l'analyse des capacités d'apprentissage."
            )
        elif src_lang.startswith("fra") and tgt_lang.startswith("lin"):
            out = (
                "Basango ya neurobiologie epesaka bilembeteli ya solo mpo na kolandela "
                "ndenge mutu ayekolaka. Yango esalisaka balukiluki bázala na bosikisiki mingi."
            )
        else:
            out = text
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranslationResult(
            text=out,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            latency_ms=round(latency_ms, 2),
            backend="mock",
        )


class NLLBCT2TranslatorAdapter:
    """Adaptateur CTranslate2 pour NLLB-200 distillée (bidirectionnel lin_Latn <-> fra_Latn)."""

    def __init__(self, cfg: TranslatorConfig) -> None:
        self.cfg = cfg
        self._tokenizer = None
        self._translator = None
        self.device = resolve_device(cfg.device, cfg.device_index)
        self.compute_type = resolve_compute_type(cfg.compute_type, self.device)

    def load(self) -> None:
        if self._translator is not None and self._tokenizer is not None:
            return
        import ctranslate2
        from transformers import AutoTokenizer

        tok_kwargs = {"local_files_only": True}
        if self.cfg.fix_mistral_regex:
            # Ne jamais activer sur NLLB : sous transformers 5.x cela casse Metaspace (▁ -> Ġ).
            import logging

            logging.getLogger(__name__).warning(
                "fix_mistral_regex=True ignoré pour NLLB (%s) afin d'éviter la corruption des tokens (Ġ).",
                self.cfg.model_path,
            )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_path, **tok_kwargs)
        except TypeError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_path, **tok_kwargs)

        ct2_kwargs = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.device == "cuda":
            ct2_kwargs["device_index"] = self.cfg.device_index
        else:
            ct2_kwargs["intra_threads"] = self.cfg.cpu_threads

        self._translator = ctranslate2.Translator(self.cfg.model_path, **ct2_kwargs)

    def unload(self) -> None:
        if self._translator is None and self._tokenizer is None:
            return
        del self._translator
        del self._tokenizer
        self._translator = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _translate_segments_batch(
        self,
        segments: list[str],
        src_lang: str,
        tgt_lang: str,
        beam_size: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        length_penalty: float = 1.0,
    ) -> list[str]:
        assert self._tokenizer is not None and self._translator is not None
        if not segments:
            return []

        self._tokenizer.src_lang = src_lang
        batch_sz = max(1, int(self.cfg.batch_size))
        outputs: list[str] = []

        for start in range(0, len(segments), batch_sz):
            chunk = segments[start : start + batch_sz]
            source_tokens: list[list[str]] = []
            for seg in chunk:
                encoded = self._tokenizer.encode(seg, add_special_tokens=True)
                source_tokens.append(self._tokenizer.convert_ids_to_tokens(encoded))

            max_src_len = max((len(toks) for toks in source_tokens), default=16)
            # Borne dynamique par phrase pour empêcher un emballement jusqu'à 160 tokens sur une courte phrase.
            max_dec = min(
                int(self.cfg.max_decoding_length),
                max(48, int(max_src_len * 2.5) + 20),
            )
            results = self._translator.translate_batch(
                source_tokens,
                target_prefix=[[tgt_lang]] * len(source_tokens),
                beam_size=max(1, int(beam_size)),
                max_decoding_length=max_dec,
                no_repeat_ngram_size=max(0, int(no_repeat_ngram_size)),
                repetition_penalty=float(repetition_penalty),
                length_penalty=float(length_penalty),
            )
            for res in results:
                tokens = res.hypotheses[0]
                if tokens and tokens[0] == tgt_lang:
                    tokens = tokens[1:]
                ids = self._tokenizer.convert_tokens_to_ids(tokens)
                outputs.append(self._tokenizer.decode(ids, skip_special_tokens=True).strip())

        return outputs

    def _recover_degenerate_segment(self, seg: str, src_lang: str, tgt_lang: str, current_out: str) -> str:
        """Tente de récupérer automatiquement une phrase victime d'une boucle morphologique NLLB."""
        retry_beam = max(4, int(self.cfg.beam_size))
        # Passe 1 : beam search plus large + légère pénalité de répétition (garde no_repeat_ngram_size=3
        # pour éviter le basculement vers le français sur les bigrammes lingala courants).
        cand1 = self._translate_segments_batch(
            [seg],
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            beam_size=retry_beam,
            repetition_penalty=1.08,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
        )[0]
        if not is_degenerate_translation(seg, cand1):
            return cand1

        # Passe 2 : si la phrase contient des sous-clauses (, ou ;), les traduire séparément
        clauses = [c.strip() for c in _RE_CLAUSE_SPLIT.split(seg) if c.strip()]
        if len(clauses) >= 2:
            tr_clauses = self._translate_segments_batch(
                clauses,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                beam_size=retry_beam,
                repetition_penalty=1.12,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
            )
            cand2 = ", ".join(c for c in tr_clauses if c).strip()
            if cand2 and not is_degenerate_translation(seg, cand2):
                return cand2

        return cand1 or current_out

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> TranslationResult:
        self.load()
        assert self._tokenizer is not None and self._translator is not None

        cleaned = (text or "").strip()
        if not cleaned:
            return TranslationResult(
                text="",
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                latency_ms=0.0,
                backend=f"nllb_ct2:{self.device}:{self.compute_type}:b{self.cfg.beam_size}",
            )

        t0 = time.perf_counter()
        if self.cfg.split_sentences:
            segments, line_counts = split_text_for_nllb(cleaned)
        else:
            segments, line_counts = [cleaned], [1]

        if not segments:
            return TranslationResult(
                text="",
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                latency_ms=0.0,
                backend=f"nllb_ct2:{self.device}:{self.compute_type}:b{self.cfg.beam_size}",
            )

        translated = self._translate_segments_batch(
            segments,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            beam_size=self.cfg.beam_size,
            repetition_penalty=self.cfg.repetition_penalty,
            no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
        )

        # Filet anti-hallucination morphologique : ne déclenche un retry que sur les segments dégénérés.
        for idx, (src_seg, out_seg) in enumerate(zip(segments, translated)):
            if is_degenerate_translation(src_seg, out_seg):
                translated[idx] = self._recover_degenerate_segment(src_seg, src_lang, tgt_lang, out_seg)

        out_lines: list[str] = []
        cursor = 0
        for count in line_counts:
            joined = " ".join(s for s in translated[cursor : cursor + count] if s).strip()
            if joined:
                out_lines.append(joined)
            cursor += count
        out = "\n".join(out_lines).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TranslationResult(
            text=out,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            latency_ms=round(latency_ms, 2),
            backend=f"nllb_ct2:{self.device}:{self.compute_type}:b{self.cfg.beam_size}",
        )


def build_translator_adapter(cfg: TranslatorConfig) -> TranslatorAdapter:
    if cfg.backend == "disabled":
        return DisabledTranslatorAdapter()
    if cfg.backend == "mock":
        return MockTranslatorAdapter(cfg)
    if cfg.backend == "nllb_ct2":
        return NLLBCT2TranslatorAdapter(cfg)
    raise ValueError(f"Backend Translator non supporté : {cfg.backend}")
