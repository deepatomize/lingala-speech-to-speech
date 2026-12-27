from __future__ import annotations

import math
import re
from typing import Any

_RE_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)
_RE_SPACE = re.compile(r"\s+")


def normalize_for_eval(text: str) -> str:
    """Normalisation simple et transparente pour comparer ASR / référence."""
    out = (text or "").lower().strip()
    out = _RE_PUNCT.sub(" ", out)
    out = _RE_SPACE.sub(" ", out).strip()
    return out


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # suppression
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate (0.0 = parfait). Retourne >1.0 si beaucoup d'insertions."""
    ref_words = normalize_for_eval(reference).split()
    hyp_words = normalize_for_eval(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (0.0 = parfait)."""
    ref = normalize_for_eval(reference)
    hyp = normalize_for_eval(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def check_start_truncation(reference: str, hypothesis: str) -> bool:
    """Détecte si la toute première syllabe/mot semble coupée (ex: 'basango' -> 'go')."""
    ref_words = normalize_for_eval(reference).split()
    hyp_words = normalize_for_eval(hypothesis).split()
    if not ref_words or not hyp_words:
        return bool(ref_words) and not bool(hyp_words)
    first_ref = ref_words[0]
    first_hyp = hyp_words[0]
    if first_hyp == first_ref:
        return False
    # Cas typique du notebook : "basango" tronqué en "go" (suffixe du 1er mot)
    if len(first_hyp) >= 2 and first_ref.endswith(first_hyp) and len(first_hyp) < len(first_ref):
        return True
    # Ou le 1er mot de référence est purement absent et le 2e mot est déjà en tête
    if len(ref_words) >= 2 and first_hyp == ref_words[1]:
        return True
    return False


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 2),
        "min": round(min(values), 2),
        "p50": round(percentile(values, 50), 2),
        "p95": round(percentile(values, 95), 2),
        "max": round(max(values), 2),
    }


def get_memory_snapshot() -> dict[str, Any]:
    """Retourne un instantané RAM / VRAM si les bibliothèques sont disponibles."""
    snap: dict[str, Any] = {}
    try:
        import resource

        # Sur Linux ru_maxrss est en Ko
        snap["ram_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            gpus = []
            for idx in range(torch.cuda.device_count()):
                gpus.append(
                    {
                        "index": idx,
                        "allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1),
                        "reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 1),
                        "peak_allocated_mb": round(
                            torch.cuda.max_memory_allocated(idx) / (1024 * 1024), 1
                        ),
                    }
                )
            snap["cuda"] = gpus
    except Exception:
        pass
    return snap
