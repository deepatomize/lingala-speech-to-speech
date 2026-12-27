"""Pipeline vocal Lingala optimisé (PoC Speech-to-Speech).

Architecture modulaire découplée :
  - mode ``pivot``  : ASR (ln) -> TTT (ln->fr) -> LLM (fr) -> clean -> TTT (fr->ln) -> clean -> TTS (ln)
  - mode ``direct`` : ASR (ln) -> LLM (ln) -> clean -> TTS (ln)
"""

from .config import PipelineConfig, load_config
from .orchestrator import LingalaPipeline, PipelineResult, StageTiming

__all__ = [
    "LingalaPipeline",
    "PipelineConfig",
    "PipelineResult",
    "StageTiming",
    "load_config",
]
