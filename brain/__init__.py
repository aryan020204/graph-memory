"""brain -- a brain-inspired cognitive architecture for LLM agents.

See ARCHITECTURE.md for the full design. Implemented so far:
  * Hippocampus     -- long-term associative memory (graph + vector)
  * WorkingMemory   -- fast, TTL-decaying store of what's active now
  * embeddings      -- pluggable text->vector backends
"""

from .amygdala import Amygdala, AffectSignal
from .embeddings import Embedder, HashEmbedder, cosine
from .hippocampus import (
    Hippocampus,
    MemoryNode,
    RecognitionSignal,
    PROV_EXPERIENCE,
    PROV_TRUSTED,
    PROV_UNTRUSTED,
    PROV_USER,
)
from .identity import SelfModel
from .llm import ChatModel, OllamaChat, OllamaEmbedder
from .prefrontal import DeliberationResult, PrefrontalCortex
from .tone import ToneSignal, appraise_tone
from .values import ValueSignal, ValueSystem
from .workspace import Candidate, CycleResult, GroundingReport, Mind
from .working_memory import WorkingMemory

__all__ = [
    "Embedder",
    "HashEmbedder",
    "cosine",
    "Hippocampus",
    "MemoryNode",
    "RecognitionSignal",
    "WorkingMemory",
    "OllamaChat",
    "OllamaEmbedder",
    "ChatModel",
    "PrefrontalCortex",
    "DeliberationResult",
    "ValueSystem",
    "ValueSignal",
    "ToneSignal",
    "appraise_tone",
    "Mind",
    "Candidate",
    "CycleResult",
    "GroundingReport",
    "Amygdala",
    "AffectSignal",
    "SelfModel",
    "PROV_EXPERIENCE",
    "PROV_USER",
    "PROV_TRUSTED",
    "PROV_UNTRUSTED",
]
