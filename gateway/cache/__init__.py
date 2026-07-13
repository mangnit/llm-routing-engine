"""Dual-layer response cache: exact-match (Redis) and semantic (FAISS + Redis)."""

from .embedding import Embedder
from .exact import ExactCache
from .semantic import SemanticCache, SemanticLookup, load_thresholds

__all__ = ["Embedder", "ExactCache", "SemanticCache", "SemanticLookup", "load_thresholds"]
