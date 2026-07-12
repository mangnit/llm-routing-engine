"""Sentence-transformers embedder for the semantic cache.

The model is loaded lazily (first call) or explicitly via ``warmup`` at app
startup; encoding runs in a worker thread so the event loop never blocks on
torch. Vectors are L2-normalized so FAISS inner product = cosine similarity.
"""

from __future__ import annotations

import asyncio
import threading

import numpy as np


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    print(f"[embed] loading {self.model_name} (first use may download the model)...")
                    self._model = SentenceTransformer(self.model_name, device="cpu")
                    print(f"[embed] ready, dim={self.dim}")
        return self._model

    @property
    def dim(self) -> int:
        model = self._ensure_model()
        # Renamed in sentence-transformers 5.x; support the whole pinned range.
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def encode_sync(self, text: str) -> np.ndarray:
        """Return a float32, L2-normalized embedding of shape (dim,)."""
        model = self._ensure_model()
        vec = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec[0], dtype=np.float32)

    async def encode(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self.encode_sync, text)

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_model)
