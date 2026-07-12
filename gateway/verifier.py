"""Serving-side cascade verifier: off-ramp [4] in the architecture.

Wraps the trained ``VerifierParams`` (artifacts/verifier) with the spec §2.2
gate: accept the weak tier's answer iff g(q, a) ≥ τ, else the gateway
escalates to the strong tier. The scorer is external by construction (a
trained head over frozen embeddings) — never the weak model's self-assessment.

Answer embedding runs through the shared ``Embedder`` (worker thread), so the
event loop never blocks on torch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from routing.learned import load_json_config
from routing.verifier import VerifierParams

from .cache import Embedder


class VerifierGate:
    def __init__(self, params: VerifierParams, tau: float, embedder: Embedder) -> None:
        self._params = params
        self.tau = tau
        self._embedder = embedder

    async def score(self, v_q: np.ndarray, answer_text: str) -> float:
        """g(q, a) ∈ [0, 1] for a query embedding + the weak tier's answer text."""
        v_a = await self._embedder.encode(answer_text)
        return float(self._params.score(v_q, v_a)[0])

    def passes(self, g: float) -> bool:
        return g >= self.tau

    @classmethod
    def load(cls, artifact_dir: Path, embedder: Embedder, *, tau: float | None = None) -> VerifierGate:
        """Load trained weights; τ defaults to the artifact config's calibrated value."""
        params = VerifierParams.load(artifact_dir)
        config = load_json_config(artifact_dir)
        return cls(
            params=params,
            tau=float(tau if tau is not None else config["tau_default"]),
            embedder=embedder,
        )
