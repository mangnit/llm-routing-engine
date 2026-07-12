"""Serving-side predictive router: off-ramp [3] in the architecture.

Wraps the trained ``MFParams`` (artifacts/router) with the spec §2.1 decision
rule: route to strong iff P_θ(strong ≻ weak | q) ≥ α. Pure numpy over an
already-computed query embedding — no torch, no FastAPI knowledge.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from routing.learned import MFParams, load_json_config

TIER_WEAK = "weak"
TIER_STRONG = "strong"


class RouterGate:
    def __init__(self, params: MFParams, alpha: float, weak_model: str, strong_model: str) -> None:
        self._params = params
        self.alpha = alpha
        self.weak_model = weak_model
        self.strong_model = strong_model

    @property
    def embed_model(self) -> str:
        return self._params.embed_model

    def prob_strong(self, v_q: np.ndarray) -> float:
        """P_θ(strong ≻ weak | q) for one L2-normalized query embedding."""
        return float(self._params.predict(v_q)[0])

    def decide(self, v_q: np.ndarray) -> tuple[str, float]:
        """(tier, probability) under the win-rate rule: prob ≥ α → strong."""
        prob = self.prob_strong(v_q)
        return (TIER_STRONG if prob >= self.alpha else TIER_WEAK), prob

    @classmethod
    def load(
        cls,
        artifact_dir: Path,
        *,
        alpha: float | None = None,
        weak_model: str = "",
        strong_model: str = "",
    ) -> RouterGate:
        """Load trained weights; α and model names default to the artifact config."""
        params = MFParams.load(artifact_dir)
        config = load_json_config(artifact_dir)
        return cls(
            params=params,
            alpha=float(alpha if alpha is not None else config["alpha_default"]),
            weak_model=weak_model or config["weak_model"],
            strong_model=strong_model or config["strong_model"],
        )
