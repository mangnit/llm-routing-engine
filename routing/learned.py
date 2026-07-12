"""Learned predictive router (spec §2.1): P_θ(strong ≻ weak | q).

Matrix-factorization parameterization over a frozen query embedding v_q and
learned per-model vectors m, squashed with a sigmoid:

    P_θ(strong ≻ weak | q) = σ( v_qᵀ W (m_strong − m_weak) )

trained by minimizing BCE over preference labels y ∈ {weak_wins, strong_wins}.
With a single (weak, strong) pair the bilinear form collapses at inference to
one vector: σ(v_q · w + b) with w = W(m_s − m_w) — the MF structure is kept at
train time for spec fidelity (and extension to >2 models), and the collapsed
weights are what ships in ``artifacts/`` so gateway serving is numpy-only.

Torch is imported lazily inside ``train_mf`` — the gateway imports this module
for ``MFParams`` and must not pay the torch import.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import RoutingDataset

WEIGHTS_FILE = "weights.npz"
CONFIG_FILE = "config.json"


def load_json_config(artifact_dir: Path) -> dict:
    """Read an artifact directory's config.json (thresholds, metrics, metadata)."""
    return json.loads((artifact_dir / CONFIG_FILE).read_text())


def preference_labels(ds: RoutingDataset) -> np.ndarray:
    """y = 1 iff strong is strictly better; ties → 0 (weak suffices — matches oracle_pair)."""
    return (ds.strong_quality > ds.weak_quality).astype(np.float32)


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic with average ranks (tie-safe)."""
    y_true = np.asarray(y_true, dtype=bool)
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="stable")
    ranks = np.empty(len(y_score), dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # average ranks over ties
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    u = ranks[y_true].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


@dataclass(frozen=True)
class MFParams:
    """Collapsed router weights: P(strong ≻ weak | q) = σ(v_q · w + b)."""

    w: np.ndarray  # (dim,) float32
    b: float
    embed_model: str

    @property
    def dim(self) -> int:
        return int(self.w.shape[0])

    def predict(self, vecs: np.ndarray) -> np.ndarray:
        """Probabilities for (n, dim) or (dim,) L2-normalized embeddings."""
        vecs = np.atleast_2d(np.asarray(vecs, dtype=np.float32))
        z = vecs @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, out_dir: Path, extra_config: dict | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / WEIGHTS_FILE, w=self.w.astype(np.float32), b=np.float32(self.b))
        config = {"embed_model": self.embed_model, "dim": self.dim, **(extra_config or {})}
        (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2))

    @classmethod
    def load(cls, artifact_dir: Path) -> MFParams:
        data = np.load(artifact_dir / WEIGHTS_FILE)
        config = json.loads((artifact_dir / CONFIG_FILE).read_text())
        return cls(w=data["w"].astype(np.float32), b=float(data["b"]), embed_model=config["embed_model"])


def train_mf(
    train_vecs: np.ndarray,
    train_y: np.ndarray,
    val_vecs: np.ndarray,
    val_y: np.ndarray,
    *,
    embed_model: str,
    rank: int = 64,
    epochs: int = 60,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> tuple[MFParams, dict]:
    """Train the bilinear MF head; return collapsed params + training history.

    Early-stops on validation AUC; restores the best epoch's weights.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    dim = train_vecs.shape[1]

    class MFNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.W = nn.Linear(dim, rank, bias=False)  # projection W: R^dim → R^rank
            self.model_vecs = nn.Embedding(2, rank)  # [0]=weak, [1]=strong
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, v: torch.Tensor) -> torch.Tensor:
            diff = self.model_vecs.weight[1] - self.model_vecs.weight[0]  # m_s − m_w
            return self.W(v) @ diff + self.bias

    net = MFNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(np.ascontiguousarray(train_vecs, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(train_y, dtype=np.float32))
    xv = torch.from_numpy(np.ascontiguousarray(val_vecs, dtype=np.float32))

    best_auc, best_state, best_epoch, since_best = -1.0, None, -1, 0
    history: list[dict] = []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for start in range(0, len(xt), batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(net(xv)).numpy()
        val_auc = auc_score(val_y.astype(bool), val_probs)
        history.append({"epoch": epoch, "train_bce": total / len(xt), "val_auc": val_auc})
        marker = ""
        if val_auc > best_auc:
            best_auc, best_epoch, since_best = val_auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            marker = " *"
        else:
            since_best += 1
        print(f"[train] epoch {epoch:3d}  bce={total / len(xt):.4f}  val_auc={val_auc:.4f}{marker}")
        if since_best >= patience:
            print(f"[train] early stop (no val AUC gain for {patience} epochs)")
            break

    assert best_state is not None
    net.load_state_dict(best_state)
    with torch.no_grad():
        diff = net.model_vecs.weight[1] - net.model_vecs.weight[0]
        w = (net.W.weight.T @ diff).numpy().astype(np.float32)  # W is (rank, dim) in nn.Linear
        b = float(net.bias.item())
    params = MFParams(w=w, b=b, embed_model=embed_model)
    return params, {"best_epoch": best_epoch, "best_val_auc": best_auc, "rank": rank, "history": history}


class LearnedRouter:
    """MFParams wrapped in the Phase 0 ``Router`` protocol for offline sweeps.

    ``scores(ds)`` = P_θ(strong ≻ weak | q) per query, so ``metrics.sweep`` over
    α evaluates the learned policy with the exact machinery the baselines use.
    Embeddings can be passed pre-computed (training scripts have them already)
    or are computed via the cached corpus embedder.
    """

    name = "learned-mf"

    def __init__(self, params: MFParams, vecs: np.ndarray | None = None) -> None:
        self._params = params
        self._vecs = vecs

    def scores(self, ds: RoutingDataset) -> np.ndarray:
        vecs = self._vecs
        if vecs is None or len(vecs) != ds.n:
            from .embeddings import embed_corpus

            vecs = embed_corpus(ds.prompts, model_name=self._params.embed_model, tag="prompts")
            self._vecs = vecs
        return self._params.predict(vecs)
