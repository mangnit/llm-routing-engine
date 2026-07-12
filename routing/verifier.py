"""Cascade verifier g(q, a) ∈ [0, 1] (spec §2.2, FrugalGPT-style).

An *external* scorer of the weak model's answer — never the weak model's
self-assessment. Frozen MiniLM embeds the query and the answer; a small MLP
head over interaction features predicts P(weak answer is acceptable):

    g(q, a) = σ( MLP([v_q, v_a, v_q ⊙ v_a, |v_q − v_a|]) )

Gate: accept the weak answer iff g(q, a) ≥ τ, else escalate to the strong tier.

Trained with BCE on RouterBench's recorded weak-model quality (soft targets —
most eval scores are 0/1, mt-bench is fractional). Honest caveat: on
multiple-choice benchmarks the weak answer is a single letter, so the answer
embedding carries little signal there and g(·) leans on query difficulty.

Torch is imported lazily inside ``train_verifier_head``; the gateway only ever
touches the numpy ``VerifierParams``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .learned import CONFIG_FILE, WEIGHTS_FILE, auc_score


def verifier_features(v_q: np.ndarray, v_a: np.ndarray) -> np.ndarray:
    """Interaction features for (n, d) query/answer embeddings → (n, 4d)."""
    v_q, v_a = np.atleast_2d(v_q), np.atleast_2d(v_a)
    return np.concatenate([v_q, v_a, v_q * v_a, np.abs(v_q - v_a)], axis=1).astype(np.float32)


@dataclass(frozen=True)
class VerifierParams:
    """Numpy MLP: g = σ(relu(x·W1 + b1)·W2 + b2). Layer weights stored (in, out)."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    embed_model: str

    @property
    def feature_dim(self) -> int:
        return int(self.w1.shape[0])

    def score(self, v_q: np.ndarray, v_a: np.ndarray) -> np.ndarray:
        """g(q, a) for one pair (d,)/(d,) or batches (n, d)/(n, d) → (n,)."""
        x = verifier_features(v_q, v_a)
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        z = h @ self.w2 + self.b2
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, out_dir: Path, extra_config: dict | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_dir / WEIGHTS_FILE,
            w1=self.w1.astype(np.float32), b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32), b2=np.float32(self.b2),
        )
        config = {"embed_model": self.embed_model, "feature_dim": self.feature_dim, **(extra_config or {})}
        (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2))

    @classmethod
    def load(cls, artifact_dir: Path) -> VerifierParams:
        data = np.load(artifact_dir / WEIGHTS_FILE)
        config = json.loads((artifact_dir / CONFIG_FILE).read_text())
        return cls(
            w1=data["w1"].astype(np.float32), b1=data["b1"].astype(np.float32),
            w2=data["w2"].astype(np.float32), b2=float(data["b2"]),
            embed_model=config["embed_model"],
        )


def train_verifier_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    embed_model: str,
    hidden: int = 256,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    seed: int = 42,
) -> tuple[VerifierParams, dict]:
    """Train the MLP head on verifier features; soft BCE targets in [0, 1].

    Early-stops on validation AUC against binarized labels (quality ≥ 0.5).
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(train_x.shape[1], hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32))
    yt = torch.from_numpy(np.clip(train_y, 0.0, 1.0).astype(np.float32))
    xv = torch.from_numpy(np.ascontiguousarray(val_x, dtype=np.float32))
    val_bin = np.clip(val_y, 0.0, 1.0) >= 0.5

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
            loss = loss_fn(net(xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(net(xv).squeeze(-1)).numpy()
        val_auc = auc_score(val_bin, val_probs)
        history.append({"epoch": epoch, "train_bce": total / len(xt), "val_auc": val_auc})
        marker = ""
        if val_auc > best_auc:
            best_auc, best_epoch, since_best = val_auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            marker = " *"
        else:
            since_best += 1
        print(f"[train-g] epoch {epoch:3d}  bce={total / len(xt):.4f}  val_auc={val_auc:.4f}{marker}")
        if since_best >= patience:
            print(f"[train-g] early stop (no val AUC gain for {patience} epochs)")
            break

    assert best_state is not None
    net.load_state_dict(best_state)
    with torch.no_grad():
        params = VerifierParams(
            w1=net[0].weight.numpy().T.astype(np.float32),
            b1=net[0].bias.numpy().astype(np.float32),
            w2=net[2].weight.numpy().reshape(-1).astype(np.float32),
            b2=float(net[2].bias.item()),
            embed_model=embed_model,
        )
    return params, {"best_epoch": best_epoch, "best_val_auc": best_auc, "hidden": hidden, "history": history}
