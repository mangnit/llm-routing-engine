"""RouterBench data loading, schema discovery, and dataset construction.

The RouterBench 0-shot file is a pickled pandas DataFrame hosted on Hugging Face.
Pickle deserialization executes arbitrary code on load; this is acceptable here
only because ``withmartian/routerbench`` is a known, trusted source. The pickle
predates pandas 3.x, so this module must run under the project venv (pandas <3),
never the global interpreter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_REPO = "withmartian/routerbench"
DATASET_FILE = "routerbench_0shot.pkl"
COST_SUFFIX = "|total_cost"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{DATASET_FILE}"


def ensure_dataset(data_dir: Path) -> Path:
    """Return the local path to the RouterBench 0-shot pickle, downloading if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    local_path = data_dir / DATASET_FILE
    if local_path.exists():
        print(f"[data] using cached {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)")
        return local_path

    from huggingface_hub import hf_hub_download

    print(f"[data] downloading {DATASET_FILE} from {DATASET_REPO} (~100 MB, anonymous)...")
    downloaded = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=DATASET_FILE,
        local_dir=data_dir,
    )
    return Path(downloaded)


def load_frame(pkl_path: Path) -> pd.DataFrame:
    """Unpickle the RouterBench DataFrame, with an actionable error on failure."""
    try:
        df = pd.read_pickle(pkl_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to unpickle {pkl_path} under pandas {pd.__version__}. "
            "The RouterBench pickle predates pandas 3 — run with the project venv "
            "(.venv/bin/python, which pins pandas <3). If the file is corrupt, "
            f"re-download manually: curl -L {DATASET_URL} -o {pkl_path}"
        ) from exc
    if not isinstance(df, pd.DataFrame):
        raise RuntimeError(f"Expected a DataFrame in {pkl_path}, got {type(df)!r}")
    return df


def discover_schema(df: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Map each model to its (quality_column, cost_column) pair, discovered at runtime.

    A model is any column ``m`` for which a sibling ``m|total_cost`` column exists.
    Prints a schema report so surprises surface immediately instead of silently.
    """
    models: dict[str, tuple[str, str]] = {}
    for col in df.columns:
        if col.endswith(COST_SUFFIX):
            model = col.removesuffix(COST_SUFFIX)
            if model in df.columns:
                models[model] = (model, col)

    print(f"[schema] {len(df)} rows x {len(df.columns)} columns")
    print(f"[schema] columns: {list(df.columns)}")
    print(f"[schema] discovered {len(models)} models: {sorted(models)}")
    if "eval_name" in df.columns:
        print("[schema] eval_name distribution:")
        print(df["eval_name"].value_counts().to_string())
    for model, (qcol, _) in sorted(models.items()):
        q = pd.to_numeric(df[qcol], errors="coerce")
        lo, hi = float(q.min()), float(q.max())
        if lo < 0.0 or hi > 1.0:
            print(f"[schema] WARNING: {model} quality outside [0,1]: min={lo:.4f} max={hi:.4f}")
    if not models:
        raise RuntimeError(
            f"No '<model>{COST_SUFFIX}' column pairs found — RouterBench schema has "
            f"changed. Inspect the printed column list above."
        )
    return models


def select_pair(
    df: pd.DataFrame,
    models: dict[str, tuple[str, str]],
    weak_hint: str,
    strong_hint: str,
) -> tuple[str, str]:
    """Resolve weak/strong hints to discovered model names (case-insensitive substring).

    Falls back loudly: cheapest mean cost as weak, highest mean quality as strong.
    """

    def match(hint: str) -> str | None:
        hits = sorted(m for m in models if hint.lower() in m.lower())
        if len(hits) > 1:
            print(f"[pair] hint '{hint}' matched {hits}; using '{hits[0]}'")
        return hits[0] if hits else None

    weak = match(weak_hint)
    if weak is None:
        costs = {m: float(pd.to_numeric(df[c], errors="coerce").mean()) for m, (_, c) in models.items()}
        weak = min(costs, key=lambda m: costs[m])
        print(f"[pair] WARNING: weak hint '{weak_hint}' matched nothing; using cheapest model: {weak}")

    strong = match(strong_hint)
    if strong is None:
        quals = {m: float(pd.to_numeric(df[q], errors="coerce").mean()) for m, (q, _) in models.items()}
        strong = max(quals, key=lambda m: quals[m])
        print(f"[pair] WARNING: strong hint '{strong_hint}' matched nothing; using highest-quality model: {strong}")

    if weak == strong:
        raise ValueError(f"weak and strong hints resolved to the same model: {weak}")
    print(f"[pair] weak = {weak} | strong = {strong}")
    return weak, strong


@dataclass(frozen=True)
class RoutingDataset:
    """Offline routing dataset: per-query outcomes for every model, plus the chosen pair."""

    prompts: list[str]
    eval_names: np.ndarray
    model_names: tuple[str, ...]
    quality: np.ndarray  # shape (n_queries, n_models); NaN = missing outcome
    cost: np.ndarray  # shape (n_queries, n_models), USD per query; NaN = missing
    weak_idx: int
    strong_idx: int

    @property
    def n(self) -> int:
        return len(self.prompts)

    @property
    def weak_name(self) -> str:
        return self.model_names[self.weak_idx]

    @property
    def strong_name(self) -> str:
        return self.model_names[self.strong_idx]

    @property
    def weak_quality(self) -> np.ndarray:
        return self.quality[:, self.weak_idx]

    @property
    def strong_quality(self) -> np.ndarray:
        return self.quality[:, self.strong_idx]

    @property
    def weak_cost(self) -> np.ndarray:
        return self.cost[:, self.weak_idx]

    @property
    def strong_cost(self) -> np.ndarray:
        return self.cost[:, self.strong_idx]


def subset_dataset(ds: RoutingDataset, idx: np.ndarray) -> RoutingDataset:
    """Row-subset of a dataset (e.g. a held-out split); model axis unchanged."""
    return RoutingDataset(
        prompts=[ds.prompts[i] for i in idx],
        eval_names=ds.eval_names[idx],
        model_names=ds.model_names,
        quality=ds.quality[idx],
        cost=ds.cost[idx],
        weak_idx=ds.weak_idx,
        strong_idx=ds.strong_idx,
    )


def build_dataset(
    df: pd.DataFrame,
    models: dict[str, tuple[str, str]],
    weak: str,
    strong: str,
) -> RoutingDataset:
    """Build numeric matrices; drop rows lacking outcomes for the chosen pair."""
    if "prompt" not in df.columns:
        raise RuntimeError(f"No 'prompt' column; columns are {list(df.columns)}")

    qcol_w, ccol_w = models[weak]
    qcol_s, ccol_s = models[strong]
    pair = df[[qcol_w, ccol_w, qcol_s, ccol_s]].apply(pd.to_numeric, errors="coerce")
    keep = pair.notna().all(axis=1)
    dropped = int((~keep).sum())
    if dropped:
        print(f"[data] dropped {dropped} rows with NaN outcomes for the {weak}/{strong} pair")
    sub = df.loc[keep]

    names = tuple(sorted(models))
    quality = np.column_stack(
        [pd.to_numeric(sub[models[m][0]], errors="coerce").to_numpy(dtype=float) for m in names]
    )
    cost = np.column_stack(
        [pd.to_numeric(sub[models[m][1]], errors="coerce").to_numpy(dtype=float) for m in names]
    )
    prompts = [str(p) for p in sub["prompt"].tolist()]
    eval_names = (
        sub["eval_name"].astype(str).to_numpy()
        if "eval_name" in sub.columns
        else np.full(len(sub), "unknown")
    )
    print(f"[data] built dataset: {len(prompts)} queries x {len(names)} models")
    return RoutingDataset(
        prompts=prompts,
        eval_names=eval_names,
        model_names=names,
        quality=quality,
        cost=cost,
        weak_idx=names.index(weak),
        strong_idx=names.index(strong),
    )
