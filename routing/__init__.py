"""Offline routing simulation substrate (Phase 0; later phases build on this).

``plotting`` is deliberately not imported here so data-only consumers don't
need matplotlib.
"""

from .data import (
    RoutingDataset,
    build_dataset,
    discover_schema,
    ensure_dataset,
    load_frame,
    select_pair,
)
from .metrics import (
    RoutePoint,
    evaluate_at,
    evaluate_mask,
    oracle_all,
    oracle_pair,
    pareto_front,
    summary_table,
    sweep,
)
from .routers import AlwaysStrong, AlwaysWeak, PromptLengthRouter, RandomRouter, Router

__all__ = [
    "AlwaysStrong",
    "AlwaysWeak",
    "PromptLengthRouter",
    "RandomRouter",
    "RoutePoint",
    "Router",
    "RoutingDataset",
    "build_dataset",
    "discover_schema",
    "ensure_dataset",
    "evaluate_at",
    "evaluate_mask",
    "load_frame",
    "oracle_all",
    "oracle_pair",
    "pareto_front",
    "select_pair",
    "summary_table",
    "sweep",
]
