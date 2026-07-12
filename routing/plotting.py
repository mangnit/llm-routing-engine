"""The Phase 0 Pareto figure. Headless-safe: Agg backend set before pyplot import."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

from .metrics import RoutePoint

# Palette (colorblind-checked, light surface)
BLUE = "#2a78d6"  # threshold-router sweep
GRAY = "#898781"  # random-mix reference
YELLOW = "#eda100"  # always-weak
GREEN = "#008300"  # always-strong
VIOLET = "#4a3aa7"  # oracles
INK = "#0b0b0b"
SURFACE = "#fcfcfb"
GRID = "#e1e0d9"
SPINE = "#c3c2b7"
LABEL = "#52514e"


def plot_pareto(
    *,
    threshold_sweep: Sequence[RoutePoint],
    random_sweep: Sequence[RoutePoint],
    always_weak: RoutePoint,
    always_strong: RoutePoint,
    oracles: Sequence[RoutePoint],
    front: Sequence[RoutePoint],
    weak_name: str,
    strong_name: str,
    out_path: Path,
    log_x: bool = False,
    threshold_label: str = "threshold router (prompt length)",
    title: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    rs = sorted(random_sweep, key=lambda p: p.cost_per_query)
    ax.plot(
        [p.cost_per_query for p in rs],
        [p.mean_quality for p in rs],
        linestyle="--",
        linewidth=2,
        color=GRAY,
        marker="o",
        markersize=3.5,
        label="random mix (p strong swept)",
        zorder=2,
    )

    ts = sorted(threshold_sweep, key=lambda p: p.cost_per_query)
    ax.plot(
        [p.cost_per_query for p in ts],
        [p.mean_quality for p in ts],
        linestyle="-",
        linewidth=2,
        color=BLUE,
        marker="o",
        markersize=6,
        markeredgecolor=SURFACE,
        markeredgewidth=1.2,
        label=threshold_label,
        zorder=3,
    )

    for point, color, label, dx, dy in (
        (always_weak, YELLOW, f"always-weak\n({weak_name})", 8, -14),
        (always_strong, GREEN, f"always-strong\n({strong_name})", 8, -18),
    ):
        ax.scatter(
            point.cost_per_query, point.mean_quality,
            marker="D", s=90, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=5,
        )
        ax.annotate(
            label,
            (point.cost_per_query, point.mean_quality),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=8.5, color=LABEL,
        )

    for i, point in enumerate(oracles):
        ax.scatter(
            point.cost_per_query, point.mean_quality,
            marker="*", s=220, color=VIOLET, edgecolor=SURFACE, linewidth=1.0, zorder=5,
        )
        ax.annotate(
            f"{point.router} — upper bound",
            (point.cost_per_query, point.mean_quality),
            textcoords="offset points", xytext=(8, 6 if i == 0 else -14),
            fontsize=8.5, color=VIOLET,
        )

    ax.scatter(
        [p.cost_per_query for p in front],
        [p.mean_quality for p in front],
        facecolors="none", edgecolors=INK, s=130, linewidth=1.3,
        label="Pareto-optimal (achievable)", zorder=4,
    )

    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("cost per query (USD)", color=LABEL)
    ax.set_ylabel("mean quality (RouterBench score)", color=LABEL)
    ax.set_title(
        title or f"Phase 0 — RouterBench cost/quality frontier: {weak_name} vs {strong_name}",
        color=INK, fontsize=12,
    )
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=LABEL)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
