"""Visualización interactiva 2D del espacio latente (fused_representation 512D)."""

from __future__ import annotations

from typing import Optional
import numpy as np
from matplotlib.figure import Figure

from config import PALETTE
from core.latent_analysis import LatentProjection


def plot_latent_manifold(
    fig: Figure,
    projection: LatentProjection,
    color_values: np.ndarray,
    color_label: str,
    indices: np.ndarray,
    highlighted_dataset_idx: Optional[int] = None,
    cmap: str = "plasma",
    publication_style: bool = False,
):
    """Grafica el manifold 2D del espacio latente y devuelve el PathCollection (picker activo)."""
    fig.clear()
    dark_mode = not publication_style
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    ax_bg = PALETTE.bg_panel if dark_mode else "#F8FAFC"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    ax = fig.add_subplot(111)
    ax.set_facecolor(ax_bg)

    coords = projection.coords_2d
    c_vals = np.asarray(color_values, dtype=np.float64)
    vmax = float(np.nanpercentile(c_vals, 98)) if np.any(np.isfinite(c_vals)) else 1.0
    vmin = float(np.nanpercentile(c_vals, 2)) if np.any(np.isfinite(c_vals)) else 0.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=c_vals,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=26,
        alpha=0.82,
        edgecolors="none",
        picker=5,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(color_label, color=fg, fontsize=11)
    cbar.ax.yaxis.set_tick_params(color=fg, labelcolor=fg)

    if highlighted_dataset_idx is not None:
        matches = np.where(indices == highlighted_dataset_idx)[0]
        if matches.size > 0:
            pos = int(matches[0])
            ax.scatter(
                [coords[pos, 0]],
                [coords[pos, 1]],
                s=220,
                marker="*",
                color="#FBBF24",
                edgecolors="#111827",
                linewidths=1.2,
                zorder=10,
                label=f"Galaxia actual (#{highlighted_dataset_idx})",
            )
            ax.legend(loc="upper right", facecolor=bg, labelcolor=fg, edgecolor=PALETTE.border)

    if projection.method == "PCA" and projection.explained_variance is not None:
        v1, v2 = projection.explained_variance
        ax.set_xlabel(f"PC 1 ({v1:.1f}% varianza)", color=fg, fontsize=11)
        ax.set_ylabel(f"PC 2 ({v2:.1f}% varianza)", color=fg, fontsize=11)
    else:
        ax.set_xlabel(f"{projection.method} Dim 1", color=fg, fontsize=11)
        ax.set_ylabel(f"{projection.method} Dim 2", color=fg, fontsize=11)

    ax.set_title(
        f"Espacio Latente Conjunto (fused_representation 512D) — {projection.method} | N = {len(indices):,}",
        color=fg,
        fontsize=12,
        fontweight="bold",
    )
    ax.tick_params(colors=fg)
    for spine in ax.spines.values():
        spine.set_color(PALETTE.border if dark_mode else "#334155")

    fig.tight_layout()
    return sc