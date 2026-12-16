"""Gráfica pop-out de regresión de redshift (Figura 3 del artículo / plot_redshift_v2.py)."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle

from config import PALETTE


def plot_popout_redshift(
    fig: Figure,
    z_photo: np.ndarray,
    z_spec: np.ndarray,
    categories: list[str],
    values: list[float],
    low_z_limit: float = 0.4,
    publication_style: bool = True,
):
    """
    Reproduce popout_plot_predictions de plot_redshift_v2.py con diseño limpio sin recortes:
    - Panel derecho: Histograma 2D (LogNorm, viridis) + línea 1:1.
    - Panel inferior izquierdo: Zoom en [0, low_z_limit] conectado al panel principal.
    - Panel superior izquierdo: Barras comparativas de dispersión (sigma_NMAD).
    """
    fig.clear()
    dark_mode = not publication_style
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    z_photo = np.asarray(z_photo, dtype=np.float64)
    z_spec = np.asarray(z_spec, dtype=np.float64)
    # Filtrar valores no finitos o centinelas negativos (ej. -99)
    valid = np.isfinite(z_photo) & np.isfinite(z_spec) & (z_spec >= 0.0) & (z_photo >= 0.0)
    #valid = np.isfinite(z_photo) & np.isfinite(z_spec)
    z_photo, z_spec = z_photo[valid], z_spec[valid]

    font_family = "serif" if publication_style else "sans-serif"
    gs = fig.add_gridspec(
        2, 2, width_ratios=[0.75, 1.35], height_ratios=[0.85, 1.0], wspace=0.28, hspace=0.32
    )

    ax_bar = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[:, 1])

    # 1) Histograma 2D principal (con validación de conteos positivos para LogNorm)
    z_max = float(max(np.max(z_spec), np.max(z_photo), 4.0)) if z_spec.size else 4.0
    lims = [0.0, min(z_max, 4.5)]
    counts_main, _, _ = np.histogram2d(z_spec, z_photo, bins=200, range=[lims, lims])
    norm_main = LogNorm() if np.max(counts_main) > 0 else None

    h = ax_main.hist2d(z_spec, z_photo, bins=200, range=[lims, lims], norm=norm_main, cmap="viridis")
    cbar = fig.colorbar(h[3], ax=ax_main, pad=0.02)
    cbar.set_label("Counts", color=fg, fontfamily=font_family, fontsize=11)
    cbar.ax.yaxis.set_tick_params(color=fg, labelcolor=fg)

    ax_main.plot(lims, lims, color="red", lw=1.8, ls="--", label="1:1 line")
    ax_main.set_xlim(lims)
    ax_main.set_ylim(lims)
    ax_main.set_xlabel(r"$z_{\mathrm{spec}}$", color=fg, fontsize=14, fontfamily=font_family)
    ax_main.set_ylabel(r"$z_{\mathrm{pred}}$", color=fg, fontsize=14, fontfamily=font_family)
    ax_main.set_title(
        "Redshift Regression (Full Range)",
        color=fg,
        fontsize=12,
        fontweight="bold",
        fontfamily=font_family,
    )
    ax_main.legend(loc="upper left", frameon=True, facecolor=bg, labelcolor=fg)

    rect = Rectangle(
        (0.0, 0.0),
        low_z_limit,
        low_z_limit,
        linewidth=1.2,
        edgecolor="#FBBF24" if dark_mode else "0.35",
        facecolor="none",
        zorder=5,
    )
    ax_main.add_patch(rect)

    # 2) Zoom en bajo redshift (0 - 0.4)
    low_mask = (z_spec >= 0.0) & (z_spec <= low_z_limit) & (z_photo >= 0.0) & (z_photo <= low_z_limit)
    if np.any(low_mask):
        counts_zoom, _, _ = np.histogram2d(
            z_spec[low_mask],
            z_photo[low_mask],
            bins=120,
            range=[[0.0, low_z_limit], [0.0, low_z_limit]],
        )
        norm_zoom = LogNorm() if np.max(counts_zoom) > 0 else None
        ax_zoom.hist2d(
            z_spec[low_mask],
            z_photo[low_mask],
            bins=120,
            range=[[0.0, low_z_limit], [0.0, low_z_limit]],
            norm=norm_zoom,
            cmap="viridis",
        )
    ax_zoom.plot([0.0, low_z_limit], [0.0, low_z_limit], color="red", lw=1.5, ls="--")
    ax_zoom.set_xlim(0.0, low_z_limit)
    ax_zoom.set_ylim(0.0, low_z_limit)
    ax_zoom.set_xticks([0.0, low_z_limit / 2, low_z_limit])
    ax_zoom.set_yticks([0.0, low_z_limit / 2, low_z_limit])
    ax_zoom.set_xlabel(r"$z_{\mathrm{spec}}$", color=fg, fontsize=11, fontfamily=font_family)
    ax_zoom.set_ylabel(r"$z_{\mathrm{pred}}$", color=fg, fontsize=11, fontfamily=font_family)
    ax_zoom.set_title(
        f"Low-z Zoom (0 – {low_z_limit})",
        color=fg,
        fontsize=10.5,
        fontweight="bold",
        fontfamily=font_family,
    )

    conn_color = "#FBBF24" if dark_mode else "0.5"
    for xy_zoom, xy_main in [
        ((low_z_limit, low_z_limit), (0.0, low_z_limit)),
        ((low_z_limit, 0.0), (0.0, 0.0)),
    ]:
        con = ConnectionPatch(
            xyA=xy_zoom,
            coordsA=ax_zoom.transData,
            xyB=xy_main,
            coordsB=ax_main.transData,
            color=conn_color,
            lw=0.9,
            ls=":",
        )
        fig.add_artist(con)

    # 3) Gráfico de barras de dispersión (Low-Redshift Prediction Scatter)
    bar_colors = [PALETTE.accent_purple if dark_mode else "rebeccapurple"] * len(categories)
    if categories and values:
        bars = ax_bar.bar(categories, values, color=bar_colors, edgecolor=fg, linewidth=0.5)
        max_v = max(values) if values else 0.0
        for bar, val in zip(bars, values):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_v * 0.03,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                color=fg,
                fontsize=8.5,
                fontweight="bold",
            )
        ax_bar.set_ylim(0, max_v * 1.22 if max_v > 0 else 0.03)
    ax_bar.axhline(0, color=fg, lw=0.8)
    ax_bar.set_ylabel(r"$\sigma_{\mathrm{NMAD}}$", color=fg, fontsize=11, fontfamily=font_family)
    ax_bar.set_title(
        "Low-Redshift Prediction Scatter",
        color=fg,
        fontsize=10.5,
        fontweight="bold",
        fontfamily=font_family,
    )
    ax_bar.tick_params(axis="x", rotation=18, labelsize=8.5)

    for ax in (ax_main, ax_zoom, ax_bar):
        ax.set_facecolor(PALETTE.bg_panel if dark_mode else "#FFFFFF")
        ax.tick_params(colors=fg)
        for spine in ax.spines.values():
            spine.set_color(PALETTE.border if dark_mode else "#334155")

    fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.11)