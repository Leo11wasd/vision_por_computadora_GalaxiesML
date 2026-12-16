"""Gráficas de diagnóstico de líneas de emisión (Sección 5.1 / Figs. 1-2 del paper)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from config import PALETTE, SPEC_WAVE_MAX_A, SPEC_WAVE_MIN_A
from core.model_manager import InferenceResult
from core.spectral_analysis import LineMeasurement


def plot_single_galaxy_lines(
    fig: Figure,
    result: InferenceResult,
    measurements: list[LineMeasurement],
    window_half_width: float = 480.0,
    publication_style: bool = False,
):
    """Dibuja un zoom por cada línea de emisión detectada en la galaxia actual."""
    fig.clear()
    dark_mode = not publication_style
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    ax_bg = PALETTE.bg_panel if dark_mode else "#F8FAFC"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    if not measurements:
        ax = fig.add_subplot(111)
        ax.set_facecolor(ax_bg)
        ax.text(
            0.5,
            0.5,
            "No se encontraron líneas de emisión estándar dentro de [3600, 9824] Å\n"
            "para esta galaxia o aún no se ha ejecutado una inferencia.",
            ha="center",
            va="center",
            color=fg,
            fontsize=11,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    wave = np.linspace(SPEC_WAVE_MIN_A, SPEC_WAVE_MAX_A, result.gt_spectrum.shape[0])
    n = len(measurements)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    gs = fig.add_gridspec(rows, cols, hspace=0.45, wspace=0.28)

    for idx, m in enumerate(measurements):
        r, c = divmod(idx, cols)
        ax = fig.add_subplot(gs[r, c])
        ax.set_facecolor(ax_bg)

        w_min = max(SPEC_WAVE_MIN_A, m.expected_wave - window_half_width)
        w_max = min(SPEC_WAVE_MAX_A, m.expected_wave + window_half_width)
        mask = (wave >= w_min) & (wave <= w_max)

        ax.plot(
            wave[mask],
            result.gt_spectrum[mask],
            color="#60A5FA" if dark_mode else "#1F77B4",
            lw=1.6,
            label="Observado (GT)",
        )
        ax.plot(
            wave[mask],
            result.recon_spectrum[mask],
            color=PALETTE.accent_red,
            lw=1.8,
            label="Reconstruido",
        )
        ax.axvline(m.obs_center, color="#60A5FA" if dark_mode else "#1F77B4", ls=":", lw=1.2, alpha=0.85)
        ax.axvline(m.rec_center, color=PALETTE.accent_red, ls="--", lw=1.2, alpha=0.85)

        ax.set_title(
            f"{m.line_name} (esperada: {m.expected_wave:.1f} Å)",
            color=fg,
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Wavelength [Å]", color=fg, fontsize=9)
        if c == 0:
            ax.set_ylabel("Normalized Flux", color=fg, fontsize=9)

        info_txt = (
            f"Obs:  λ={m.obs_center:.1f} Å | h={m.obs_height:.2f} | W={m.obs_width:.1f} Å\n"
            f"Rec:  λ={m.rec_center:.1f} Å | h={m.rec_height:.2f} | W={m.rec_width:.1f} Å"
        )
        ax.text(
            0.03,
            0.96,
            info_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            color=fg,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=bg,
                edgecolor=PALETTE.border if dark_mode else "#CBD5E1",
                alpha=0.88,
            ),
        )
        ax.tick_params(colors=fg, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(PALETTE.border if dark_mode else "#CBD5E1")
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8, facecolor=bg, labelcolor=fg)

    z_str = f"z_spec={result.z_true:.3f}" if result.z_true is not None else "z=N/A"
    zp_str = f"z_pred={result.z_pred:.3f}" if result.z_pred is not None else ""
    fig.suptitle(
        f"Diagnóstico de Líneas de Emisión — TargetID {result.target_id} ({z_str}, {zp_str})",
        color=fg,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])


def plot_batch_line_diagnostics(
    fig: Figure,
    df: pd.DataFrame,
    selected_line: str = "Todas",
    publication_style: bool = False,
):
    """
    Gráfica estadística de 3 paneles sobre el lote evaluado:
    1) Centro Reconstruido vs. Observado (1:1)
    2) Altura Reconstruida vs. Observada (evidencia subestimación)
    3) Ancho FWHM Reconstruido vs. Observado (evidencia sobreestimación)
    """
    fig.clear()
    dark_mode = not publication_style
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    ax_bg = PALETTE.bg_panel if dark_mode else "#FFFFFF"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    sub = df if selected_line == "Todas" else df[df["line_name"] == selected_line]
    if sub.empty:
        ax = fig.add_subplot(111)
        ax.set_facecolor(ax_bg)
        ax.text(
            0.5,
            0.5,
            "Sin mediciones disponibles para el filtro elegido.",
            ha="center",
            va="center",
            color=fg,
        )
        return

    gs = fig.add_gridspec(1, 3, wspace=0.28)
    specs = [
        ("obs_center", "rec_center", "Centro de Línea [Å]", PALETTE.accent_blue),
        ("obs_height", "rec_height", "Altura (Amplitud)", PALETTE.accent_red),
        ("obs_width", "rec_width", "Ancho FWHM [Å]", PALETTE.accent_cyan),
    ]

    for i, (x_col, y_col, title, color) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(ax_bg)
        x = sub[x_col].values
        y = sub[y_col].values
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]

        ax.scatter(x, y, s=22, alpha=0.72, color=color, edgecolors="none")
        if x.size > 0:
            lo = float(min(np.percentile(x, 1), np.percentile(y, 1)))
            hi = float(max(np.percentile(x, 99), np.percentile(y, 99)))
            if hi <= lo:
                hi = lo + 1.0
            ax.plot([lo, hi], [lo, hi], color="#FBBF24" if dark_mode else "red", ls="--", lw=1.5)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            med_ratio = float(np.median(y / np.maximum(x, 1e-6)))
            ax.text(
                0.05,
                0.93,
                f"N = {x.size}\nMediana Rec/Obs = {med_ratio:.2f}x",
                transform=ax.transAxes,
                va="top",
                fontsize=8.5,
                color=fg,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor=bg,
                    alpha=0.85,
                    edgecolor=PALETTE.border,
                ),
            )

        ax.set_title(title, color=fg, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Observado (GT)", color=fg, fontsize=9.5)
        ax.set_ylabel("Reconstruido (MMAE)", color=fg, fontsize=9.5)
        ax.tick_params(colors=fg, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(PALETTE.border if dark_mode else "#334155")

    fig.suptitle(
        f"Diagnóstico Estadístico de Líneas de Emisión — Filtro: {selected_line}",
        color=fg,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])