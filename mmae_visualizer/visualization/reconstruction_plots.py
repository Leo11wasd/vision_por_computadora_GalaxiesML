"""Gráficas de previsualización y reconstrucción multimodal (Figuras 1 y 2 del paper)."""

from __future__ import annotations

from typing import Optional
import numpy as np
from matplotlib.figure import Figure

from config import HSC_BANDS, PALETTE, REST_EMISSION_LINES, SPEC_WAVE_MAX_A, SPEC_WAVE_MIN_A
from core.data_manager import GalaxySample
from core.model_manager import InferenceResult
from .image_utils import extract_band, make_lupton_rgb


def _wavelength_grid(length: int) -> np.ndarray:
    return np.linspace(SPEC_WAVE_MIN_A, SPEC_WAVE_MAX_A, length)


def _overlay_emission_lines(ax, z: Optional[float], dark_mode: bool):
    if z is None or not np.isfinite(z):
        return
    ymin, ymax = ax.get_ylim()
    color = "#FBBF24" if dark_mode else "#B45309"
    for name, rest_wave in REST_EMISSION_LINES.items():
        obs_wave = rest_wave * (1.0 + z)
        if SPEC_WAVE_MIN_A + 80 <= obs_wave <= SPEC_WAVE_MAX_A - 80:
            ax.axvline(obs_wave, color=color, ls="--", lw=1.0, alpha=0.75)
            ax.text(
                obs_wave + 45,
                ymax - 0.12 * (ymax - ymin),
                name,
                color=color,
                fontsize=8,
                fontweight="bold",
                rotation=90,
                va="top",
            )


def plot_sample_preview(
    fig: Figure,
    sample: GalaxySample,
    band_mode: str = "RGB (i,r,g)",
    show_lines: bool = True,
    dark_mode: bool = True,
):
    """Dibuja la previsualización (Imagen + Espectro 1D) del dato seleccionado."""
    fig.clear()
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.85], wspace=0.22)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_spec = fig.add_subplot(gs[0, 1])

    img_np = sample.image.detach().cpu().numpy()
    if band_mode.startswith("RGB"):
        ax_img.imshow(make_lupton_rgb(img_np), origin="lower")
    else:
        b_idx = HSC_BANDS.index(band_mode.split()[-1])
        ax_img.imshow(extract_band(img_np, b_idx), cmap="inferno", origin="lower")

    ax_img.set_title(f"Imagen HSC — {band_mode}", color=fg, fontsize=11, fontweight="bold")
    ax_img.set_xticks([])
    ax_img.set_yticks([])

    spec_np = sample.spectrum.detach().cpu().numpy().squeeze()
    wave = _wavelength_grid(spec_np.shape[0])
    ax_spec.set_facecolor(PALETTE.bg_panel if dark_mode else "#F8FAFC")
    ax_spec.plot(wave, spec_np, color=PALETTE.accent_cyan if dark_mode else "#1D4ED8", lw=0.9)
    ax_spec.set_xlabel("Wavelength [Å]", color=fg)
    ax_spec.set_ylabel("Normalized Flux", color=fg)

    z_str = f"$z_{{spec}} = {sample.redshift:.4f}$" if sample.redshift is not None else "z = N/A"
    ax_spec.set_title(
        f"Espectro DESI (TargetID: {sample.target_id} | {z_str})",
        color=fg,
        fontsize=11,
        fontweight="bold",
    )
    ax_spec.tick_params(colors=fg)
    for spine in ax_spec.spines.values():
        spine.set_color(PALETTE.border if dark_mode else "#CBD5E1")

    if show_lines:
        _overlay_emission_lines(ax_spec, sample.redshift, dark_mode)

    fig.tight_layout()


def plot_reconstruction_grid(
    fig: Figure,
    result: InferenceResult,
    band_mode: str = "RGB (i,r,g)",
    show_lines: bool = True,
    publication_style: bool = False,
    use_inpainted: bool = False,
):
    """
    Replica las Figuras 1 y 2 del paper/notebook NeurIPS 2025:
    Fila 1: Ground-Truth Image | Input Image (Masked) | Output Image (Reconstructed/Inpainted)
    Fila 2: Ground-Truth Spectrum | Input Spectrum (Masked) | Output Spectrum (Overlay)
    """
    fig.clear()
    dark_mode = not publication_style
    bg = PALETTE.bg_main if dark_mode else "#FFFFFF"
    ax_bg = PALETTE.bg_panel if dark_mode else "#FFFFFF"
    fg = PALETTE.text_primary if dark_mode else "#111827"
    fig.patch.set_facecolor(bg)

    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.22)
    axes_img = [fig.add_subplot(gs[0, c]) for c in range(3)]
    axes_spec = [fig.add_subplot(gs[1, c]) for c in range(3)]

    def render_img(img_arr: Optional[np.ndarray], ax, title: str, overlay_mask: Optional[np.ndarray] = None):
        if img_arr is None:
            ax.text(0.5, 0.5, "Sin salida de\nreconstrucción", ha="center", va="center", color=fg)
            ax.set_facecolor(ax_bg)
        elif band_mode.startswith("RGB"):
            rgb = make_lupton_rgb(img_arr)
            if overlay_mask is not None:
                rgb = rgb.copy()
                rgb[overlay_mask] = 0.0
            ax.imshow(rgb, origin="lower")
        else:
            b_idx = HSC_BANDS.index(band_mode.split()[-1])
            plane = extract_band(img_arr, b_idx).copy()
            if overlay_mask is not None:
                plane[overlay_mask] = 0.0
            ax.imshow(plane, cmap="inferno", origin="lower")
        ax.set_title(title, color=fg, fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    render_img(result.gt_image, axes_img[0], "Ground-Truth Image")
    render_img(
        result.masked_image,
        axes_img[1],
        f"Input Image ({result.img_mask_ratio * 100:.0f}% Masked)",
        overlay_mask=result.img_mask_2d,
    )
    out_img = result.inpainted_image if use_inpainted else result.recon_image
    out_title = "Output Image (Inpainted)" if use_inpainted else "Output Image (Reconstructed)"
    render_img(out_img, axes_img[2], out_title)

    wave = _wavelength_grid(result.gt_spectrum.shape[0])
    z_spec_lbl = f"$z_{{spec}} = {result.z_true:.3f}$" if result.z_true is not None else "N/A"
    z_pred_lbl = f"$z_{{pred}} = {result.z_pred:.3f}$" if result.z_pred is not None else "N/A"

    y_min = float(np.min(result.gt_spectrum)) - 0.5
    y_max = float(np.max(result.gt_spectrum)) + 0.8

    # 1) Ground-Truth Spectrum
    ax0 = axes_spec[0]
    ax0.set_facecolor(ax_bg)
    ax0.plot(wave, result.gt_spectrum, color="#60A5FA" if dark_mode else "#1F77B4", lw=1.2)
    ax0.set_title(f"Ground-Truth Spectrum: {z_spec_lbl}", color=fg, fontsize=10, fontweight="bold")
    ax0.set_ylabel("Normalized Flux", color=fg)

    # 2) Masked Input Spectrum
    ax1 = axes_spec[1]
    ax1.set_facecolor(ax_bg)
    ax1.plot(wave, result.masked_spectrum, color="#60A5FA" if dark_mode else "#1F77B4", lw=1.2)
    if result.spec_mask_1d is not None and np.any(result.spec_mask_1d):
        ax1.fill_between(
            wave,
            y_min,
            y_max,
            where=result.spec_mask_1d,
            color="#64748B",
            alpha=0.25,
            label="Masked",
        )
    spec_mode_txt = (
        f"{result.spec_mask_ratio * 100:.0f}% Masked" if result.use_spec else "use_spec=False (100%)"
    )
    ax1.set_title(f"Input Spectrum ({spec_mode_txt})", color=fg, fontsize=10, fontweight="bold")

    # 3) Output Spectrum (Reconstructed vs GT)
    ax2 = axes_spec[2]
    ax2.set_facecolor(ax_bg)
    ax2.plot(
        wave,
        result.gt_spectrum,
        color="#94A3B8" if dark_mode else "#9CA3AF",
        lw=1.0,
        alpha=0.65,
        label="Ground Truth",
    )
    ax2.plot(
        wave,
        result.recon_spectrum,
        color=PALETTE.accent_red,
        lw=1.4,
        label="Reconstructed",
    )
    ax2.set_title(f"Output Spectrum: {z_pred_lbl}", color=fg, fontsize=10, fontweight="bold")
    ax2.legend(
        loc="upper right",
        fontsize=8,
        facecolor=ax_bg,
        edgecolor=PALETTE.border if dark_mode else "#CBD5E1",
        labelcolor=fg,
    )

    for ax in axes_spec:
        ax.set_xlim(SPEC_WAVE_MIN_A, SPEC_WAVE_MAX_A)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Wavelength [Å]", color=fg)
        ax.tick_params(colors=fg, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(PALETTE.border if dark_mode else "#CBD5E1")
        if show_lines:
            _overlay_emission_lines(ax, result.z_true, dark_mode)

    fig.suptitle(
        f"DESI TargetID: {result.target_id}   |   Sample #{result.index}",
        color=fg,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])