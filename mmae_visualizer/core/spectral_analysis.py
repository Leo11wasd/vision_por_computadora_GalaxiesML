"""Análisis cuantitativo de líneas de emisión (centro, altura y FWHM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import curve_fit

from config import REST_EMISSION_LINES, SPEC_WAVE_MAX_A, SPEC_WAVE_MIN_A


@dataclass
class LineMeasurement:
    line_name: str
    rest_wave: float
    expected_wave: float
    obs_center: float
    obs_height: float
    obs_width: float
    rec_center: float
    rec_height: float
    rec_width: float

    @property
    def center_shift(self) -> float:
        return self.rec_center - self.obs_center

    @property
    def height_ratio(self) -> float:
        return self.rec_height / self.obs_height if abs(self.obs_height) > 1e-6 else np.nan

    @property
    def width_ratio(self) -> float:
        return self.rec_width / self.obs_width if abs(self.obs_width) > 1e-6 else np.nan


def _gaussian(x: np.ndarray, amp: float, mu: float, sigma: float, offset: float) -> np.ndarray:
    return offset + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def measure_single_peak(
    wave: np.ndarray,
    flux: np.ndarray,
    expected_center: float,
    search_window: float = 260.0,
    fit_window: float = 450.0,
) -> Optional[tuple[float, float, float]]:
    """
    Estima (centro_Å, altura_sobre_continuo, FWHM_Å) cerca de `expected_center`.
    Intenta ajuste gaussiano robusto; si no converge, usa medición directa no paramétrica.
    """
    mask_search = np.abs(wave - expected_center) <= search_window
    if np.sum(mask_search) < 3:
        return None

    w_s, f_s = wave[mask_search], flux[mask_search]
    peak_idx = int(np.argmax(f_s))
    center_init = float(w_s[peak_idx])
    peak_val = float(f_s[peak_idx])

    mask_fit = np.abs(wave - center_init) <= fit_window
    w_f, f_f = wave[mask_fit], flux[mask_fit]
    if w_f.size < 5:
        return None

    continuum = float(np.percentile(f_f, 25))
    height_np = max(peak_val - continuum, 1e-4)

    half_level = continuum + 0.5 * height_np
    above = w_f[f_f >= half_level]
    dw = float(np.median(np.diff(wave)))
    fwhm_np = float(above[-1] - above[0] + dw) if above.size >= 2 else dw

    try:
        sigma_init = max(fwhm_np / 2.355, dw)
        p0 = [height_np, center_init, sigma_init, continuum]
        bounds = (
            [0.0, expected_center - search_window, dw * 0.4, continuum - 3.0 * height_np],
            [height_np * 3.0 + 1.0, expected_center + search_window, fit_window * 1.2, peak_val],
        )
        popt, _ = curve_fit(_gaussian, w_f, f_f, p0=p0, bounds=bounds, maxfev=800)
        amp_fit, mu_fit, sigma_fit, _ = popt
        fwhm_fit = float(2.35482 * abs(sigma_fit))
        return float(mu_fit), float(amp_fit), fwhm_fit
    except Exception:
        return center_init, height_np, fwhm_np


def analyze_galaxy_emission_lines(
    gt_spectrum: np.ndarray,
    recon_spectrum: np.ndarray,
    z_true: Optional[float],
    selected_lines: Optional[list[str]] = None,
) -> list[LineMeasurement]:
    """Evalúa todas las líneas de emisión que caen en la ventana DESI para un redshift dado."""
    if z_true is None or not np.isfinite(z_true):
        return []

    gt = np.asarray(gt_spectrum, dtype=np.float64).squeeze()
    rec = np.asarray(recon_spectrum, dtype=np.float64).squeeze()
    wave = np.linspace(SPEC_WAVE_MIN_A, SPEC_WAVE_MAX_A, gt.shape[0])

    results: list[LineMeasurement] = []
    for name, rest_wave in REST_EMISSION_LINES.items():
        if selected_lines is not None and name not in selected_lines:
            continue
        obs_expected = rest_wave * (1.0 + z_true)
        if not (SPEC_WAVE_MIN_A + 150.0 <= obs_expected <= SPEC_WAVE_MAX_A - 150.0):
            continue

        obs_m = measure_single_peak(wave, gt, obs_expected)
        rec_m = measure_single_peak(wave, rec, obs_expected, search_window=320.0, fit_window=650.0)
        if obs_m is None or rec_m is None:
            continue

        results.append(
            LineMeasurement(
                line_name=name,
                rest_wave=rest_wave,
                expected_wave=obs_expected,
                obs_center=obs_m[0],
                obs_height=obs_m[1],
                obs_width=obs_m[2],
                rec_center=rec_m[0],
                rec_height=rec_m[1],
                rec_width=rec_m[2],
            )
        )
    return results