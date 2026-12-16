"""Utilidades fotométricas para renderizar imágenes de galaxias HSC de 5 bandas."""

from __future__ import annotations

import numpy as np


def make_lupton_rgb(
    img_5band: np.ndarray,
    bands: tuple[int, int, int] = (2, 1, 0),  # (i, r, g) -> (R, G, B)
    stretch: float = 0.5,
    Q: float = 8.0,
) -> np.ndarray:
    """
    Genera una imagen RGB (H, W, 3) en [0, 1] con stretch asinh de Lupton et al. (2004).
    Espera entrada (5, H, W) o (H, W, 5).
    """
    arr = np.asarray(img_5band, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 5 and arr.shape[0] != 5:
        arr = np.transpose(arr, (2, 0, 1))

    r_ch = np.maximum(arr[bands[0]], 0.0)
    g_ch = np.maximum(arr[bands[1]], 0.0)
    b_ch = np.maximum(arr[bands[2]], 0.0)

    intensity = (r_ch + g_ch + b_ch) / 3.0 + 1e-10
    p99 = float(np.percentile(intensity, 99.5))
    scale = max(p99 * stretch, 1e-6)

    f = np.arcsinh(Q * intensity / scale) / Q
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1) * (f / intensity)[..., None]

    max_val = np.maximum(np.max(rgb, axis=-1, keepdims=True), 1.0)
    rgb = np.clip(rgb / max_val, 0.0, 1.0)
    return rgb


def extract_band(img_5band: np.ndarray, band_idx: int) -> np.ndarray:
    arr = np.asarray(img_5band, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 5 and arr.shape[0] != 5:
        arr = np.transpose(arr, (2, 0, 1))
    return arr[band_idx]