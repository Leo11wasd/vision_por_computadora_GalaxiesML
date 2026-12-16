"""Métricas estándar de redshift fotométrico (NMAD, bias, outlier fraction)."""

from __future__ import annotations

import numpy as np


def compute_redshift_metrics(
    z_pred: np.ndarray,
    z_spec: np.ndarray,
    z_min: float | None = None,
    z_max: float | None = None,
) -> dict[str, float]:
    """
    Calcula dispersión (sigma_NMAD / scatter_conv), sesgo y tasa de outliers.
    Intenta usar photoz_utils.get_point_metrics si está disponible en el entorno.
    """
    zp = np.asarray(z_pred, dtype=np.float64)
    zs = np.asarray(z_spec, dtype=np.float64)

    mask = np.isfinite(zp) & np.isfinite(zs)
    if z_min is not None:
        mask &= zs >= z_min
    if z_max is not None:
        mask &= zs <= z_max

    zp, zs = zp[mask], zs[mask]
    if zp.size == 0:
        return {"sigma_nmad": np.nan, "bias": np.nan, "outlier_rate": np.nan, "count": 0}

    dz = (zp - zs) / (1.0 + zs)
    sigma_nmad = float(1.4826 * np.median(np.abs(dz - np.median(dz))))
    bias = float(np.median(dz))
    outlier_rate = float(np.mean(np.abs(dz) > 0.15) * 100.0)

    # Si photoz_utils del repo himes_2025 está presente, priorizamos su scatter_conv exacto
    try:
        from photoz_utils import get_point_metrics  # type: ignore

        binrange = np.linspace(float(np.min(zp)), float(np.max(zp)), 2)
        res = get_point_metrics(zp, zs, binrange=binrange)
        if "scatter_conv" in res and len(res["scatter_conv"]) > 0:
            sigma_nmad = float(res["scatter_conv"][0])
    except Exception:
        pass

    return {
        "sigma_nmad": sigma_nmad,
        "bias": bias,
        "outlier_rate": outlier_rate,
        "count": int(zp.size),
    }