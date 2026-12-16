"""Constantes astrofísicas, parámetros del paper (Himes et al. 2025) y paleta visual."""

from dataclasses import dataclass

# Rango espectral DESI DR1 (Sección 3 del artículo)
SPEC_WAVE_MIN_A: float = 3600.0
SPEC_WAVE_MAX_A: float = 9824.0
SPEC_RAW_LEN: int = 7783
SPEC_DOWNSAMPLED_LEN: int = 259
SPEC_POOL_KERNEL: int = 30

# Bandas fotométricas Hyper Suprime-Cam (HSC PDR2)
HSC_BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")

# Líneas de emisión comunes en marco en reposo (Angstroms)
REST_EMISSION_LINES: dict[str, float] = {
    r"Ly$\alpha$": 1215.67,
    "C IV": 1549.0,
    "Mg II": 2798.0,
    "[O II]": 3727.0,
    r"H$\beta$": 4861.3,
    "[O III]": 5006.8,
    r"H$\alpha$": 6562.8,
}

# Valores de referencia de dispersión a bajo redshift (Fig. 3 del artículo)
PAPER_BENCHMARKS: dict[str, float] = {
    "AstroCLIP (Paper)": 0.020,
    "MMAE 25% img (Paper)": 0.016,
    "BCNN (Paper)": 0.012,
}


@dataclass(frozen=True)
class ThemePalette:
    bg_main: str = "#0F172A"
    bg_panel: str = "#1E293B"
    bg_card: str = "#26334A"
    border: str = "#334155"
    text_primary: str = "#F8FAFC"
    text_secondary: str = "#94A3B8"
    accent_blue: str = "#5894DE"      # Azul Transformer del póster NeurIPS
    accent_dark_blue: str = "#1C3674" # Azul UCLA
    accent_red: str = "#CD4B4B"       # Modalidad Imagen
    accent_cyan: str = "#4BAFCD"      # Modalidad Espectro
    accent_purple: str = "#9B6BDF"    # Comparativa / Redshift
    success: str = "#34D399"
    warning: str = "#FBBF24"


PALETTE = ThemePalette()