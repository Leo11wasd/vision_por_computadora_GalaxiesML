"""Carga de modelos MMAE_ViT vía MLflow e inferencia exacta basada en modules.py."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import mlflow.pytorch
import numpy as np
import torch
import torch.nn.functional as F

from config import SPEC_POOL_KERNEL
from .data_manager import GalaxySample


@dataclass
class InferenceResult:
    index: int
    target_id: Optional[str]
    img_mask_ratio: float
    spec_mask_ratio: float
    use_spec: bool
    z_true: Optional[float]
    z_pred: Optional[float]
    z_hsc_loss: Optional[float]
    gt_image: np.ndarray                  # (5, H, W)
    masked_image: np.ndarray              # (5, H, W)
    recon_image: np.ndarray               # (5, H, W) salida cruda de img_decoder
    inpainted_image: np.ndarray           # (5, H, W) parches visibles GT + enmascarados recon
    gt_spectrum: np.ndarray               # (spectrum_len,)
    masked_spectrum: np.ndarray           # (spectrum_len,)
    recon_spectrum: np.ndarray            # (spectrum_len,)
    img_mask_2d: np.ndarray               # (H, W) bool: True = enmascarado
    spec_mask_1d: np.ndarray              # (spectrum_len,) bool: True = enmascarado
    fused_representation: np.ndarray      # (embed_dim * 2,) vector latente
    img_mse: float                        # MSE global imagen
    img_masked_mse: Optional[float]       # MSE solo en parches enmascarados
    spec_mse: float                       # MSE global espectro
    spec_masked_mse: Optional[float]      # MSE solo en parches enmascarados


def detect_best_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelManager:
    """Encapsula la carga MLflow y la inferencia directa sobre MMAE_ViT."""

    def __init__(self):
        self.model: Optional[torch.nn.Module] = None
        self.model_uri: Optional[str] = None
        self.device: torch.device = detect_best_device("auto")
        self.total_params: int = 0
        self.trainable_params: int = 0

        # Hiperparámetros estructurales leídos desde la instancia MMAE_ViT
        self.img_size: int = 64
        self.patch_size: int = 8
        self.spectrum_len: int = 259
        self.spectrum_patch_size: int = 8
        self.embed_dim: int = 256

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_model(self, model_uri: str, device_pref: str = "auto") -> dict[str, Any]:
        self.device = detect_best_device(device_pref)
        self.model_uri = model_uri
        self.model = mlflow.pytorch.load_model(model_uri, map_location=self.device)
        self.model.eval()
        self.model.to(self.device)

        self.total_params = sum(p.numel() for p in self.model.parameters())
        self.trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        # Leer dimensiones reales del checkpoint cargado
        self.img_size = int(getattr(self.model, "img_size", 64))
        self.patch_size = int(getattr(self.model, "patch_size", 8))
        self.spectrum_len = int(getattr(self.model, "spectrum_len", 259))
        self.spectrum_patch_size = int(getattr(self.model, "spectrum_patch_size", 8))
        self.embed_dim = int(getattr(self.model, "embed_dim", 256))

        return {
            "device": str(self.device),
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "img_size": self.img_size,
            "patch_size": self.patch_size,
            "spectrum_len": self.spectrum_len,
            "spectrum_patch_size": self.spectrum_patch_size,
            "embed_dim": self.embed_dim,
        }

    def preprocess_spectrum(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Ajusta la forma del espectro a (B, 1, L) y aplica avg_pool1d(30, 30)
        únicamente si el checkpoint espera espectros submuestreados (ej. 259)
        y la entrada viene en resolución cruda DESI (7783).
        """
        s = spec.float()
        if s.ndim == 1:
            s = s.unsqueeze(0).unsqueeze(0)  # (1, 1, L)
        elif s.ndim == 2:
            s = s.unsqueeze(1)               # (B, 1, L)

        raw_len = s.shape[-1]
        if raw_len != self.spectrum_len and raw_len > self.spectrum_len:
            pooled = F.avg_pool1d(s, kernel_size=SPEC_POOL_KERNEL, stride=SPEC_POOL_KERNEL)
            if pooled.shape[-1] == self.spectrum_len:
                return pooled
            return F.interpolate(s, size=self.spectrum_len, mode="linear", align_corners=False)
        return s

    def _expand_img_mask(self, img_mask: torch.Tensor) -> np.ndarray:
        """Convierte img_mask (1, num_patches) -> máscara booleana (H, W) exacta."""
        m = img_mask[0].detach().cpu().numpy().astype(bool)
        grid = self.img_size // self.patch_size
        m_grid = m.reshape(grid, grid)
        return np.repeat(np.repeat(m_grid, self.patch_size, axis=0), self.patch_size, axis=1)

    def _expand_spec_mask(self, spec_mask: torch.Tensor) -> np.ndarray:
        """
        Convierte spec_mask (1, spec_num_patches) -> máscara booleana (spectrum_len,).
        Los píxeles finales truncados por SpectrumPatchEmbed se marcan como True (no vistos).
        """
        m = spec_mask[0].detach().cpu().numpy().astype(bool)
        expanded = np.repeat(m, self.spectrum_patch_size)
        full_mask = np.ones(self.spectrum_len, dtype=bool)
        valid_len = min(expanded.size, self.spectrum_len)
        full_mask[:valid_len] = expanded[:valid_len]
        return full_mask

    @staticmethod
    def _hsc_loss_scalar(z_true: Optional[float], z_pred: float, gamma: float = 0.15) -> Optional[float]:
        if z_true is None or not np.isfinite(z_true):
            return None
        dz = (z_pred - z_true) / (1.0 + z_true)
        return float(1.0 - 1.0 / (1.0 + (dz / gamma) ** 2))

    def run_single_inference(
        self,
        sample: GalaxySample,
        img_mask_ratio: float = 0.75,
        spec_mask_ratio: float = 0.75,
        use_spec: bool = True,
        seed: Optional[int] = 42,
    ) -> InferenceResult:
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Primero debes cargar un modelo MLflow.")

        if seed is not None:
            torch.manual_seed(seed)

        img_t = sample.image.unsqueeze(0).to(self.device)                  # (1, 5, H, W)
        spec_t = self.preprocess_spectrum(sample.spectrum).to(self.device) # (1, 1, spectrum_len)

        with torch.no_grad():
            outputs = self.model(
                img_t,
                spec=spec_t if use_spec else None,
                img_mask_ratio=float(img_mask_ratio),
                spec_mask_ratio=float(spec_mask_ratio),
                use_spec=bool(use_spec),
            )

        gt_img = img_t[0].detach().cpu().numpy()                           # (5, H, W)
        gt_spec = spec_t[0, 0].detach().cpu().numpy()                      # (spectrum_len,)
        recon_img = outputs["img_recon"][0].detach().cpu().numpy()         # (5, H, W)
        recon_spec = outputs["spec_recon"][0].detach().cpu().numpy()       # (spectrum_len,)
        fused_vec = outputs["fused_representation"][0].detach().cpu().numpy()
        z_pred = float(outputs["redshift_pred"].reshape(-1)[0].detach().cpu().item())

        img_mask_2d = self._expand_img_mask(outputs["img_mask"])
        spec_mask_1d = self._expand_spec_mask(outputs["spec_mask"])

        # Entradas enmascaradas exactas (según los índices que random_mask eligió)
        masked_img = gt_img.copy()
        masked_img[:, img_mask_2d] = 0.0

        masked_spec = gt_spec.copy()
        masked_spec[spec_mask_1d] = 0.0

        # Reconstrucción compuesta (parches visibles GT + parches reconstruidos en zonas ocultas)
        inpainted_img = gt_img.copy()
        inpainted_img[:, img_mask_2d] = recon_img[:, img_mask_2d]

        # Errores globales y sobre regiones enmascaradas
        img_sq_err = (recon_img - gt_img) ** 2
        spec_sq_err = (recon_spec - gt_spec) ** 2

        img_mse = float(np.mean(img_sq_err))
        img_masked_mse = (
            float(np.mean(img_sq_err[:, img_mask_2d])) if np.any(img_mask_2d) else None
        )
        spec_mse = float(np.mean(spec_sq_err))
        spec_masked_mse = (
            float(np.mean(spec_sq_err[spec_mask_1d])) if np.any(spec_mask_1d) else None
        )

        return InferenceResult(
            index=sample.index,
            target_id=sample.target_id,
            img_mask_ratio=img_mask_ratio,
            spec_mask_ratio=spec_mask_ratio,
            use_spec=use_spec,
            z_true=sample.redshift,
            z_pred=z_pred,
            z_hsc_loss=self._hsc_loss_scalar(sample.redshift, z_pred),
            gt_image=gt_img,
            masked_image=masked_img,
            recon_image=recon_img,
            inpainted_image=inpainted_img,
            gt_spectrum=gt_spec,
            masked_spectrum=masked_spec,
            recon_spectrum=recon_spec,
            img_mask_2d=img_mask_2d,
            spec_mask_1d=spec_mask_1d,
            fused_representation=fused_vec,
            img_mse=img_mse,
            img_masked_mse=img_masked_mse,
            spec_mse=spec_mse,
            spec_masked_mse=spec_masked_mse,
        )

    def predict_redshift_batch(
        self,
        imgs: torch.Tensor,
        specs: torch.Tensor,
        img_mask_ratio: float = 0.25,
        spec_mask_ratio: float = 1.0,
        use_spec: bool = True,
    ) -> np.ndarray:
        """Inferencia por lotes optimizada compatible con generate_redshift_csv.py."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Modelo no cargado.")

        imgs = imgs.to(self.device)
        specs_proc = self.preprocess_spectrum(specs).to(self.device)

        with torch.no_grad():
            outputs = self.model(
                imgs,
                spec=specs_proc if use_spec else None,
                img_mask_ratio=float(img_mask_ratio),
                spec_mask_ratio=float(spec_mask_ratio),
                use_spec=bool(use_spec),
            )
        return outputs["redshift_pred"].reshape(-1).detach().cpu().numpy().astype(np.float64)