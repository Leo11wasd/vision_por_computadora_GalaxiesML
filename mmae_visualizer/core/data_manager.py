"""Gestión de datasets HDF5 (GalaxiesML-Spectra) y muestreo para la demo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, random_split


@dataclass
class GalaxySample:
    index: int
    image: torch.Tensor          # (5, H, W)
    spectrum: torch.Tensor       # (L,)
    redshift: Optional[float]
    target_id: Optional[str]


class FallbackH5GalaxyDataset(Dataset):
    """Lector HDF5 genérico si galaxy_loader.py no está en PYTHONPATH."""

    IMAGE_KEYS = ("image", "images", "img", "hsc_images")
    SPEC_KEYS = ("spec", "spectrum", "spectra", "flux")
    Z_KEYS = ("redshift", "specz_redshift", "z", "z_spec")
    ID_KEYS = ("targetid", "desi_targetid", "object_id", "id")

    def __init__(self, h5_path: str, normalize: bool = True):
        self.h5_path = h5_path
        self.normalize = normalize
        self._file: Optional[h5py.File] = None

        with h5py.File(self.h5_path, "r") as f:
            keys = list(f.keys())
            self.img_key = self._find_key(keys, self.IMAGE_KEYS, required=True)
            self.spec_key = self._find_key(keys, self.SPEC_KEYS, required=True)
            self.z_key = self._find_key(keys, self.Z_KEYS, required=False)
            self.id_key = self._find_key(keys, self.ID_KEYS, required=False)
            self._length = len(f[self.img_key])

    @staticmethod
    def _find_key(keys: list[str], candidates: tuple[str, ...], required: bool) -> Optional[str]:
        lower_map = {k.lower(): k for k in keys}
        for c in candidates:
            if c in lower_map:
                return lower_map[c]
        if required:
            raise KeyError(
                f"No se encontró ninguna llave entre {candidates} en el HDF5. "
                f"Llaves disponibles: {keys}"
            )
        return None

    def _ensure_open(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int):
        f = self._ensure_open()
        img = np.array(f[self.img_key][idx], dtype=np.float32)
        if img.ndim == 3 and img.shape[-1] == 5 and img.shape[0] != 5:
            img = np.transpose(img, (2, 0, 1))  # (H, W, 5) -> (5, H, W)

        spec = np.array(f[self.spec_key][idx], dtype=np.float32).squeeze()
        if self.normalize:
            std = float(np.std(spec))
            if std > 1e-8:
                spec = (spec - float(np.mean(spec))) / std

        img_t = torch.from_numpy(img)
        spec_t = torch.from_numpy(spec)

        z_t = (
            torch.tensor(float(f[self.z_key][idx]), dtype=torch.float32)
            if self.z_key is not None
            else None
        )
        tid = str(f[self.id_key][idx]) if self.id_key is not None else str(idx)

        if z_t is not None:
            return img_t, spec_t, z_t, tid
        return img_t, spec_t

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


class DataManager:
    """Administra la carga, partición (train/val/test) y consulta de galaxias."""

    def __init__(self):
        self.h5_path: Optional[str] = None
        self.full_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None
        self.use_test_split: bool = True
        self.loader_backend: str = "No cargado"

    @property
    def active_dataset(self) -> Optional[Dataset]:
        if self.full_dataset is None:
            return None
        return self.test_dataset if self.use_test_split else self.full_dataset

    def __len__(self) -> int:
        ds = self.active_dataset
        return len(ds) if ds is not None else 0

    def load_dataset(self, h5_path: str, normalize: bool = True, use_test_split: bool = True) -> dict:
        """Carga el HDF5 usando GalaxyDataset si está disponible, o FallbackH5GalaxyDataset."""
        self.close()
        self.h5_path = h5_path
        self.use_test_split = use_test_split

        try:
            from galaxy_loader import GalaxyDataset  # type: ignore

            self.full_dataset = GalaxyDataset(h5_path=h5_path, transform=None, normalize=normalize)
            self.loader_backend = "galaxy_loader.GalaxyDataset"
        except Exception:
            self.full_dataset = FallbackH5GalaxyDataset(h5_path=h5_path, normalize=normalize)
            self.loader_backend = "FallbackH5GalaxyDataset (h5py)"

        total_size = len(self.full_dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.15 * total_size)
        test_size = total_size - train_size - val_size

        g = torch.Generator().manual_seed(0)
        _, _, self.test_dataset = random_split(
            self.full_dataset, [train_size, val_size, test_size], generator=g
        )

        return {
            "backend": self.loader_backend,
            "total_size": total_size,
            "test_size": test_size,
            "active_size": len(self),
        }

    def set_split_mode(self, use_test_split: bool):
        self.use_test_split = use_test_split

    def get_sample(self, idx: int) -> GalaxySample:
        ds = self.active_dataset
        if ds is None:
            raise RuntimeError("No hay ningún dataset HDF5 cargado.")
        if not (0 <= idx < len(ds)):
            raise IndexError(f"Índice {idx} fuera de rango [0, {len(ds) - 1}].")

        raw = ds[idx]
        img, spec, redshift, target_id = self._unpack_sample(raw, fallback_id=str(idx))
        return GalaxySample(
            index=idx,
            image=img.float(),
            spectrum=spec.float(),
            redshift=redshift,
            target_id=target_id,
        )

    @staticmethod
    def _unpack_sample(sample, fallback_id: str):
        if not isinstance(sample, (list, tuple)):
            raise TypeError(f"Tipo de muestra inesperado: {type(sample)}")
        if len(sample) == 2:
            img, spec = sample
            z, tid = None, fallback_id
        elif len(sample) == 3:
            img, spec, z_raw = sample
            z = float(z_raw.item()) if torch.is_tensor(z_raw) else float(z_raw)
            tid = fallback_id
        elif len(sample) >= 4:
            img, spec, z_raw, tid_raw = sample[0], sample[1], sample[2], sample[3]
            z = float(z_raw.item()) if torch.is_tensor(z_raw) else float(z_raw)
            tid = str(tid_raw.item() if torch.is_tensor(tid_raw) else tid_raw)
        else:
            raise ValueError(f"Longitud inesperada en la muestra: {len(sample)}")

        img_t = img if torch.is_tensor(img) else torch.as_tensor(img)
        spec_t = spec if torch.is_tensor(spec) else torch.as_tensor(spec)
        return img_t, spec_t, z, tid

    def find_by_redshift_range(
        self, z_min: float, z_max: float, max_trials: int = 400
    ) -> Optional[int]:
        """Busca rápidamente una muestra dentro de un rango de redshift (útil para demo en vivo)."""
        n = len(self)
        if n == 0:
            return None
        rng = np.random.default_rng()
        indices = rng.choice(n, size=min(n, max_trials), replace=False)
        for idx in indices:
            sample = self.get_sample(int(idx))
            if sample.redshift is not None and z_min <= sample.redshift <= z_max:
                return int(idx)
        return None

    def find_by_target_id(self, query_id: str, max_scan: int = 5000) -> Optional[int]:
        """Busca una galaxia por TargetID en el split activo."""
        n = min(len(self), max_scan)
        target = query_id.strip()
        for idx in range(n):
            sample = self.get_sample(idx)
            if sample.target_id == target:
                return idx
        return None

    def close(self):
        if isinstance(self.full_dataset, FallbackH5GalaxyDataset):
            self.full_dataset.close()