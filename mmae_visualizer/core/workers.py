"""Hilos asíncronos (QThread) para mantener la interfaz responsiva en vivo."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import torch
from PySide6.QtCore import QThread, Signal
from torch.utils.data import DataLoader, Subset

from .data_manager import DataManager, GalaxySample
from .model_manager import ModelManager
from .spectral_analysis import analyze_galaxy_emission_lines


class ModelLoadWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, model_manager: ModelManager, model_uri: str, device_pref: str):
        super().__init__()
        self.model_manager = model_manager
        self.model_uri = model_uri
        self.device_pref = device_pref

    def run(self):
        try:
            info = self.model_manager.load_model(self.model_uri, self.device_pref)
            self.finished_ok.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class SingleInferenceWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        model_manager: ModelManager,
        sample: GalaxySample,
        img_mask_ratio: float,
        spec_mask_ratio: float,
        seed: Optional[int],
        use_spec: bool = True,
    ):
        super().__init__()
        self.model_manager = model_manager
        self.sample = sample
        self.img_mask_ratio = img_mask_ratio
        self.spec_mask_ratio = spec_mask_ratio
        self.seed = seed
        self.use_spec = use_spec

    def run(self):
        try:
            res = self.model_manager.run_single_inference(
                self.sample,
                img_mask_ratio=self.img_mask_ratio,
                spec_mask_ratio=self.spec_mask_ratio,
                use_spec=self.use_spec,
                seed=self.seed,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchRedshiftWorker(QThread):
    """Replica generate_redshift_csv.py en lotes rápidos con barra de progreso y cancelación."""

    progress = Signal(int, int)
    finished_ok = Signal(object, str)  # (DataFrame, saved_path)
    failed = Signal(str)

    def __init__(
        self,
        model_manager: ModelManager,
        data_manager: DataManager,
        img_mask_ratio: float,
        spec_mask_ratio: float,
        use_spec: bool = True,
        batch_size: int = 32,
        max_samples: Optional[int] = None,
        output_csv: str = "",
    ):
        super().__init__()
        self.model_manager = model_manager
        self.data_manager = data_manager
        self.img_mask_ratio = img_mask_ratio
        self.spec_mask_ratio = spec_mask_ratio
        self.use_spec = use_spec
        self.batch_size = batch_size
        self.max_samples = max_samples
        self.output_csv = output_csv
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            ds = self.data_manager.active_dataset
            if ds is None:
                raise RuntimeError("No hay dataset cargado.")
            total = len(ds) if self.max_samples is None else min(len(ds), self.max_samples)
            sub_ds = Subset(ds, list(range(total))) if total < len(ds) else ds

            loader = DataLoader(sub_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
            y_test_list: list[np.ndarray] = []
            y_pred_list: list[np.ndarray] = []

            processed = 0
            for batch in loader:
                if self._cancelled:
                    self.failed.emit("Evaluación cancelada por el usuario.")
                    return

                imgs, specs = batch[0], batch[1]
                redshifts = (
                    batch[2]
                    if len(batch) >= 3
                    else torch.full((imgs.shape[0],), float("nan"))
                )

                preds = self.model_manager.predict_redshift_batch(
                    imgs,
                    specs,
                    img_mask_ratio=self.img_mask_ratio,
                    spec_mask_ratio=self.spec_mask_ratio,
                    use_spec=self.use_spec,
                )
                y_test_list.append(
                    redshifts.detach().cpu().numpy().astype(np.float64).reshape(-1)
                )
                y_pred_list.append(preds)

                processed += imgs.shape[0]
                self.progress.emit(min(processed, total), total)

            df = pd.DataFrame(
                {
                    "y_test": np.concatenate(y_test_list),
                    "y_pred": np.concatenate(y_pred_list),
                }
            )
            if self.output_csv:
                df.to_csv(self.output_csv, index=False)

            self.finished_ok.emit(df, self.output_csv)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchEmissionLineWorker(QThread):
    """Evalúa centro, altura y FWHM de líneas de emisión sobre un lote de galaxias."""

    progress = Signal(int, int)
    finished_ok = Signal(object)  # pd.DataFrame con mediciones de líneas
    failed = Signal(str)

    def __init__(
        self,
        model_manager: ModelManager,
        data_manager: DataManager,
        img_mask_ratio: float,
        spec_mask_ratio: float,
        use_spec: bool = True,
        num_samples: int = 300,
        batch_size: int = 32,
        seed: int = 42,
    ):
        super().__init__()
        self.model_manager = model_manager
        self.data_manager = data_manager
        self.img_mask_ratio = img_mask_ratio
        self.spec_mask_ratio = spec_mask_ratio
        self.use_spec = use_spec
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.seed = seed
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            ds = self.data_manager.active_dataset
            if ds is None or self.model_manager.model is None:
                raise RuntimeError("Dataset o modelo no cargados.")

            total = min(len(ds), self.num_samples)
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(len(ds), size=total, replace=False).tolist()
            sub_ds = Subset(ds, indices)
            loader = DataLoader(sub_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)

            torch.manual_seed(self.seed)
            rows: list[dict] = []
            processed = 0

            for batch in loader:
                if self._cancelled:
                    self.failed.emit("Análisis de líneas cancelado.")
                    return

                imgs = batch[0].to(self.model_manager.device)
                specs = self.model_manager.preprocess_spectrum(batch[1]).to(self.model_manager.device)
                z_true = (
                    batch[2].detach().cpu().numpy().reshape(-1)
                    if len(batch) >= 3
                    else np.full(imgs.shape[0], np.nan)
                )

                with torch.no_grad():
                    outputs = self.model_manager.model(
                        imgs,
                        spec=specs if self.use_spec else None,
                        img_mask_ratio=float(self.img_mask_ratio),
                        spec_mask_ratio=float(self.spec_mask_ratio),
                        use_spec=bool(self.use_spec),
                    )

                gt_specs = specs[:, 0, :].detach().cpu().numpy()
                rec_specs = outputs["spec_recon"].detach().cpu().numpy()

                for i in range(imgs.shape[0]):
                    measurements = analyze_galaxy_emission_lines(
                        gt_specs[i], rec_specs[i], float(z_true[i])
                    )
                    for m in measurements:
                        rows.append(
                            {
                                "line_name": m.line_name,
                                "z_spec": float(z_true[i]),
                                "obs_center": m.obs_center,
                                "rec_center": m.rec_center,
                                "center_shift": m.center_shift,
                                "obs_height": m.obs_height,
                                "rec_height": m.rec_height,
                                "height_ratio": m.height_ratio,
                                "obs_width": m.obs_width,
                                "rec_width": m.rec_width,
                                "width_ratio": m.width_ratio,
                            }
                        )

                processed += imgs.shape[0]
                self.progress.emit(min(processed, total), total)

            self.finished_ok.emit(pd.DataFrame(rows))
        except Exception as exc:
            self.failed.emit(str(exc))


class LatentExtractionWorker(QThread):
    """Extrae fused_representation (512D), z_true y z_pred para proyectar el espacio latente."""

    progress = Signal(int, int)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        model_manager: ModelManager,
        data_manager: DataManager,
        img_mask_ratio: float = 0.25,
        spec_mask_ratio: float = 1.0,
        use_spec: bool = True,
        num_samples: int = 800,
        batch_size: int = 64,
        seed: int = 42,
    ):
        super().__init__()
        self.model_manager = model_manager
        self.data_manager = data_manager
        self.img_mask_ratio = img_mask_ratio
        self.spec_mask_ratio = spec_mask_ratio
        self.use_spec = use_spec
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.seed = seed
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            ds = self.data_manager.active_dataset
            if ds is None or self.model_manager.model is None:
                raise RuntimeError("Dataset o modelo no cargados.")

            total = min(len(ds), self.num_samples)
            rng = np.random.default_rng(self.seed)
            indices = np.sort(rng.choice(len(ds), size=total, replace=False)).tolist()
            sub_ds = Subset(ds, indices)
            loader = DataLoader(sub_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)

            torch.manual_seed(self.seed)
            emb_list: list[np.ndarray] = []
            z_true_list: list[np.ndarray] = []
            z_pred_list: list[np.ndarray] = []

            processed = 0
            for batch in loader:
                if self._cancelled:
                    self.failed.emit("Extracción de embeddings cancelada.")
                    return

                imgs = batch[0].to(self.model_manager.device)
                specs = self.model_manager.preprocess_spectrum(batch[1]).to(self.model_manager.device)
                z_t = (
                    batch[2].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    if len(batch) >= 3
                    else np.full(imgs.shape[0], np.nan)
                )

                with torch.no_grad():
                    outputs = self.model_manager.model(
                        imgs,
                        spec=specs if self.use_spec else None,
                        img_mask_ratio=float(self.img_mask_ratio),
                        spec_mask_ratio=float(self.spec_mask_ratio),
                        use_spec=bool(self.use_spec),
                    )

                emb_list.append(outputs["fused_representation"].detach().cpu().numpy())
                z_true_list.append(z_t)
                z_pred_list.append(
                    outputs["redshift_pred"].reshape(-1).detach().cpu().numpy().astype(np.float64)
                )

                processed += imgs.shape[0]
                self.progress.emit(min(processed, total), total)

            z_true_arr = np.concatenate(z_true_list)
            z_pred_arr = np.concatenate(z_pred_list)
            dz_arr = np.abs(z_pred_arr - z_true_arr) / (1.0 + z_true_arr)

            self.finished_ok.emit(
                {
                    "indices": np.array(indices, dtype=np.int64),
                    "embeddings": np.vstack(emb_list),
                    "z_true": z_true_arr,
                    "z_pred": z_pred_arr,
                    "abs_dz": dz_arr,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))