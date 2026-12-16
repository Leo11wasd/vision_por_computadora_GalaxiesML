"""Pestaña 1: Explorador interactivo, control de enmascaramiento e inferencia MMAE."""

from __future__ import annotations

import json
from typing import Optional
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from config import HSC_BANDS, PALETTE
from core.data_manager import DataManager, GalaxySample
from core.model_manager import InferenceResult, ModelManager
from core.workers import SingleInferenceWorker
from visualization.reconstruction_plots import plot_reconstruction_grid, plot_sample_preview
from .base_tab import BaseTab
from .widgets import MaskSliderControl, MetricCard, MplCanvasWidget


class ExplorerTab(BaseTab):
    tab_title = "1. Explorador e Inferencia MMAE"
    inferenceCompleted = Signal(object)  # Emite InferenceResult hacia otras pestañas

    def __init__(self, data_manager: DataManager, model_manager: ModelManager, parent=None):
        super().__init__(data_manager, model_manager, parent)
        self.current_sample: Optional[GalaxySample] = None
        self.current_result: Optional[InferenceResult] = None
        self._worker: Optional[SingleInferenceWorker] = None
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # --- Fila superior: Controles de enmascaramiento y visualización ---
        ctrl_row = QHBoxLayout()

        # Grupo de enmascaramiento
        mask_group = QGroupBox("Control de Enmascaramiento Independiente")
        mask_layout = QVBoxLayout(mask_group)

        sliders_row = QHBoxLayout()
        self.img_mask_slider = MaskSliderControl("Máscara Imagen (2D)", 75, PALETTE.accent_red)
        self.spec_mask_slider = MaskSliderControl("Máscara Espectro (1D)", 75, PALETTE.accent_cyan)
        sliders_row.addWidget(self.img_mask_slider)
        sliders_row.addSpacing(18)
        sliders_row.addWidget(self.spec_mask_slider)
        mask_layout.addLayout(sliders_row)

        presets_row = QHBoxLayout()
        presets_row.addWidget(QLabel("Presets NeurIPS:"))
        btn_fig1 = QPushButton("Fig. 1 (75% / 75%)")
        btn_fig2 = QPushButton("Fig. 2 (0% / 100%)")
        btn_fig3 = QPushButton("Fig. 3 (25% / 100%)")
        btn_fig1.clicked.connect(lambda: self._apply_preset(0.75, 0.75))
        btn_fig2.clicked.connect(lambda: self._apply_preset(0.00, 1.00))
        btn_fig3.clicked.connect(lambda: self._apply_preset(0.25, 1.00))
        for b in (btn_fig1, btn_fig2, btn_fig3):
            presets_row.addWidget(b)
        presets_row.addStretch()

        presets_row.addWidget(QLabel("Seed:"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        presets_row.addWidget(self.seed_spin)
        mask_layout.addLayout(presets_row)

        ctrl_row.addWidget(mask_group, stretch=2)

        # Grupo de opciones visuales y acciones
        action_group = QGroupBox("Visualización y Ejecución")
        action_layout = QVBoxLayout(action_group)

        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Vista Imagen:"))
        self.band_combo = QComboBox()
        self.band_combo.addItems(["RGB (i,r,g)"] + [f"Banda {b}" for b in HSC_BANDS])
        self.band_combo.currentIndexChanged.connect(self._redraw_current_view)
        opt_row.addWidget(self.band_combo)

        self.chk_lines = QCheckBox("Líneas")
        self.chk_lines.setChecked(True)
        self.chk_lines.toggled.connect(self._redraw_current_view)
        opt_row.addWidget(self.chk_lines)

        self.chk_pub_style = QCheckBox("Estilo Paper")
        self.chk_pub_style.setChecked(False)
        self.chk_pub_style.toggled.connect(self._redraw_current_view)
        opt_row.addWidget(self.chk_pub_style)

        self.chk_use_spec = QCheckBox("use_spec")
        self.chk_use_spec.setChecked(True)
        self.chk_use_spec.toggled.connect(self.spec_mask_slider.setEnabled)
        opt_row.addWidget(self.chk_use_spec)

        self.chk_inpaint = QCheckBox("Inpaint")
        self.chk_inpaint.setChecked(False)
        self.chk_inpaint.toggled.connect(self._redraw_current_view)
        opt_row.addWidget(self.chk_inpaint)
        action_layout.addLayout(opt_row)

        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("Previsualizar")
        self.btn_preview.clicked.connect(self._show_preview)

        self.btn_infer = QPushButton("▶ Ejecutar Inferencia MMAE")
        self.btn_infer.setObjectName("primaryBtn")
        self.btn_infer.clicked.connect(self._run_inference)

        self.btn_save_fig = QPushButton("Guardar Gráfica")
        self.btn_save_fig.clicked.connect(self._save_figure)

        self.btn_save_data = QPushButton("Guardar NPZ/JSON")
        self.btn_save_data.clicked.connect(self._save_data)

        for b in (self.btn_preview, self.btn_infer, self.btn_save_fig, self.btn_save_data):
            btn_row.addWidget(b)
        action_layout.addLayout(btn_row)

        ctrl_row.addWidget(action_group, stretch=2)
        root.addLayout(ctrl_row)

        # --- Tarjetas KPI en tiempo real ---
        kpi_row = QHBoxLayout()
        self.card_z_true = MetricCard("Redshift Real (z_spec)", PALETTE.accent_cyan)
        self.card_z_pred = MetricCard("Redshift Predicho (z_pred)", PALETTE.accent_blue)
        self.card_dz = MetricCard("|Δz| / (1 + z_spec)", PALETTE.accent_purple)
        self.card_img_mse = MetricCard("MSE Imagen (Masked)", PALETTE.accent_red)
        self.card_spec_mse = MetricCard("MSE Espectro (Masked)", PALETTE.success)
        for card in (
            self.card_z_true,
            self.card_z_pred,
            self.card_dz,
            self.card_img_mse,
            self.card_spec_mse,
        ):
            kpi_row.addWidget(card)
        root.addLayout(kpi_row)

        # --- Canvas principal ---
        self.canvas_widget = MplCanvasWidget(figsize=(12, 6.2), dpi=110)
        root.addWidget(self.canvas_widget, stretch=1)

    def _apply_preset(self, img_r: float, spec_r: float):
        self.chk_use_spec.setChecked(True)
        self.img_mask_slider.set_ratio(img_r)
        self.spec_mask_slider.set_ratio(spec_r)

    def on_sample_selected(self, sample: GalaxySample):
        self.current_sample = sample
        self.current_result = None
        self.card_z_true.set_value(f"{sample.redshift:.4f}" if sample.redshift is not None else "N/A")
        self.card_z_pred.set_value("—")
        self.card_dz.set_value("—")
        self.card_img_mse.set_value("—")
        self.card_spec_mse.set_value("—")
        self._show_preview()

    def _show_preview(self):
        if self.current_sample is None:
            return
        plot_sample_preview(
            self.canvas_widget.figure,
            self.current_sample,
            band_mode=self.band_combo.currentText(),
            show_lines=self.chk_lines.isChecked(),
            dark_mode=not self.chk_pub_style.isChecked(),
        )
        self.canvas_widget.refresh()

    def _redraw_current_view(self):
        if self.current_result is not None:
            plot_reconstruction_grid(
                self.canvas_widget.figure,
                self.current_result,
                band_mode=self.band_combo.currentText(),
                show_lines=self.chk_lines.isChecked(),
                publication_style=self.chk_pub_style.isChecked(),
                use_inpainted=self.chk_inpaint.isChecked(),
            )
            self.canvas_widget.refresh()
        elif self.current_sample is not None:
            self._show_preview()

    def _run_inference(self):
        if self.current_sample is None:
            QMessageBox.warning(self, "Sin muestra", "Primero carga un dataset y selecciona una galaxia.")
            return
        if not self.model_manager.is_loaded:
            QMessageBox.warning(self, "Modelo no cargado", "Carga primero el modelo MLflow en el panel lateral.")
            return

        self.btn_infer.setEnabled(False)
        self.btn_infer.setText("Ejecutando...")

        self._worker = SingleInferenceWorker(
            self.model_manager,
            self.current_sample,
            img_mask_ratio=self.img_mask_slider.ratio(),
            spec_mask_ratio=self.spec_mask_slider.ratio(),
            seed=self.seed_spin.value(),
            use_spec=self.chk_use_spec.isChecked(),
        )
        self._worker.finished_ok.connect(self._on_inference_done)
        self._worker.failed.connect(self._on_inference_failed)
        self._worker.start()

    def _on_inference_done(self, result: InferenceResult):
        self.btn_infer.setEnabled(True)
        self.btn_infer.setText("▶ Ejecutar Inferencia MMAE")
        self.current_result = result

        self.card_z_true.set_value(f"{result.z_true:.4f}" if result.z_true is not None else "N/A")
        self.card_z_pred.set_value(f"{result.z_pred:.4f}" if result.z_pred is not None else "N/A")
        if result.z_true is not None and result.z_pred is not None:
            dz = abs(result.z_pred - result.z_true) / (1.0 + result.z_true)
            self.card_dz.set_value(f"{dz:.4f}")
        img_m = result.img_masked_mse if result.img_masked_mse is not None else result.img_mse
        spec_m = result.spec_masked_mse if result.spec_masked_mse is not None else result.spec_mse
        self.card_img_mse.set_value(f"{img_m:.4f}")
        self.card_spec_mse.set_value(f"{spec_m:.4f}")

        self._redraw_current_view()
        self.inferenceCompleted.emit(result)

    def _on_inference_failed(self, err: str):
        self.btn_infer.setEnabled(True)
        self.btn_infer.setText("▶ Ejecutar Inferencia MMAE")
        QMessageBox.critical(self, "Error de inferencia", f"Fallo al ejecutar el modelo:\n{err}")

    def _save_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Gráfica",
            f"mmae_galaxy_{self.current_sample.index if self.current_sample else 0}.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
        )
        if path:
            self.canvas_widget.figure.savefig(path, dpi=300, bbox_inches="tight")
            QMessageBox.information(self, "Guardado", f"Gráfica guardada en:\n{path}")

    def _save_data(self):
        if self.current_result is None:
            QMessageBox.warning(self, "Sin resultados", "Ejecuta una inferencia antes de exportar datos.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Resultados Numéricos",
            f"mmae_result_{self.current_result.index}.npz",
            "NumPy Archive (*.npz);;Resumen JSON (*.json)",
        )
        if not path:
            return
        res = self.current_result
        if path.endswith(".json"):
            payload = {
                "index": res.index,
                "target_id": res.target_id,
                "img_mask_ratio": res.img_mask_ratio,
                "spec_mask_ratio": res.spec_mask_ratio,
                "use_spec": res.use_spec,
                "z_true": res.z_true,
                "z_pred": res.z_pred,
                "z_hsc_loss": res.z_hsc_loss,
                "img_mse": res.img_mse,
                "img_masked_mse": res.img_masked_mse,
                "spec_mse": res.spec_mse,
                "spec_masked_mse": res.spec_masked_mse,
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        else:
            np.savez_compressed(
                path,
                gt_image=res.gt_image,
                masked_image=res.masked_image,
                recon_image=res.recon_image,
                inpainted_image=res.inpainted_image,
                gt_spectrum=res.gt_spectrum,
                masked_spectrum=res.masked_spectrum,
                recon_spectrum=res.recon_spectrum,
                img_mask_2d=res.img_mask_2d,
                spec_mask_1d=res.spec_mask_1d,
                fused_representation=res.fused_representation,
                z_true=np.array([res.z_true if res.z_true is not None else np.nan]),
                z_pred=np.array([res.z_pred if res.z_pred is not None else np.nan]),
            )
        QMessageBox.information(self, "Exportación exitosa", f"Resultados guardados en:\n{path}")