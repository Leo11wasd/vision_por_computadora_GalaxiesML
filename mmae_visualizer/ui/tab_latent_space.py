"""Pestaña 3: Explorador Interactivo del Espacio Latente (fused_representation 512D)."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from config import PALETTE
from core.data_manager import DataManager, GalaxySample
from core.latent_analysis import LatentProjection, project_latent_space
from core.model_manager import ModelManager
from core.workers import LatentExtractionWorker
from visualization.latent_plots import plot_latent_manifold
from .base_tab import BaseTab
from .widgets import MaskSliderControl, MplCanvasWidget


class LatentSpaceTab(BaseTab):
    tab_title = "3. Espacio Latente (PCA / t-SNE / UMAP)"
    galaxySelected = Signal(int)  # Emite índice del dataset al hacer clic en un punto

    def __init__(self, data_manager: DataManager, model_manager: ModelManager, parent=None):
        super().__init__(data_manager, model_manager, parent)
        self.latent_data: Optional[dict] = None
        self.current_projection: Optional[LatentProjection] = None
        self.highlighted_idx: Optional[int] = None
        self._worker: Optional[LatentExtractionWorker] = None
        self._build_ui()

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        left = QVBoxLayout()

        ext_group = QGroupBox("1. Extracción de Embeddings (512D)")
        ext_layout = QVBoxLayout(ext_group)

        self.img_mask_ctrl = MaskSliderControl("Máscara Imagen", 25, PALETTE.accent_red)
        self.spec_mask_ctrl = MaskSliderControl("Máscara Espectro", 100, PALETTE.accent_cyan)
        ext_layout.addWidget(self.img_mask_ctrl)
        ext_layout.addWidget(self.spec_mask_ctrl)

        self.chk_use_spec = QCheckBox("use_spec=True")
        self.chk_use_spec.setChecked(True)
        self.chk_use_spec.toggled.connect(self.spec_mask_ctrl.setEnabled)
        ext_layout.addWidget(self.chk_use_spec)

        row_n = QHBoxLayout()
        row_n.addWidget(QLabel("N galaxias:"))
        self.spin_n = QSpinBox()
        self.spin_n.setRange(20, 20000)
        self.spin_n.setValue(800)
        row_n.addWidget(self.spin_n)

        row_n.addWidget(QLabel("Batch:"))
        self.spin_bs = QSpinBox()
        self.spin_bs.setRange(8, 256)
        self.spin_bs.setValue(64)
        row_n.addWidget(self.spin_bs)
        ext_layout.addLayout(row_n)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        ext_layout.addWidget(self.progress)

        btn_row = QHBoxLayout()
        self.btn_extract = QPushButton("▶ Extraer Espacio Latente")
        self.btn_extract.setObjectName("primaryBtn")
        self.btn_extract.clicked.connect(self._start_extraction)

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_extraction)

        btn_row.addWidget(self.btn_extract)
        btn_row.addWidget(self.btn_cancel)
        ext_layout.addLayout(btn_row)
        left.addWidget(ext_group)

        proj_group = QGroupBox("2. Proyección y Coloración")
        proj_layout = QVBoxLayout(proj_group)

        m_row = QHBoxLayout()
        m_row.addWidget(QLabel("Algoritmo:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(["PCA", "UMAP", "t-SNE"])
        m_row.addWidget(self.combo_method)
        proj_layout.addLayout(m_row)

        c_row = QHBoxLayout()
        c_row.addWidget(QLabel("Colorear por:"))
        self.combo_color = QComboBox()
        self.combo_color.addItems(
            ["z_spec (Redshift Real)", "z_pred (Redshift Predicho)", "|Δz| / (1 + z_spec) (Error)"]
        )
        self.combo_color.currentIndexChanged.connect(self._redraw)
        c_row.addWidget(self.combo_color)
        proj_layout.addLayout(c_row)

        p_row = QHBoxLayout()
        p_row.addWidget(QLabel("Perplexity / Vecinos:"))
        self.spin_param = QSpinBox()
        self.spin_param.setRange(5, 100)
        self.spin_param.setValue(20)
        p_row.addWidget(self.spin_param)
        proj_layout.addLayout(p_row)

        self.chk_pub = QCheckBox("Estilo Publicación (Fondo blanco)")
        self.chk_pub.setChecked(False)
        self.chk_pub.toggled.connect(self._redraw)
        proj_layout.addWidget(self.chk_pub)

        btn_project = QPushButton("Proyectar 2D")
        btn_project.setObjectName("primaryBtn")
        btn_project.clicked.connect(self._compute_and_draw)
        proj_layout.addWidget(btn_project)

        exp_row = QHBoxLayout()
        btn_save_fig = QPushButton("Guardar Gráfica")
        btn_save_fig.clicked.connect(self._save_figure)
        btn_save_emb = QPushButton("Exportar NPZ / CSV")
        btn_save_emb.clicked.connect(self._export_latent)
        exp_row.addWidget(btn_save_fig)
        exp_row.addWidget(btn_save_emb)
        proj_layout.addLayout(exp_row)

        self.lbl_pick_info = QLabel(
            "Tip en vivo: haz clic sobre cualquier punto del mapa para inspeccionar esa galaxia."
        )
        self.lbl_pick_info.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 11.5px;")
        self.lbl_pick_info.setWordWrap(True)
        proj_layout.addWidget(self.lbl_pick_info)

        left.addWidget(proj_group)
        left.addStretch()
        root.addLayout(left, stretch=1)

        self.canvas_widget = MplCanvasWidget(figsize=(10.5, 6.8), dpi=110)
        self.canvas_widget.canvas.mpl_connect("pick_event", self._on_point_picked)
        root.addWidget(self.canvas_widget, stretch=2)

    def on_sample_selected(self, sample: GalaxySample):
        self.highlighted_idx = sample.index
        if self.current_projection is not None:
            self._redraw()

    def _start_extraction(self):
        if not self.model_manager.is_loaded or len(self.data_manager) == 0:
            QMessageBox.warning(self, "Requisitos faltantes", "Carga el dataset HDF5 y el modelo MLflow primero.")
            return
        self.btn_extract.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)

        self._worker = LatentExtractionWorker(
            self.model_manager,
            self.data_manager,
            img_mask_ratio=self.img_mask_ctrl.ratio(),
            spec_mask_ratio=self.spec_mask_ctrl.ratio(),
            use_spec=self.chk_use_spec.isChecked(),
            num_samples=self.spin_n.value(),
            batch_size=self.spin_bs.value(),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_extraction_done)
        self._worker.failed.connect(self._on_extraction_failed)
        self._worker.start()

    def _cancel_extraction(self):
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, cur: int, tot: int):
        pct = int(round(100 * cur / max(tot, 1)))
        self.progress.setValue(pct)
        self.progress.setFormat(f"{cur:,} / {tot:,} ({pct}%)")

    def _on_extraction_done(self, payload: dict):
        self.btn_extract.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.latent_data = payload
        self._compute_and_draw()

    def _on_extraction_failed(self, err: str):
        self.btn_extract.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        QMessageBox.warning(self, "Espacio Latente", err)

    def _compute_and_draw(self):
        if self.latent_data is None:
            QMessageBox.information(self, "Sin embeddings", "Primero extrae el espacio latente.")
            return
        method = self.combo_method.currentText()
        param = self.spin_param.value()
        try:
            self.current_projection = project_latent_space(
                self.latent_data["embeddings"],
                method=method,
                perplexity=float(param),
                n_neighbors=param,
            )
            self._redraw()
        except Exception as exc:
            QMessageBox.critical(self, f"Error en {method}", str(exc))

    def _redraw(self):
        if self.latent_data is None or self.current_projection is None:
            return
        mode = self.combo_color.currentIndex()
        if mode == 0:
            c_vals, c_lbl, cmap = self.latent_data["z_true"], r"$z_{\mathrm{spec}}$", "plasma"
        elif mode == 1:
            c_vals, c_lbl, cmap = self.latent_data["z_pred"], r"$z_{\mathrm{pred}}$", "viridis"
        else:
            c_vals, c_lbl, cmap = self.latent_data["abs_dz"], r"$|\Delta z| / (1 + z_{\mathrm{spec}})$", "magma"

        plot_latent_manifold(
            self.canvas_widget.figure,
            self.current_projection,
            color_values=c_vals,
            color_label=c_lbl,
            indices=self.latent_data["indices"],
            highlighted_dataset_idx=self.highlighted_idx,
            cmap=cmap,
            publication_style=self.chk_pub.isChecked(),
        )
        self.canvas_widget.refresh()

    def _on_point_picked(self, event):
        if self.latent_data is None or not hasattr(event, "ind") or len(event.ind) == 0:
            return
        pos = int(event.ind[0])
        ds_idx = int(self.latent_data["indices"][pos])
        z_t = float(self.latent_data["z_true"][pos])
        z_p = float(self.latent_data["z_pred"][pos])
        self.lbl_pick_info.setText(
            f"Seleccionada Galaxia #{ds_idx} | z_spec={z_t:.4f} | z_pred={z_p:.4f}"
        )
        self.galaxySelected.emit(ds_idx)

    def _save_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Espacio Latente", "mmae_latent_space.png", "PNG (*.png);;PDF (*.pdf)"
        )
        if path:
            self.canvas_widget.figure.savefig(path, dpi=300, bbox_inches="tight")

    def _export_latent(self):
        if self.latent_data is None or self.current_projection is None:
            QMessageBox.information(self, "Sin datos", "Extrae y proyecta el espacio latente primero.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Espacio Latente",
            "mmae_latent_coords.csv",
            "Coordenadas 2D CSV (*.csv);;Embeddings completos NPZ (*.npz)",
        )
        if not path:
            return
        if path.endswith(".npz"):
            np.savez_compressed(
                path,
                indices=self.latent_data["indices"],
                embeddings=self.latent_data["embeddings"],
                coords_2d=self.current_projection.coords_2d,
                z_true=self.latent_data["z_true"],
                z_pred=self.latent_data["z_pred"],
            )
        else:
            df = pd.DataFrame(
                {
                    "dataset_index": self.latent_data["indices"],
                    "dim1": self.current_projection.coords_2d[:, 0],
                    "dim2": self.current_projection.coords_2d[:, 1],
                    "z_spec": self.latent_data["z_true"],
                    "z_pred": self.latent_data["z_pred"],
                    "abs_dz": self.latent_data["abs_dz"],
                }
            )
            df.to_csv(path, index=False)
        QMessageBox.information(self, "Exportado", f"Datos guardados en:\n{path}")