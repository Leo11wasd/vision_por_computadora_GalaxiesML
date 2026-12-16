"""Pestaña 2: Gráficas NeurIPS 2025 — (A) Regresión Redshift Fig. 3 y (B) Líneas de Emisión."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import sys
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import PALETTE, PAPER_BENCHMARKS, REST_EMISSION_LINES
from core.data_manager import DataManager
from core.metrics import compute_redshift_metrics
from core.model_manager import InferenceResult, ModelManager
from core.spectral_analysis import LineMeasurement, analyze_galaxy_emission_lines
from core.workers import BatchEmissionLineWorker, BatchRedshiftWorker
from visualization.emission_line_plots import plot_batch_line_diagnostics, plot_single_galaxy_lines
from visualization.redshift_plots import plot_popout_redshift
from .base_tab import BaseTab
from .widgets import MaskSliderControl, MplCanvasWidget


@dataclass
class ModelComparisonEntry:
    label: str
    scatter_low_z: float
    bias: float
    outlier_rate: float
    df: Optional[pd.DataFrame] = None


class NeurIPSPlotsTab(BaseTab):
    tab_title = "2. Gráficas NeurIPS (Fig. 3 y Líneas)"

    def __init__(self, data_manager: DataManager, model_manager: ModelManager, parent=None):
        super().__init__(data_manager, model_manager, parent)
        self.entries: list[ModelComparisonEntry] = []
        self.primary_df: Optional[pd.DataFrame] = None
        self._batch_worker: Optional[BatchRedshiftWorker] = None

        self.latest_result: Optional[InferenceResult] = None
        self.latest_measurements: list[LineMeasurement] = []
        self.batch_lines_df: Optional[pd.DataFrame] = None
        self._lines_worker: Optional[BatchEmissionLineWorker] = None

        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        self.subtabs = QTabWidget()
        self.subtabs.addTab(self._build_redshift_subtab(), "2A. Regresión de Redshift (Fig. 3)")
        self.subtabs.addTab(
            self._build_emission_lines_subtab(), "2B. Diagnóstico de Líneas de Emisión (Sec. 5.1)"
        )
        root.addWidget(self.subtabs)

    # ==========================================================================
    # SUB-PESTAÑA 2A: REGRESIÓN DE REDSHIFT (FIG. 3)
    # ==========================================================================
    def _build_redshift_subtab(self) -> QWidget:
        page = QWidget()
        root = QHBoxLayout(page)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        left = QVBoxLayout()

        gen_group = QGroupBox("Generar Predicciones de Redshift (Test Set -> CSV)")
        gen_layout = QVBoxLayout(gen_group)

        self.batch_img_mask = MaskSliderControl("Máscara Imagen (Fig. 3 usa 25%)", 25, PALETTE.accent_red)
        self.batch_spec_mask = MaskSliderControl("Máscara Espectro (Fig. 3 usa 100%)", 100, PALETTE.accent_cyan)
        gen_layout.addWidget(self.batch_img_mask)
        gen_layout.addWidget(self.batch_spec_mask)

        cfg_row = QHBoxLayout()
        cfg_row.addWidget(QLabel("Batch:"))
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 512)
        self.spin_batch.setValue(32)
        cfg_row.addWidget(self.spin_batch)

        cfg_row.addWidget(QLabel("Máx. muestras (0=todas):"))
        self.spin_max = QSpinBox()
        self.spin_max.setRange(0, 500000)
        self.spin_max.setValue(0)
        cfg_row.addWidget(self.spin_max)
        gen_layout.addLayout(cfg_row)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        gen_layout.addWidget(self.progress)

        gen_btns = QHBoxLayout()
        self.btn_run_batch = QPushButton("▶ Evaluar Modelo y Guardar CSV")
        self.btn_run_batch.setObjectName("primaryBtn")
        self.btn_run_batch.clicked.connect(self._start_batch_eval)

        self.btn_cancel_batch = QPushButton("Cancelar")
        self.btn_cancel_batch.setObjectName("dangerBtn")
        self.btn_cancel_batch.setEnabled(False)
        self.btn_cancel_batch.clicked.connect(self._cancel_batch_eval)

        gen_btns.addWidget(self.btn_run_batch)
        gen_btns.addWidget(self.btn_cancel_batch)
        gen_layout.addLayout(gen_btns)
        left.addWidget(gen_group)

        cmp_group = QGroupBox("Modelos para Comparación (Gráfica Fig. 3)")
        cmp_layout = QVBoxLayout(cmp_group)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Modelo", "σ_NMAD (Low-z)", "Bias", "Outliers %"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        cmp_layout.addWidget(self.table)

        tbl_btns = QHBoxLayout()
        btn_add_csv = QPushButton("+ Cargar CSV")
        btn_add_csv.clicked.connect(self._add_csv_model)
        btn_add_bench = QPushButton("+ Benchmarks Paper")
        btn_add_bench.clicked.connect(self._add_paper_benchmarks)
        btn_set_primary = QPushButton("Usar en Hist2D")
        btn_set_primary.clicked.connect(self._set_selected_as_primary)
        btn_clear = QPushButton("Limpiar")
        btn_clear.clicked.connect(self._clear_table)
        for b in (btn_add_csv, btn_add_bench, btn_set_primary, btn_clear):
            tbl_btns.addWidget(b)
        cmp_layout.addLayout(tbl_btns)

        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Límite Low-z:"))
        self.spin_low_z = QDoubleSpinBox()
        self.spin_low_z.setRange(0.1, 1.5)
        self.spin_low_z.setSingleStep(0.05)
        self.spin_low_z.setValue(0.40)
        opt_row.addWidget(self.spin_low_z)

        self.chk_pub = QCheckBox("Estilo Publicación (NeurIPS)")
        self.chk_pub.setChecked(True)
        opt_row.addWidget(self.chk_pub)
        cmp_layout.addLayout(opt_row)

        plot_btns = QHBoxLayout()
        btn_plot = QPushButton("Generar Gráfica Fig. 3")
        btn_plot.setObjectName("primaryBtn")
        btn_plot.clicked.connect(self._render_fig3)
        btn_save = QPushButton("Exportar Gráfica (300 DPI)")
        btn_save.clicked.connect(self._save_fig3)
        plot_btns.addWidget(btn_plot)
        plot_btns.addWidget(btn_save)
        cmp_layout.addLayout(plot_btns)

        left.addWidget(cmp_group, stretch=1)
        root.addLayout(left, stretch=1)

        self.canvas_widget = MplCanvasWidget(figsize=(10.5, 6.8), dpi=110)
        root.addWidget(self.canvas_widget, stretch=2)
        return page

    # ==========================================================================
    # SUB-PESTAÑA 2B: DIAGNÓSTICO DE LÍNEAS DE EMISIÓN
    # ==========================================================================
    def _build_emission_lines_subtab(self) -> QWidget:
        page = QWidget()
        root = QHBoxLayout(page)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        left = QVBoxLayout()

        single_group = QGroupBox("Galaxia Actual (Zoom por Línea)")
        single_layout = QVBoxLayout(single_group)

        self.lbl_line_galaxy = QLabel("Ejecuta una inferencia en la Pestaña 1 para analizar sus líneas.")
        self.lbl_line_galaxy.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 11.5px;")
        self.lbl_line_galaxy.setWordWrap(True)
        single_layout.addWidget(self.lbl_line_galaxy)

        self.lines_table = QTableWidget(0, 5)
        self.lines_table.setHorizontalHeaderLabels(["Línea", "Δλ [Å]", "h_obs / h_rec", "W_obs [Å]", "W_rec [Å]"])
        self.lines_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        single_layout.addWidget(self.lines_table)

        btn_show_single = QPushButton("Ver Zoom de Galaxia Actual")
        btn_show_single.clicked.connect(self._render_single_lines)
        single_layout.addWidget(btn_show_single)
        left.addWidget(single_group)

        batch_group = QGroupBox("Diagnóstico Estadístico en Lote (Sec. 5.1)")
        batch_layout = QVBoxLayout(batch_group)

        self.line_img_mask = MaskSliderControl("Máscara Imagen", 0, PALETTE.accent_red)
        self.line_spec_mask = MaskSliderControl("Máscara Espectro", 100, PALETTE.accent_cyan)
        batch_layout.addWidget(self.line_img_mask)
        batch_layout.addWidget(self.line_spec_mask)

        row_n = QHBoxLayout()
        row_n.addWidget(QLabel("Muestras:"))
        self.spin_line_samples = QSpinBox()
        self.spin_line_samples.setRange(20, 10000)
        self.spin_line_samples.setValue(300)
        row_n.addWidget(self.spin_line_samples)

        row_n.addWidget(QLabel("Filtrar línea:"))
        self.combo_line_filter = QComboBox()
        self.combo_line_filter.addItems(["Todas"] + list(REST_EMISSION_LINES.keys()))
        self.combo_line_filter.currentIndexChanged.connect(self._render_batch_lines)
        row_n.addWidget(self.combo_line_filter)
        batch_layout.addLayout(row_n)

        self.lines_progress = QProgressBar()
        self.lines_progress.setValue(0)
        batch_layout.addWidget(self.lines_progress)

        row_btns = QHBoxLayout()
        self.btn_run_lines = QPushButton("▶ Analizar Lote de Líneas")
        self.btn_run_lines.setObjectName("primaryBtn")
        self.btn_run_lines.clicked.connect(self._start_batch_lines)

        self.btn_cancel_lines = QPushButton("Cancelar")
        self.btn_cancel_lines.setObjectName("dangerBtn")
        self.btn_cancel_lines.setEnabled(False)
        self.btn_cancel_lines.clicked.connect(self._cancel_batch_lines)
        row_btns.addWidget(self.btn_run_lines)
        row_btns.addWidget(self.btn_cancel_lines)
        batch_layout.addLayout(row_btns)

        exp_row = QHBoxLayout()
        self.chk_lines_pub = QCheckBox("Estilo Paper")
        self.chk_lines_pub.setChecked(False)
        self.chk_lines_pub.toggled.connect(self._redraw_lines_view)
        exp_row.addWidget(self.chk_lines_pub)

        btn_save_lines_fig = QPushButton("Guardar Gráfica")
        btn_save_lines_fig.clicked.connect(self._save_lines_fig)
        btn_save_lines_csv = QPushButton("Exportar CSV")
        btn_save_lines_csv.clicked.connect(self._save_lines_csv)
        exp_row.addWidget(btn_save_lines_fig)
        exp_row.addWidget(btn_save_lines_csv)
        batch_layout.addLayout(exp_row)

        left.addWidget(batch_group)
        root.addLayout(left, stretch=1)

        self.lines_canvas = MplCanvasWidget(figsize=(10.5, 6.4), dpi=110)
        root.addWidget(self.lines_canvas, stretch=2)
        return page

    # --- Hook público llamado cuando Pestaña 1 termina una inferencia ---
    def on_inference_result(self, result: InferenceResult):
        self.latest_result = result
        self.latest_measurements = analyze_galaxy_emission_lines(
            result.gt_spectrum, result.recon_spectrum, result.z_true
        )
        self.lbl_line_galaxy.setText(
            f"TargetID {result.target_id} | z_spec={result.z_true:.4f} | "
            f"Líneas detectadas: {len(self.latest_measurements)}"
            if result.z_true is not None
            else f"TargetID {result.target_id} (sin z_spec)"
        )
        self.lines_table.setRowCount(len(self.latest_measurements))
        for r, m in enumerate(self.latest_measurements):
            self.lines_table.setItem(r, 0, QTableWidgetItem(m.line_name))
            self.lines_table.setItem(r, 1, QTableWidgetItem(f"{m.center_shift:+.1f}"))
            self.lines_table.setItem(r, 2, QTableWidgetItem(f"{m.obs_height:.2f} / {m.rec_height:.2f}"))
            self.lines_table.setItem(r, 3, QTableWidgetItem(f"{m.obs_width:.1f}"))
            self.lines_table.setItem(r, 4, QTableWidgetItem(f"{m.rec_width:.1f}"))

        self._render_single_lines()

    def _render_single_lines(self):
        if self.latest_result is None:
            return
        plot_single_galaxy_lines(
            self.lines_canvas.figure,
            self.latest_result,
            self.latest_measurements,
            publication_style=self.chk_lines_pub.isChecked(),
        )
        self.lines_canvas.refresh()

    def _start_batch_lines(self):
        if not self.model_manager.is_loaded or len(self.data_manager) == 0:
            QMessageBox.warning(self, "Requisitos faltantes", "Carga el dataset HDF5 y el modelo MLflow primero.")
            return
        self.btn_run_lines.setEnabled(False)
        self.btn_cancel_lines.setEnabled(True)
        self.lines_progress.setValue(0)

        self._lines_worker = BatchEmissionLineWorker(
            self.model_manager,
            self.data_manager,
            img_mask_ratio=self.line_img_mask.ratio(),
            spec_mask_ratio=self.line_spec_mask.ratio(),
            num_samples=self.spin_line_samples.value(),
        )
        self._lines_worker.progress.connect(self._on_lines_progress)
        self._lines_worker.finished_ok.connect(self._on_lines_done)
        self._lines_worker.failed.connect(self._on_lines_failed)
        self._lines_worker.start()

    def _cancel_batch_lines(self):
        if self._lines_worker is not None:
            self._lines_worker.cancel()

    def _on_lines_progress(self, cur: int, tot: int):
        pct = int(round(100 * cur / max(tot, 1)))
        self.lines_progress.setValue(pct)
        self.lines_progress.setFormat(f"{cur:,} / {tot:,} ({pct}%)")

    def _on_lines_done(self, df: pd.DataFrame):
        self.btn_run_lines.setEnabled(True)
        self.btn_cancel_lines.setEnabled(False)
        self.batch_lines_df = df
        self._render_batch_lines()

    def _on_lines_failed(self, msg: str):
        self.btn_run_lines.setEnabled(True)
        self.btn_cancel_lines.setEnabled(False)
        QMessageBox.warning(self, "Análisis de líneas", msg)

    def _render_batch_lines(self):
        if self.batch_lines_df is None or self.batch_lines_df.empty:
            return
        plot_batch_line_diagnostics(
            self.lines_canvas.figure,
            self.batch_lines_df,
            selected_line=self.combo_line_filter.currentText(),
            publication_style=self.chk_lines_pub.isChecked(),
        )
        self.lines_canvas.refresh()

    def _redraw_lines_view(self):
        if self.batch_lines_df is not None and not self.batch_lines_df.empty:
            self._render_batch_lines()
        elif self.latest_result is not None:
            self._render_single_lines()

    def _save_lines_fig(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Gráfica de Líneas", "mmae_emission_lines.png", "PNG (*.png);;PDF (*.pdf)"
        )
        if path:
            self.lines_canvas.figure.savefig(path, dpi=300, bbox_inches="tight")

    def _save_lines_csv(self):
        if self.batch_lines_df is None or self.batch_lines_df.empty:
            QMessageBox.information(self, "Sin datos", "Primero ejecuta el análisis de lote de líneas.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Diagnóstico de Líneas", "mmae_emission_lines.csv", "CSV (*.csv)"
        )
        if path:
            self.batch_lines_df.to_csv(path, index=False)

    # ==========================================================================
    # MÉTODOS DE REGRESIÓN REDSHIFT (SUB-PESTAÑA 2A)
    # ==========================================================================
    def _start_batch_eval(self):
        if not self.model_manager.is_loaded or len(self.data_manager) == 0:
            QMessageBox.warning(self, "Requisitos faltantes", "Carga el dataset HDF5 y el modelo MLflow primero.")
            return
        csv_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar CSV de Predicciones", "mmae_redshift_predictions.csv", "CSV (*.csv)"
        )
        if not csv_path:
            return

        max_s = self.spin_max.value() or None
        self.btn_run_batch.setEnabled(False)
        self.btn_cancel_batch.setEnabled(True)
        self.progress.setValue(0)

        self._batch_worker = BatchRedshiftWorker(
            self.model_manager,
            self.data_manager,
            img_mask_ratio=self.batch_img_mask.ratio(),
            spec_mask_ratio=self.batch_spec_mask.ratio(),
            batch_size=self.spin_batch.value(),
            max_samples=max_s,
            output_csv=csv_path,
        )
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.finished_ok.connect(self._on_batch_done)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.start()

    def _cancel_batch_eval(self):
        if self._batch_worker is not None:
            self._batch_worker.cancel()

    def _on_batch_progress(self, current: int, total: int):
        pct = int(round(100 * current / max(total, 1)))
        self.progress.setValue(pct)
        self.progress.setFormat(f"{current:,} / {total:,} ({pct}%)")

    def _on_batch_done(self, df: pd.DataFrame, saved_path: str):
        self.btn_run_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        label = f"MMAE ({int(self.batch_img_mask.ratio()*100)}%/{int(self.batch_spec_mask.ratio()*100)}%)"
        self._register_dataframe(label, df, make_primary=True)
        self._render_fig3()
        QMessageBox.information(self, "Evaluación completada", f"CSV guardado en:\n{saved_path}")

    def _on_batch_failed(self, msg: str):
        self.btn_run_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        QMessageBox.warning(self, "Evaluación detenida", msg)

    def _add_csv_model(self):
        #options = QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Options()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar CSV de Predicciones (y_test, y_pred)",
            "",
            "CSV (*.csv);;All Files (*)",
            #options=options,
        )
        if not path:
            return

        try:
            df = pd.read_csv(path)
            df.columns = [str(c).strip().lower() for c in df.columns]

            # Aceptar también alias comunes (z_spec / z_pred)
            rename_map = {}
            if "y_test" not in df.columns and "z_spec" in df.columns:
                rename_map["z_spec"] = "y_test"
            if "y_pred" not in df.columns and "z_pred" in df.columns:
                rename_map["z_pred"] = "y_pred"
            if rename_map:
                df = df.rename(columns=rename_map)

            if not {"y_test", "y_pred"}.issubset(df.columns):
                raise ValueError(
                    f"El CSV debe contener las columnas 'y_test' y 'y_pred'.\n"
                    f"Columnas encontradas: {list(df.columns)}"
                )

            df["y_test"] = pd.to_numeric(df["y_test"], errors="coerce")
            df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
            df = df.dropna(subset=["y_test", "y_pred"])
            if df.empty:
                raise ValueError("El CSV no contiene filas numéricas válidas en 'y_test' y 'y_pred'.")

            default_name = Path(path).stem[:18]
            label, ok = QInputDialog.getText(
                self, "Nombre del modelo", "Etiqueta para la gráfica:", text=default_name
            )
            if not ok or not label.strip():
                return

            self._register_dataframe(label.strip(), df, make_primary=(self.primary_df is None))
            self._render_fig3()
        except Exception as exc:
            QMessageBox.critical(self, "Error al cargar CSV", str(exc))

    def _register_dataframe(self, label: str, df: pd.DataFrame, make_primary: bool = False):
        m = compute_redshift_metrics(
            df["y_pred"].values, df["y_test"].values, z_min=0.0, z_max=self.spin_low_z.value()
        )
        self.entries.append(
            ModelComparisonEntry(label, m["sigma_nmad"], m["bias"], m["outlier_rate"], df=df)
        )
        if make_primary:
            self.primary_df = df
        self._refresh_table()

    def _add_paper_benchmarks(self):
        existing = {e.label for e in self.entries}
        for name, val in PAPER_BENCHMARKS.items():
            if name not in existing:
                self.entries.append(ModelComparisonEntry(name, val, np.nan, np.nan, df=None))
        self._refresh_table()
        if self.primary_df is not None:
            self._render_fig3()

    def _set_selected_as_primary(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.entries):
            return
        if self.entries[row].df is None:
            QMessageBox.information(self, "Solo referencia", "Esta fila es un benchmark escalar.")
            return
        self.primary_df = self.entries[row].df
        self._render_fig3()

    def _clear_table(self):
        self.entries.clear()
        self.primary_df = None
        self._refresh_table()
        self.canvas_widget.figure.clear()
        self.canvas_widget.refresh()

    def _refresh_table(self):
        self.table.setRowCount(len(self.entries))
        for r, e in enumerate(self.entries):
            self.table.setItem(r, 0, QTableWidgetItem(e.label))
            self.table.setItem(r, 1, QTableWidgetItem(f"{e.scatter_low_z:.4f}"))
            self.table.setItem(r, 2, QTableWidgetItem("—" if np.isnan(e.bias) else f"{e.bias:+.4f}"))
            self.table.setItem(r, 3, QTableWidgetItem("—" if np.isnan(e.outlier_rate) else f"{e.outlier_rate:.2f}%"))

    def _render_fig3(self):
        if self.primary_df is None:
            QMessageBox.warning(self, "Sin predicciones", "Evalúa el modelo o carga un CSV primero.")
            return
        plot_popout_redshift(
            self.canvas_widget.figure,
            z_photo=self.primary_df["y_pred"].values,
            z_spec=self.primary_df["y_test"].values,
            categories=[e.label for e in self.entries],
            values=[e.scatter_low_z for e in self.entries],
            low_z_limit=self.spin_low_z.value(),
            publication_style=self.chk_pub.isChecked(),
        )
        self.canvas_widget.refresh()

    def _save_fig3(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Figura 3", "photoz_vs_specz_neurips.png", "PNG (*.png);;PDF (*.pdf)"
        )
        if path:
            self.canvas_widget.figure.savefig(path, dpi=300, bbox_inches="tight")