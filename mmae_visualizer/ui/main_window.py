"""Ventana principal de MMAE AstroViewer con registro modular de pestañas."""

from __future__ import annotations

from typing import Optional
import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import PALETTE
from core.data_manager import DataManager
from core.model_manager import ModelManager
from core.workers import ModelLoadWorker
from .base_tab import BaseTab
from .tab_explorer import ExplorerTab
from .tab_latent_space import LatentSpaceTab
from .tab_neurips_plots import NeurIPSPlotsTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MMAE AstroViewer — Image-Spectrum Multi-Modal Autoencoder (NeurIPS 2025)")
        self.resize(1480, 900)

        self.data_manager = DataManager()
        self.model_manager = ModelManager()
        self.tabs: list[BaseTab] = []
        self._load_worker: Optional[ModelLoadWorker] = None

        self._build_ui()
        self._register_default_tabs()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # === Panel Lateral Persistente ===
        sidebar = QWidget()
        sidebar.setFixedWidth(340)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.setSpacing(10)

        title = QLabel("MMAE AstroViewer")
        title.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {PALETTE.accent_blue};")
        subtitle = QLabel("Multi-Modal Masked Autoencoder\nHSC Images × DESI Spectra")
        subtitle.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 12px;")
        sb_layout.addWidget(title)
        sb_layout.addWidget(subtitle)

        # 1) Selector de Dataset HDF5
        ds_group = QGroupBox("1. Dataset (HDF5)")
        ds_layout = QVBoxLayout(ds_group)

        h5_row = QHBoxLayout()
        self.txt_h5 = QLineEdit()
        self.txt_h5.setPlaceholderText("Ruta al archivo .hdf5 / .h5...")
        btn_h5 = QPushButton("...")
        btn_h5.setFixedWidth(38)
        btn_h5.clicked.connect(self._browse_h5)
        h5_row.addWidget(self.txt_h5)
        h5_row.addWidget(btn_h5)
        ds_layout.addLayout(h5_row)

        self.chk_test_split = QCheckBox("Usar Test Split 15% (seed=0, como en el paper)")
        self.chk_test_split.setChecked(True)
        self.chk_test_split.toggled.connect(self._on_split_toggled)
        ds_layout.addWidget(self.chk_test_split)

        btn_load_ds = QPushButton("Cargar Dataset HDF5")
        btn_load_ds.setObjectName("primaryBtn")
        btn_load_ds.clicked.connect(self._load_dataset)
        ds_layout.addWidget(btn_load_ds)

        self.lbl_ds_status = QLabel("Estado: Sin cargar")
        self.lbl_ds_status.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 11.5px;")
        self.lbl_ds_status.setWordWrap(True)
        ds_layout.addWidget(self.lbl_ds_status)
        sb_layout.addWidget(ds_group)

        # 2) Selector de Modelo MLflow
        mdl_group = QGroupBox("2. Modelo (MLflow)")
        mdl_layout = QVBoxLayout(mdl_group)

        mdl_row = QHBoxLayout()
        self.txt_model = QLineEdit()
        self.txt_model.setPlaceholderText("Carpeta best_model o URI runs:/...")
        btn_mdl = QPushButton("...")
        btn_mdl.setFixedWidth(38)
        btn_mdl.clicked.connect(self._browse_model)
        mdl_row.addWidget(self.txt_model)
        mdl_row.addWidget(btn_mdl)
        mdl_layout.addLayout(mdl_row)

        dev_row = QHBoxLayout()
        dev_row.addWidget(QLabel("Dispositivo:"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "mps", "cuda", "cpu"])
        dev_row.addWidget(self.combo_device)
        mdl_layout.addLayout(dev_row)

        self.btn_load_model = QPushButton("Cargar Modelo con MLflow")
        self.btn_load_model.setObjectName("primaryBtn")
        self.btn_load_model.clicked.connect(self._load_model)
        mdl_layout.addWidget(self.btn_load_model)

        self.lbl_model_status = QLabel("Estado: Sin cargar")
        self.lbl_model_status.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 11.5px;")
        self.lbl_model_status.setWordWrap(True)
        mdl_layout.addWidget(self.lbl_model_status)
        sb_layout.addWidget(mdl_group)

        # 3) Navegador de Galaxias
        nav_group = QGroupBox("3. Selección de Galaxia")
        nav_layout = QVBoxLayout(nav_group)

        idx_row = QHBoxLayout()
        btn_prev = QPushButton("◀")
        btn_prev.setFixedWidth(36)
        btn_prev.clicked.connect(lambda: self._step_sample(-1))

        self.spin_idx = QSpinBox()
        self.spin_idx.setRange(0, 0)
        self.spin_idx.valueChanged.connect(self._select_sample)

        btn_next = QPushButton("▶")
        btn_next.setFixedWidth(36)
        btn_next.clicked.connect(lambda: self._step_sample(1))

        idx_row.addWidget(btn_prev)
        idx_row.addWidget(self.spin_idx, stretch=1)
        idx_row.addWidget(btn_next)
        nav_layout.addLayout(idx_row)

        quick_row = QHBoxLayout()
        btn_rand = QPushButton("Aleatorio")
        btn_lowz = QPushButton("Low-z (<0.2)")
        btn_highz = QPushButton("High-z (>1.8)")
        btn_rand.clicked.connect(self._pick_random)
        btn_lowz.clicked.connect(lambda: self._pick_z_range(0.01, 0.2))
        btn_highz.clicked.connect(lambda: self._pick_z_range(1.8, 4.2))
        for b in (btn_rand, btn_lowz, btn_highz):
            quick_row.addWidget(b)
        nav_layout.addLayout(quick_row)

        tid_row = QHBoxLayout()
        self.txt_tid = QLineEdit()
        self.txt_tid.setPlaceholderText("Buscar por TargetID...")
        btn_tid = QPushButton("Buscar")
        btn_tid.clicked.connect(self._search_target_id)
        tid_row.addWidget(self.txt_tid)
        tid_row.addWidget(btn_tid)
        nav_layout.addLayout(tid_row)

        sb_layout.addWidget(nav_group)
        sb_layout.addStretch()

        # === Área de Pestañas ===
        self.tab_widget = QTabWidget()
        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.tab_widget, stretch=1)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Listo. Selecciona un archivo HDF5 y tu modelo MLflow para iniciar.")

    def register_tab(self, tab: BaseTab):
        """Método extensible: permite registrar nuevas pestañas dinámicamente."""
        self.tabs.append(tab)
        self.tab_widget.addTab(tab, tab.tab_title)

    def _register_default_tabs(self):
        explorer_tab = ExplorerTab(self.data_manager, self.model_manager, self)
        neurips_tab = NeurIPSPlotsTab(self.data_manager, self.model_manager, self)
        latent_tab = LatentSpaceTab(self.data_manager, self.model_manager, self)

        explorer_tab.inferenceCompleted.connect(neurips_tab.on_inference_result)
        latent_tab.galaxySelected.connect(self.spin_idx.setValue)

        self.register_tab(explorer_tab)
        self.register_tab(neurips_tab)
        self.register_tab(latent_tab)

    def _browse_h5(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar Dataset HDF5", "", "HDF5 Files (*.hdf5 *.h5);;All Files (*)"
        )
        if path:
            self.txt_h5.setText(path)

    def _browse_model(self):
        directory = QFileDialog.getExistingDirectory(self, "Seleccionar Directorio del Modelo MLflow")
        if directory:
            self.txt_model.setText(directory)

    def _load_dataset(self):
        path = self.txt_h5.text().strip()
        if not path:
            QMessageBox.warning(self, "Ruta vacía", "Selecciona un archivo HDF5 primero.")
            return
        try:
            info = self.data_manager.load_dataset(
                path, normalize=True, use_test_split=self.chk_test_split.isChecked()
            )
            self.spin_idx.blockSignals(True)
            self.spin_idx.setRange(0, max(0, info["active_size"] - 1))
            self.spin_idx.setValue(0)
            self.spin_idx.blockSignals(False)

            self.lbl_ds_status.setStyleSheet(f"color: {PALETTE.success}; font-size: 11.5px;")
            self.lbl_ds_status.setText(
                f"Cargado ({info['backend']})\nTotal: {info['total_size']:,} | Activo: {info['active_size']:,}"
            )
            for tab in self.tabs:
                tab.on_dataset_loaded(info)
            self._select_sample(0)
            self.statusBar().showMessage(f"Dataset cargado: {info['active_size']:,} galaxias activas.")
        except Exception as exc:
            QMessageBox.critical(self, "Error cargando HDF5", str(exc))

    def _on_split_toggled(self, checked: bool):
        if self.data_manager.full_dataset is None:
            return
        self.data_manager.set_split_mode(checked)
        n = len(self.data_manager)
        self.spin_idx.setRange(0, max(0, n - 1))
        self.spin_idx.setValue(0)
        self._select_sample(0)

    def _load_model(self):
        uri = self.txt_model.text().strip()
        if not uri:
            QMessageBox.warning(self, "Ruta vacía", "Indica el directorio o URI del modelo MLflow.")
            return
        self.btn_load_model.setEnabled(False)
        self.btn_load_model.setText("Cargando...")
        self.statusBar().showMessage("Cargando modelo PyTorch con MLflow...")

        self._load_worker = ModelLoadWorker(
            self.model_manager, uri, self.combo_device.currentText()
        )
        self._load_worker.finished_ok.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_failed)
        self._load_worker.start()

    def _on_model_loaded(self, info: dict):
        self.btn_load_model.setEnabled(True)
        self.btn_load_model.setText("Cargar Modelo con MLflow")
        self.lbl_model_status.setStyleSheet(f"color: {PALETTE.success}; font-size: 11.5px;")
        self.lbl_model_status.setText(
            f"MMAE_ViT en [{info['device']}]\n"
            f"Parámetros: {info['total_params']:,}\n"
            f"Img: {info['img_size']}px (p={info['patch_size']}) | "
            f"Spec: {info['spectrum_len']}px (p={info['spectrum_patch_size']}) | "
            f"Dim: {info['embed_dim']}"
        )
        for tab in self.tabs:
            tab.on_model_loaded(info)
        self.statusBar().showMessage(f"Modelo MLflow cargado correctamente en {info['device']}.")

    def _on_model_failed(self, err: str):
        self.btn_load_model.setEnabled(True)
        self.btn_load_model.setText("Cargar Modelo con MLflow")
        self.lbl_model_status.setStyleSheet(f"color: {PALETTE.accent_red}; font-size: 11.5px;")
        self.lbl_model_status.setText("Error al cargar modelo")
        QMessageBox.critical(self, "Error cargando MLflow", err)

    def _select_sample(self, idx: int):
        if len(self.data_manager) == 0:
            return
        try:
            sample = self.data_manager.get_sample(idx)
            for tab in self.tabs:
                tab.on_sample_selected(sample)
        except Exception as exc:
            self.statusBar().showMessage(f"Error cargando muestra {idx}: {exc}")

    def _step_sample(self, delta: int):
        if len(self.data_manager) == 0:
            return
        new_idx = (self.spin_idx.value() + delta) % len(self.data_manager)
        self.spin_idx.setValue(new_idx)

    def _pick_random(self):
        n = len(self.data_manager)
        if n > 0:
            self.spin_idx.setValue(int(np.random.randint(0, n)))

    def _pick_z_range(self, z_min: float, z_max: float):
        idx = self.data_manager.find_by_redshift_range(z_min, z_max)
        if idx is None:
            QMessageBox.information(
                self, "Sin coincidencias", f"No se encontró galaxia en z ∈ [{z_min}, {z_max}]."
            )
        else:
            self.spin_idx.setValue(idx)

    def _search_target_id(self):
        q = self.txt_tid.text().strip()
        if not q or len(self.data_manager) == 0:
            return
        idx = self.data_manager.find_by_target_id(q)
        if idx is None:
            QMessageBox.information(
                self, "No encontrado", f"TargetID '{q}' no encontrado en las primeras muestras."
            )
        else:
            self.spin_idx.setValue(idx)

    def closeEvent(self, event):
        self.data_manager.close()
        super().closeEvent(event)