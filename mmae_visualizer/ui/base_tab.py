"""Clase base para módulos/pestañas extensibles de la aplicación."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from core.data_manager import DataManager, GalaxySample
from core.model_manager import ModelManager


class BaseTab(QWidget):
    """Contrato común que reciben todas las pestañas desde MainWindow."""

    tab_title: str = "Módulo"

    def __init__(self, data_manager: DataManager, model_manager: ModelManager, parent=None):
        super().__init__(parent)
        self.data_manager = data_manager
        self.model_manager = model_manager

    def on_dataset_loaded(self, info: dict):
        """Hook llamado cuando se carga o cambia el dataset HDF5."""

    def on_model_loaded(self, info: dict):
        """Hook llamado cuando se carga un modelo MLflow."""

    def on_sample_selected(self, sample: GalaxySample):
        """Hook llamado cuando el usuario cambia la galaxia seleccionada."""