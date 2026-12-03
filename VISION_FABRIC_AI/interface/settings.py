"""
Tela de configurações de câmera, parâmetros de inspeção, região de interesse (ROI)
e preparação de interface industrial (CLP) com salvamento automático.
"""

from __future__ import annotations

from typing import Any, Dict

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from config.constants import CAMERA_FPS_OPTIONS, CAMERA_RESOLUTIONS
from core.camera import detect_available_cameras
from core.database import DatabaseManager


class SettingsWidget(QWidget):
    """Configurações persistidas automaticamente no SQLite e em config/settings.json."""

    settings_updated = Signal(dict)
    camera_reconnect_requested = Signal()

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._loading = False
        self._build_ui()
        self.load_from_db()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        title = QLabel("Configurações do Sistema de Inspeção")
        title.setObjectName("SectionTitle")
        subtitle = QLabel("Todas as alterações são salvas automaticamente e restauradas ao reabrir o programa.")
        subtitle.setObjectName("MutedLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        columns = QHBoxLayout()
        columns.setSpacing(14)

        # Painel 1: Câmera USB / Webcam Virtual (DroidCam / Camo)
        cam_panel = QFrame()
        cam_panel.setObjectName("Panel")
        cam_layout = QVBoxLayout(cam_panel)
        cam_title = QLabel("Sistema de Câmeras (USB / DroidCam / Camo)")
        cam_title.setObjectName("SectionTitle")
        cam_layout.addWidget(cam_title)

        cam_form = QFormLayout()
        cam_select_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        cam_select_row.addWidget(self.camera_combo, 1)
        btn_scan = QPushButton("Detectar Câmeras")
        btn_scan.clicked.connect(self.scan_cameras)
        cam_select_row.addWidget(btn_scan)
        cam_form.addRow("Dispositivo:", cam_select_row)

        self.resolution_combo = QComboBox()
        for w, h in CAMERA_RESOLUTIONS:
            self.resolution_combo.addItem(f"{w} x {h}", (w, h))
        cam_form.addRow("Resolução:", self.resolution_combo)

        self.fps_combo = QComboBox()
        for fps in CAMERA_FPS_OPTIONS:
            self.fps_combo.addItem(f"{fps} FPS", fps)
        cam_form.addRow("Taxa de quadros alvo:", self.fps_combo)
        cam_layout.addLayout(cam_form)

        btn_apply_cam = QPushButton("Aplicar e Reconectar Câmera")
        btn_apply_cam.setObjectName("PrimaryBtn")
        btn_apply_cam.clicked.connect(self._apply_and_reconnect)
        cam_layout.addWidget(btn_apply_cam)

        # Seção v0.2.0: Aprendizado Contínuo, Active Learning e Neural Observer
        v2_title = QLabel("Neural Observer & Aprendizado Contínuo (v0.2.0)")
        v2_title.setObjectName("SectionTitle")
        cam_layout.addSpacing(12)
        cam_layout.addWidget(v2_title)

        v2_form = QFormLayout()
        self.validation_mode_combo = QComboBox()
        self.validation_mode_combo.addItem("Notificação não-bloqueante durante inspeção", "notification")
        self.validation_mode_combo.addItem("Somente fila na Central de Validação", "queue")
        v2_form.addRow("Modo de validação humana:", self.validation_mode_combo)

        self.observer_enabled_cb = QCheckBox("Ativar extração de Feature Maps (Neural Observer)")
        v2_form.addRow(self.observer_enabled_cb)

        self.observer_sample_spin = QSpinBox()
        self.observer_sample_spin.setRange(1, 30)
        self.observer_sample_spin.setSuffix(" quadros")
        v2_form.addRow("Amostragem do Neural Observer (1 a cada N):", self.observer_sample_spin)

        self.audit_rate_spin = QDoubleSpinBox()
        self.audit_rate_spin.setRange(0.0, 0.50)
        self.audit_rate_spin.setSingleStep(0.05)
        self.audit_rate_spin.setDecimals(2)
        v2_form.addRow("Taxa de auditoria de alta confiança (0.00 – 0.50):", self.audit_rate_spin)
        cam_layout.addLayout(v2_form)

        cam_layout.addStretch()
        columns.addWidget(cam_panel)

        # Painel 2: Parâmetros de Inspeção e ROI
        insp_panel = QFrame()
        insp_panel.setObjectName("Panel")
        insp_layout = QVBoxLayout(insp_panel)
        insp_title = QLabel("Inspeção Automática e Região de Interesse (ROI)")
        insp_title.setObjectName("SectionTitle")
        insp_layout.addWidget(insp_title)

        insp_form = QFormLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.10, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        insp_form.addRow("Confiança mínima (0.10 – 0.99):", self.conf_spin)

        self.consec_spin = QSpinBox()
        self.consec_spin.setRange(1, 30)
        insp_form.addRow("Quadros consecutivos p/ confirmar:", self.consec_spin)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.5, 60.0)
        self.cooldown_spin.setSingleStep(0.5)
        self.cooldown_spin.setSuffix(" s")
        insp_form.addRow("Intervalo anti-repetição (cooldown):", self.cooldown_spin)

        self.roi_enabled_cb = QCheckBox("Ativar Região de Interesse (ROI)")
        insp_form.addRow(self.roi_enabled_cb)

        self.roi_x_spin = QDoubleSpinBox()
        self.roi_x_spin.setRange(0.0, 0.9)
        self.roi_x_spin.setSingleStep(0.05)
        insp_form.addRow("ROI X inicial (0.0 – 0.9):", self.roi_x_spin)

        self.roi_y_spin = QDoubleSpinBox()
        self.roi_y_spin.setRange(0.0, 0.9)
        self.roi_y_spin.setSingleStep(0.05)
        insp_form.addRow("ROI Y inicial (0.0 – 0.9):", self.roi_y_spin)

        self.roi_w_spin = QDoubleSpinBox()
        self.roi_w_spin.setRange(0.1, 1.0)
        self.roi_w_spin.setSingleStep(0.05)
        insp_form.addRow("ROI Largura (0.1 – 1.0):", self.roi_w_spin)

        self.roi_h_spin = QDoubleSpinBox()
        self.roi_h_spin.setRange(0.1, 1.0)
        self.roi_h_spin.setSingleStep(0.05)
        insp_form.addRow("ROI Altura (0.1 – 1.0):", self.roi_h_spin)
        insp_layout.addLayout(insp_form)

        # Seção CLP / Pausa simulada
        plc_title = QLabel("Interface de Pausa / Preparação CLP (v0.2.0)")
        plc_title.setObjectName("SectionTitle")
        insp_layout.addSpacing(8)
        insp_layout.addWidget(plc_title)

        plc_note = QLabel(
            "Modo atual: Simulação em software. Nenhum acionamento elétrico ou relé é disparado nesta versão."
        )
        plc_note.setObjectName("MutedLabel")
        plc_note.setWordWrap(True)
        insp_layout.addWidget(plc_note)

        plc_form = QFormLayout()
        self.plc_protocol_combo = QComboBox()
        self.plc_protocol_combo.addItems(["SIMULATED", "MODBUS_TCP (Futuro)", "OPC_UA (Futuro)"])
        plc_form.addRow("Protocolo de saída:", self.plc_protocol_combo)

        self.plc_host_input = QLineEdit()
        plc_form.addRow("Endereço IP do CLP:", self.plc_host_input)

        self.plc_port_spin = QSpinBox()
        self.plc_port_spin.setRange(1, 65535)
        plc_form.addRow("Porta TCP:", self.plc_port_spin)
        insp_layout.addLayout(plc_form)

        columns.addWidget(insp_panel)
        layout.addLayout(columns, 1)

        # Conecta salvamento automático em todos os campos
        for widget in (
            self.camera_combo,
            self.resolution_combo,
            self.fps_combo,
            self.plc_protocol_combo,
            self.validation_mode_combo,
        ):
            widget.currentIndexChanged.connect(self._auto_save)

        for spin in (
            self.conf_spin,
            self.consec_spin,
            self.cooldown_spin,
            self.roi_x_spin,
            self.roi_y_spin,
            self.roi_w_spin,
            self.roi_h_spin,
            self.plc_port_spin,
            self.observer_sample_spin,
            self.audit_rate_spin,
        ):
            spin.valueChanged.connect(self._auto_save)

        self.roi_enabled_cb.stateChanged.connect(self._auto_save)
        self.observer_enabled_cb.stateChanged.connect(self._auto_save)
        self.plc_host_input.editingFinished.connect(self._auto_save)

    def scan_cameras(self) -> None:
        current_idx = self.camera_combo.currentData()
        devices = detect_available_cameras(max_indices=8)
        self._loading = True
        self.camera_combo.clear()
        if devices:
            for dev in devices:
                self.camera_combo.addItem(dev.name, dev.index)
        else:
            for fallback_idx in range(4):
                self.camera_combo.addItem(f"Câmera #{fallback_idx} (Manual / Aguardando USB)", fallback_idx)

        if current_idx is not None:
            pos = self.camera_combo.findData(current_idx)
            if pos >= 0:
                self.camera_combo.setCurrentIndex(pos)
        self._loading = False

    def load_from_db(self) -> None:
        self._loading = True
        settings = self.db.get_settings()
        self.scan_cameras()

        cam_pos = self.camera_combo.findData(settings["camera_index"])
        if cam_pos >= 0:
            self.camera_combo.setCurrentIndex(cam_pos)

        res_pos = self.resolution_combo.findData((settings["camera_width"], settings["camera_height"]))
        if res_pos >= 0:
            self.resolution_combo.setCurrentIndex(res_pos)

        fps_pos = self.fps_combo.findData(settings["camera_fps"])
        if fps_pos >= 0:
            self.fps_combo.setCurrentIndex(fps_pos)

        val_mode_pos = self.validation_mode_combo.findData(settings.get("validation_mode", "notification"))
        if val_mode_pos >= 0:
            self.validation_mode_combo.setCurrentIndex(val_mode_pos)

        self.observer_enabled_cb.setChecked(bool(settings.get("observer_enabled", False)))
        self.observer_sample_spin.setValue(int(settings.get("observer_sample_every_n", 5)))
        self.audit_rate_spin.setValue(float(settings.get("high_conf_audit_rate", 0.05)))

        self.conf_spin.setValue(float(settings["confidence_threshold"]))
        self.consec_spin.setValue(int(settings["consecutive_frames"]))
        self.cooldown_spin.setValue(float(settings["dedup_cooldown_sec"]))
        self.roi_enabled_cb.setChecked(bool(settings["roi_enabled"]))
        self.roi_x_spin.setValue(float(settings["roi_x"]))
        self.roi_y_spin.setValue(float(settings["roi_y"]))
        self.roi_w_spin.setValue(float(settings["roi_w"]))
        self.roi_h_spin.setValue(float(settings["roi_h"]))
        self.plc_host_input.setText(str(settings.get("plc_host", "192.168.0.10")))
        self.plc_port_spin.setValue(int(settings.get("plc_port", 502)))
        self._loading = False

    def update_roi_fields(self, rx: float, ry: float, rw: float, rh: float) -> None:
        self._loading = True
        self.roi_x_spin.setValue(rx)
        self.roi_y_spin.setValue(ry)
        self.roi_w_spin.setValue(rw)
        self.roi_h_spin.setValue(rh)
        self._loading = False
        self._auto_save()

    def _collect_settings(self) -> Dict[str, Any]:
        w, h = self.resolution_combo.currentData() or (1280, 720)
        return {
            "camera_index": int(self.camera_combo.currentData() or 0),
            "camera_width": int(w),
            "camera_height": int(h),
            "camera_fps": int(self.fps_combo.currentData() or 30),
            "confidence_threshold": round(float(self.conf_spin.value()), 2),
            "consecutive_frames": int(self.consec_spin.value()),
            "dedup_cooldown_sec": round(float(self.cooldown_spin.value()), 2),
            "roi_enabled": bool(self.roi_enabled_cb.isChecked()),
            "roi_x": round(float(self.roi_x_spin.value()), 3),
            "roi_y": round(float(self.roi_y_spin.value()), 3),
            "roi_w": round(float(self.roi_w_spin.value()), 3),
            "roi_h": round(float(self.roi_h_spin.value()), 3),
            "plc_protocol": self.plc_protocol_combo.currentText(),
            "plc_host": self.plc_host_input.text().strip() or "192.168.0.10",
            "plc_port": int(self.plc_port_spin.value()),
            "validation_mode": str(self.validation_mode_combo.currentData() or "notification"),
            "observer_enabled": bool(self.observer_enabled_cb.isChecked()),
            "observer_sample_every_n": int(self.observer_sample_spin.value()),
            "high_conf_audit_rate": round(float(self.audit_rate_spin.value()), 2),
        }

    def _auto_save(self) -> None:
        if self._loading:
            return
        updated = self.db.save_settings(self._collect_settings())
        self.settings_updated.emit(updated)

    def _apply_and_reconnect(self) -> None:
        self._auto_save()
        self.camera_reconnect_requested.emit()
