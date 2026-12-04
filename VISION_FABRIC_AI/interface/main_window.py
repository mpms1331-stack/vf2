"""
Janela principal industrial do VISION FABRIC AI (v0.2.0 — NEURAL OBSERVER & CONTINUOUS LEARNING).

Integra de forma incremental todas as funcionalidades da v0.1.0 e v0.2.0:
- Menu lateral industrial com as 8 seções oficiais:
  1. Inspeção
  2. Neural Observer
  3. Laboratório de IA
  4. Central de Validação
  5. Base de Aprendizagem
  6. Gerações de Modelos
  7. Histórico
  8. Configurações
- Barra superior com identificação oficial, modelo/geração em produção e indicadores reais.
- Notificação não-bloqueante de Human Feedback durante a inspeção (SIM / NÃO + classe / NÃO SEI)
  sem travar ou interromper a câmera.
- Abertura direta dos detalhes de qualquer ocorrência clicando no código em Inspeção ou Histórico.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config.constants import APP_NAME, APP_RELEASE_NAME, APP_VERSION, CATEGORIES
from core.camera import CameraWorker
from core.continuous_learning import ContinuousLearningManager
from core.database import DatabaseManager
from core.detection import DefectDetector, InspectionController
from core.image_processing import bgr_to_qimage, draw_inspection_overlay
from core.pause_system import PauseSystem
from interface.ai_lab import AILabWidget
from interface.camera_view import CameraViewWidget
from interface.history import HistoryWidget
from interface.learning_database import LearningDatabaseWidget
from interface.model_generations import ModelGenerationsWidget
from interface.neural_observer import NeuralObserverWidget
from interface.settings import SettingsWidget
from interface.validation_center import ValidationCenterWidget


class MainWindow(QMainWindow):
    """Estação principal desktop do VISION FABRIC AI v0.2.0."""

    def __init__(self, db: DatabaseManager) -> None:
        super().__init__()
        self.db = db
        self.settings: Dict = self.db.get_settings()

        self.detector = DefectDetector()
        self.inspection = InspectionController(self.detector)
        self.pause_system = PauseSystem(self.db)
        self.learning_mgr = ContinuousLearningManager(self.db)
        self.camera_worker: Optional[CameraWorker] = None

        self._current_inspection_id: Optional[int] = None
        self._active_feedback_event: Optional[Dict] = None
        self._correction_mode_open: bool = False

        self.setWindowTitle(f"{APP_NAME} — v{APP_VERSION} ({APP_RELEASE_NAME})")
        self.resize(1460, 880)
        self.setMinimumSize(1180, 720)

        self._build_ui()
        self._load_saved_model()
        self._refresh_recent_faults()
        self._refresh_pending_badge()
        self._sync_status_indicators()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ------------------------------------------------------------------
        # Barra Superior (3 zonas limpas: Marca | Geração em Produção | Status)
        # ------------------------------------------------------------------
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(56)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(18, 0, 18, 0)
        top_layout.setSpacing(20)

        brand = QLabel(f"{APP_NAME}  v{APP_VERSION}")
        brand.setObjectName("BrandTitle")
        top_layout.addWidget(brand)

        self.lbl_prod_gen = QLabel("Produção: Sem geração promovida")
        self.lbl_prod_gen.setStyleSheet("color: #94A3B8; font-size: 12px;")
        top_layout.addWidget(self.lbl_prod_gen)

        top_layout.addStretch()

        self.lbl_pending_top = QLabel("Validações pendentes: 0")
        self.lbl_pending_top.setStyleSheet("color: #F59E0B; font-size: 12px; font-weight: 600;")
        top_layout.addWidget(self.lbl_pending_top)

        self.lbl_cam_status = QLabel("Câmera: Desconectada")
        self.lbl_ai_status = QLabel("IA: Sem modelo treinado")
        self.lbl_insp_status = QLabel("Inspeção: Interrompida")
        for lbl in (self.lbl_cam_status, self.lbl_ai_status, self.lbl_insp_status):
            lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
            top_layout.addWidget(lbl)

        root_layout.addWidget(top_bar)

        # ------------------------------------------------------------------
        # Corpo principal: Menu Lateral (8 seções oficiais) + Conteúdo
        # ------------------------------------------------------------------
        shell = QHBoxLayout()
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("SidePanel")
        sidebar.setFixedWidth(220)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(10, 14, 10, 14)
        sb_layout.setSpacing(4)

        sb_title = QLabel("MÓDULOS DO SISTEMA")
        sb_title.setStyleSheet("color: #64748B; font-size: 10px; font-weight: 700; padding: 4px 8px;")
        sb_layout.addWidget(sb_title)

        self.nav_buttons: List[QPushButton] = []
        nav_items = [
            ("Inspeção", 0),
            ("Neural Observer", 1),
            ("Laboratório de IA", 2),
            ("Central de Validação", 3),
            ("Base de Aprendizagem", 4),
            ("Gerações de Modelos", 5),
            ("Histórico", 6),
            ("Configurações", 7),
        ]
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setObjectName("NavBtn")
            btn.setProperty("active", idx == 0)
            btn.setStyleSheet("text-align: left; padding: 9px 12px;")
            btn.clicked.connect(lambda _checked=False, page=idx: self._switch_page(page))
            self.nav_buttons.append(btn)
            sb_layout.addWidget(btn)

        sb_layout.addStretch()
        sb_footer = QLabel("Execução 100% Local\nPyTorch · YOLO · SQLite")
        sb_footer.setStyleSheet("color: #475569; font-size: 11px; padding: 8px;")
        sb_layout.addWidget(sb_footer)
        shell.addWidget(sidebar)

        # ------------------------------------------------------------------
        # Páginas empilhadas (8 módulos)
        # ------------------------------------------------------------------
        self.stack = QStackedWidget()

        # 0. Inspeção
        self.stack.addWidget(self._build_inspection_page())

        # 1. Neural Observer
        self.neural_observer_widget = NeuralObserverWidget(self.db)
        self.neural_observer_widget.observer_toggled.connect(self._on_observer_toggled)
        self.neural_observer_widget.sampling_changed.connect(self._on_observer_sampling_changed)
        self.neural_observer_widget.layer_selected.connect(self._on_observer_layer_selected)
        self.stack.addWidget(self.neural_observer_widget)

        # 2. Laboratório de IA
        self.ai_lab_widget = AILabWidget(self.db, self._get_current_camera_frame)
        self.ai_lab_widget.model_activated.connect(self._on_model_activated)
        self.ai_lab_widget.training_progress_signal.connect(
            self.neural_observer_widget.update_live_training
        )
        self.ai_lab_widget.generation_created.connect(self._on_generation_created)
        self.ai_lab_widget.database_cleared.connect(self._on_database_cleared)
        self.stack.addWidget(self.ai_lab_widget)

        # 3. Central de Validação
        self.validation_widget = ValidationCenterWidget(self.db, self.learning_mgr)
        self.validation_widget.feedback_submitted.connect(self._on_feedback_submitted_anywhere)
        self.stack.addWidget(self.validation_widget)

        # 4. Base de Aprendizagem
        self.learning_db_widget = LearningDatabaseWidget(self.db)
        self.learning_db_widget.open_training_requested.connect(self._open_ai_lab_training)
        self.stack.addWidget(self.learning_db_widget)

        # 5. Gerações de Modelos
        self.model_generations_widget = ModelGenerationsWidget(self.db)
        self.model_generations_widget.production_model_changed.connect(self._on_model_activated)
        self.stack.addWidget(self.model_generations_widget)

        # 6. Histórico
        self.history_widget = HistoryWidget(self.db)
        self.history_widget.open_occurrence_details.connect(self._open_occurrence_in_validation)
        self.stack.addWidget(self.history_widget)

        # 7. Configurações
        self.settings_widget = SettingsWidget(self.db)
        self.settings_widget.settings_updated.connect(self._on_settings_updated)
        self.settings_widget.camera_reconnect_requested.connect(self._restart_camera)
        self.stack.addWidget(self.settings_widget)

        shell.addWidget(self.stack, 1)
        root_layout.addLayout(shell, 1)
        self.setCentralWidget(root)

    def _build_inspection_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        # Faixa de alerta de pausa (visível quando um defeito dispara código != 000)
        self.pause_banner = QFrame()
        self.pause_banner.setStyleSheet(
            "background-color: #450A0A; border: 1px solid #DC2626; border-radius: 6px;"
        )
        pb_layout = QHBoxLayout(self.pause_banner)
        pb_layout.setContentsMargins(14, 7, 14, 7)
        self.pause_banner_text = QLabel("PAUSA SOLICITADA (SIMULADA)")
        self.pause_banner_text.setStyleSheet("color: #FECACA; font-weight: 700;")
        pb_layout.addWidget(self.pause_banner_text)
        pb_layout.addStretch()
        btn_ack_pause = QPushButton("Reconhecer Pausa (Voltar para 000)")
        btn_ack_pause.clicked.connect(self._on_acknowledge_pause)
        pb_layout.addWidget(btn_ack_pause)
        self.pause_banner.setVisible(False)
        outer.addWidget(self.pause_banner)

        # Barra NÃO-BLOQUEANTE de Human Feedback (câmera continua rodando normalmente)
        self.feedback_banner = QFrame()
        self.feedback_banner.setStyleSheet(
            "background-color: #0D1B2A; border: 1px solid #06B6D4; border-radius: 6px;"
        )
        fb_outer = QVBoxLayout(self.feedback_banner)
        fb_outer.setContentsMargins(14, 8, 14, 8)
        fb_outer.setSpacing(6)

        fb_row1 = QHBoxLayout()
        self.lbl_feedback_prompt = QLabel("DEFEITO IDENTIFICADO — A classificação está correta?")
        self.lbl_feedback_prompt.setStyleSheet("color: #E2E8F0; font-weight: 700;")
        fb_row1.addWidget(self.lbl_feedback_prompt)
        fb_row1.addStretch()

        btn_fb_yes = QPushButton("SIM (Correta)")
        btn_fb_yes.setObjectName("PrimaryBtn")
        btn_fb_yes.clicked.connect(self._on_inline_feedback_yes)
        fb_row1.addWidget(btn_fb_yes)

        btn_fb_no = QPushButton("NÃO (Corrigir)")
        btn_fb_no.setObjectName("DangerBtn")
        btn_fb_no.clicked.connect(self._on_inline_feedback_toggle_correction)
        fb_row1.addWidget(btn_fb_no)

        btn_fb_unsure = QPushButton("NÃO SEI / ANÁLISE")
        btn_fb_unsure.clicked.connect(self._on_inline_feedback_unsure)
        fb_row1.addWidget(btn_fb_unsure)

        btn_fb_open = QPushButton("Abrir na Central")
        btn_fb_open.clicked.connect(self._on_inline_feedback_open_center)
        fb_row1.addWidget(btn_fb_open)
        fb_outer.addLayout(fb_row1)

        # Linha oculta de seleção de categoria real ao clicar em NÃO
        self.fb_correction_row_widget = QWidget()
        fb_row2 = QHBoxLayout(self.fb_correction_row_widget)
        fb_row2.setContentsMargins(0, 0, 0, 0)
        fb_row2.addWidget(QLabel("Selecione a categoria correta:"))
        self.inline_correction_combo = QComboBox()
        for cat in CATEGORIES:
            self.inline_correction_combo.addItem(cat["name"])
        fb_row2.addWidget(self.inline_correction_combo)
        btn_confirm_corr = QPushButton("Confirmar Correção")
        btn_confirm_corr.setObjectName("PrimaryBtn")
        btn_confirm_corr.clicked.connect(self._on_inline_feedback_confirm_correction)
        fb_row2.addWidget(btn_confirm_corr)
        fb_row2.addStretch()
        self.fb_correction_row_widget.setVisible(False)
        fb_outer.addWidget(self.fb_correction_row_widget)

        self.feedback_banner.setVisible(False)
        outer.addWidget(self.feedback_banner)

        # Linha principal: Área central da câmera + Painel lateral direito de operação e falhas
        body = QHBoxLayout()
        body.setSpacing(14)

        center_col = QVBoxLayout()
        center_col.setSpacing(10)

        controls_bar = QHBoxLayout()
        self.btn_connect_cam = QPushButton("Conectar Câmera")
        self.btn_connect_cam.clicked.connect(self._toggle_camera)
        controls_bar.addWidget(self.btn_connect_cam)

        self.btn_draw_roi = QPushButton("Ajustar ROI no Vídeo")
        self.btn_draw_roi.clicked.connect(self._enable_roi_selection)
        controls_bar.addWidget(self.btn_draw_roi)

        controls_bar.addStretch()

        self.btn_start_insp = QPushButton("Iniciar Inspeção")
        self.btn_start_insp.setObjectName("PrimaryBtn")
        self.btn_start_insp.clicked.connect(self._on_start_inspection)
        controls_bar.addWidget(self.btn_start_insp)

        self.btn_stop_insp = QPushButton("Interromper Inspeção")
        self.btn_stop_insp.setObjectName("DangerBtn")
        self.btn_stop_insp.setEnabled(False)
        self.btn_stop_insp.clicked.connect(self._on_stop_inspection)
        controls_bar.addWidget(self.btn_stop_insp)
        center_col.addLayout(controls_bar)

        self.camera_view = CameraViewWidget()
        self.camera_view.roi_changed.connect(self._on_roi_drawn)
        center_col.addWidget(self.camera_view, 1)

        # Barra inferior de métricas (KPIs industriais)
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(10)
        self.val_frames = self._create_metric_card(metrics_row, "Imagens analisadas", "0", "MetricValue")
        self.val_defects = self._create_metric_card(metrics_row, "Defeitos encontrados", "0", "MetricValueAlert")
        self.val_occurrences = self._create_metric_card(metrics_row, "Ocorrências confirmadas", "0", "MetricValue")
        self.val_fps = self._create_metric_card(metrics_row, "Taxa de processamento", "0.0 FPS", "MetricValueCyan")
        self.val_last_code = self._create_metric_card(metrics_row, "Código última ocorrência", "000", "MetricValueCyan")
        center_col.addLayout(metrics_row)

        body.addLayout(center_col, 3)

        # Coluna lateral direita: Status do modelo + Histórico das últimas falhas (clicáveis)
        right_panel = QFrame()
        right_panel.setObjectName("SidePanel")
        right_panel.setFixedWidth(330)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(10)

        ai_box_title = QLabel("Motor de Inteligência Artificial Local")
        ai_box_title.setObjectName("SectionTitle")
        right_layout.addWidget(ai_box_title)

        self.lbl_model_details = QLabel("Nenhum modelo treinado carregado.")
        self.lbl_model_details.setWordWrap(True)
        self.lbl_model_details.setObjectName("MutedLabel")
        right_layout.addWidget(self.lbl_model_details)

        quick_row = QHBoxLayout()
        btn_go_observer = QPushButton("Neural Observer")
        btn_go_observer.clicked.connect(lambda: self._switch_page(1))
        quick_row.addWidget(btn_go_observer)
        btn_go_val = QPushButton("Validar Fila")
        btn_go_val.clicked.connect(lambda: self._switch_page(3))
        quick_row.addWidget(btn_go_val)
        right_layout.addLayout(quick_row)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet("color: #1E293B;")
        right_layout.addWidget(divider)

        faults_header = QHBoxLayout()
        f_title = QLabel("Últimas Falhas (clique p/ validar)")
        f_title.setObjectName("SectionTitle")
        faults_header.addWidget(f_title)
        faults_header.addStretch()
        btn_reset_counts = QPushButton("Zerar")
        btn_reset_counts.clicked.connect(self._on_reset_counters)
        faults_header.addWidget(btn_reset_counts)
        right_layout.addLayout(faults_header)

        self.recent_faults_list = QListWidget()
        self.recent_faults_list.itemClicked.connect(self._on_recent_fault_clicked)
        right_layout.addWidget(self.recent_faults_list, 1)

        body.addWidget(right_panel, 1)
        outer.addLayout(body, 1)
        return page

    def _create_metric_card(self, parent_layout: QHBoxLayout, label: str, initial: str, value_obj: str) -> QLabel:
        card = QFrame()
        card.setObjectName("MetricCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(12, 10, 12, 10)
        c_layout.setSpacing(4)
        lbl = QLabel(label)
        lbl.setObjectName("MutedLabel")
        val = QLabel(initial)
        val.setObjectName(value_obj)
        c_layout.addWidget(lbl)
        c_layout.addWidget(val)
        parent_layout.addWidget(card)
        return val

    # ------------------------------------------------------------------
    # Navegação e indicadores
    # ------------------------------------------------------------------
    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index == 1:
            self.neural_observer_widget.sync_config(
                enabled=bool(self.settings.get("observer_enabled", False)),
                sample_every=int(self.settings.get("observer_sample_every_n", 5)),
                layers=self.detector.observer.layers,
                selected_layer=self.detector.observer.selected_layer,
            )
            self.neural_observer_widget.refresh_training_history()
        elif index == 2:
            self.ai_lab_widget.refresh_all()
        elif index == 3:
            self.validation_widget.refresh_queue()
        elif index == 4:
            self.learning_db_widget.refresh_data()
        elif index == 5:
            self.model_generations_widget.refresh_generations()
        elif index == 6:
            self.history_widget.refresh_history()
        elif index == 7:
            self.settings_widget.load_from_db()

    def _open_ai_lab_training(self) -> None:
        self._switch_page(2)
        self.ai_lab_widget.tabs.setCurrentIndex(1)

    def _open_occurrence_in_validation(self, occurrence_id: int) -> None:
        evt = self.db.get_detection_event_by_occurrence(occurrence_id)
        self._switch_page(3)
        if evt:
            self.validation_widget.focus_event(int(evt["id"]))
        else:
            QMessageBox.information(
                self,
                "Ocorrência anterior à v0.2.0",
                "Esta ocorrência foi registrada antes do sistema de validação v0.2.0 e está preservada no Histórico.",
            )

    def _refresh_pending_badge(self) -> None:
        stats = self.db.get_learning_statistics()
        pending = int(stats.get("pending_review", 0))
        self.lbl_pending_top.setText(f"Validações pendentes: {pending}")
        if len(self.nav_buttons) > 3:
            suffix = f" ({pending})" if pending > 0 else ""
            self.nav_buttons[3].setText(f"Central de Validação{suffix}")

    def _sync_status_indicators(self) -> None:
        cam_connected = self.camera_worker is not None and self.camera_worker.is_connected
        if cam_connected:
            self.lbl_cam_status.setText("Câmera: Conectada")
            self.lbl_cam_status.setStyleSheet("color: #10B981; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_cam_status.setText("Câmera: Desconectada")
            self.lbl_cam_status.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")

        prod_gen = self.db.get_production_generation()
        if prod_gen:
            self.lbl_prod_gen.setText(f"Produção: {prod_gen['generation_name']}")
            self.lbl_prod_gen.setStyleSheet("color: #22D3EE; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_prod_gen.setText("Produção: Sem geração promovida")
            self.lbl_prod_gen.setStyleSheet("color: #94A3B8; font-size: 12px;")

        if self.detector.is_loaded:
            self.lbl_ai_status.setText(f"IA: {self.detector.model_name}")
            self.lbl_ai_status.setStyleSheet("color: #22D3EE; font-size: 12px; font-weight: 600;")
            self.lbl_model_details.setText(
                f"Modelo ativo: {self.detector.model_name}\n"
                f"Camadas inspecionáveis: {len(self.detector.observer.layers)}\n"
                f"Confiança mínima: {self.settings['confidence_threshold']:.2f} · "
                f"Quadros p/ confirmar: {self.settings['consecutive_frames']}"
            )
        else:
            self.lbl_ai_status.setText("IA: Sem modelo treinado")
            self.lbl_ai_status.setStyleSheet("color: #F59E0B; font-size: 12px; font-weight: 600;")
            self.lbl_model_details.setText(
                "Nenhum modelo YOLO treinado carregado.\n"
                "Treine no Laboratório de IA e promova uma geração em Gerações de Modelos."
            )

        if self.inspection.active:
            self.lbl_insp_status.setText("Inspeção: Ativa")
            self.lbl_insp_status.setStyleSheet("color: #10B981; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_insp_status.setText("Inspeção: Interrompida")
            self.lbl_insp_status.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")

    def _load_saved_model(self) -> None:
        prod = self.db.get_production_generation()
        saved_path = (prod["weights_path"] if prod else "") or str(
            self.settings.get("active_model_path", "")
        ).strip()
        if saved_path:
            ok, _msg = self.detector.load_model(saved_path)
            if not ok:
                self.detector.unload()
        self.neural_observer_widget.sync_config(
            enabled=bool(self.settings.get("observer_enabled", False)),
            sample_every=int(self.settings.get("observer_sample_every_n", 5)),
            layers=self.detector.observer.layers,
            selected_layer=self.detector.observer.selected_layer,
        )
        self._sync_status_indicators()

    def _on_model_activated(self, weights_path: str) -> None:
        ok, msg = self.detector.load_model(weights_path)
        self.neural_observer_widget.sync_config(
            enabled=bool(self.settings.get("observer_enabled", False)),
            sample_every=int(self.settings.get("observer_sample_every_n", 5)),
            layers=self.detector.observer.layers,
            selected_layer=self.detector.observer.selected_layer,
        )
        self._sync_status_indicators()
        if not ok:
            QMessageBox.warning(self, "Erro ao carregar modelo", msg)

    def _on_generation_created(self, _result: Dict) -> None:
        self.model_generations_widget.refresh_generations()
        self.neural_observer_widget.refresh_training_history()
        self._sync_status_indicators()

    def _on_database_cleared(self) -> None:
        """Sincroniza todos os módulos após limpeza confirmada da base de dados da IA."""
        if self.inspection.active:
            self._on_stop_inspection()
        self.detector.unload()
        self.settings = self.db.get_settings()
        self.pause_system.acknowledge_pause()
        self.pause_banner.setVisible(False)
        self.feedback_banner.setVisible(False)
        self.fb_correction_row_widget.setVisible(False)
        self._active_feedback_event = None
        self._correction_mode_open = False
        self._on_reset_counters()
        self.val_last_code.setText(self.pause_system.last_code)

        self.validation_widget.refresh_queue()
        self.learning_db_widget.refresh_data()
        self.model_generations_widget.refresh_generations()
        self.history_widget.refresh_history()
        self.neural_observer_widget.refresh_training_history()
        self.neural_observer_widget.sync_config(
            enabled=bool(self.settings.get("observer_enabled", False)),
            sample_every=int(self.settings.get("observer_sample_every_n", 5)),
            layers=self.detector.observer.layers,
            selected_layer=self.detector.observer.selected_layer,
        )
        self._refresh_recent_faults()
        self._refresh_pending_badge()
        self._sync_status_indicators()

    # ------------------------------------------------------------------
    # Neural Observer callbacks
    # ------------------------------------------------------------------
    def _on_observer_toggled(self, enabled: bool) -> None:
        self.settings = self.db.save_settings({"observer_enabled": bool(enabled)})

    def _on_observer_sampling_changed(self, sample_every: int) -> None:
        self.settings = self.db.save_settings({"observer_sample_every_n": max(1, int(sample_every))})

    def _on_observer_layer_selected(self, layer_name: str) -> None:
        self.detector.observer.select_layer(layer_name)

    # ------------------------------------------------------------------
    # Controle de Câmera OpenCV
    # ------------------------------------------------------------------
    def _get_current_camera_frame(self) -> Optional[np.ndarray]:
        if self.camera_worker and self.camera_worker.isRunning():
            return self.camera_worker.get_latest_frame()
        return None

    def _toggle_camera(self) -> None:
        if self.camera_worker and self.camera_worker.isRunning():
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        self._stop_camera()
        self.camera_worker = CameraWorker(
            camera_index=int(self.settings["camera_index"]),
            width=int(self.settings["camera_width"]),
            height=int(self.settings["camera_height"]),
            fps=int(self.settings["camera_fps"]),
        )
        self.camera_worker.frame_ready.connect(self._on_frame_received)
        self.camera_worker.status_changed.connect(self._on_camera_status_changed)
        self.camera_worker.error_occurred.connect(self._on_camera_error)
        self.camera_worker.start()
        self.btn_connect_cam.setText("Desconectar Câmera")

    def _stop_camera(self) -> None:
        if self.inspection.active:
            self._on_stop_inspection()
        if self.camera_worker:
            self.camera_worker.stop()
            self.camera_worker = None
        self.btn_connect_cam.setText("Conectar Câmera")
        self.camera_view.clear_frame("Câmera desconectada.")
        self.val_fps.setText("0.0 FPS")
        self._sync_status_indicators()

    def _restart_camera(self) -> None:
        if self.camera_worker and self.camera_worker.isRunning():
            self._start_camera()

    def _on_camera_status_changed(self, state: str, message: str) -> None:
        if state != "connected":
            self.camera_view.clear_frame(message)
        self._sync_status_indicators()

    def _on_camera_error(self, err_msg: str) -> None:
        self.camera_view.clear_frame(err_msg)
        self._sync_status_indicators()

    # ------------------------------------------------------------------
    # Pipeline de Inspeção em Tempo Real + Neural Observer + Human Feedback
    # ------------------------------------------------------------------
    def _on_start_inspection(self) -> None:
        if not self.camera_worker or not self.camera_worker.is_connected:
            QMessageBox.warning(
                self,
                "Câmera desconectada",
                "Conecte uma câmera USB ou smartphone (DroidCam/Camo) antes de iniciar a inspeção.",
            )
            return

        ok, msg = self.inspection.start()
        if not ok:
            QMessageBox.warning(self, "Inspeção indisponível", msg)
            return

        self._current_inspection_id = self.db.start_inspection_session(
            model_name=self.detector.model_name,
            camera_index=int(self.settings.get("camera_index", 0)),
        )
        self.btn_start_insp.setEnabled(False)
        self.btn_stop_insp.setEnabled(True)
        self._sync_status_indicators()

    def _on_stop_inspection(self) -> None:
        self.inspection.stop()
        if self._current_inspection_id is not None:
            self.db.end_inspection_session(
                self._current_inspection_id,
                self.inspection.frames_analyzed,
                self.inspection.defects_found,
                self.inspection.occurrences_count,
            )
            self._current_inspection_id = None
        self.btn_start_insp.setEnabled(True)
        self.btn_stop_insp.setEnabled(False)
        self._sync_status_indicators()

    def _on_frame_received(self, frame_bgr: np.ndarray, fps: float) -> None:
        detections = []
        confirmed_events = []
        meta: Dict = {}

        observer_enabled = bool(self.settings.get("observer_enabled", False))
        sample_n = max(1, int(self.settings.get("observer_sample_every_n", 5)))
        should_capture_observer = (
            self.inspection.active
            and observer_enabled
            and (self.inspection.frames_analyzed % sample_n == 0)
        )

        if self.inspection.active:
            detections, confirmed_events, meta = self.inspection.process_frame(
                frame_bgr,
                self.settings,
                capture_observer_snapshot=should_capture_observer,
            )

        roi_norm = (
            float(self.settings["roi_x"]),
            float(self.settings["roi_y"]),
            float(self.settings["roi_w"]),
            float(self.settings["roi_h"]),
        )
        rendered = draw_inspection_overlay(
            frame_bgr=frame_bgr,
            detections=detections,
            roi_enabled=bool(self.settings["roi_enabled"]),
            roi_norm=roi_norm,
            inspection_active=self.inspection.active,
            pause_alert_code=self.pause_system.last_code,
            pause_alert_text=self.pause_system.last_description,
        )

        # Atualiza NEURAL OBSERVER somente no quadro amostrado (sem degradar FPS)
        if should_capture_observer:
            snap = self.detector.observer.build_snapshot(
                original_bgr=frame_bgr,
                roi_bgr=meta.get("roi_bgr", frame_bgr),
                detection_overlay_bgr=rendered,
                detections=detections,
                class_probabilities=meta.get("class_probabilities", {}),
                fps=fps,
                preprocess_ms=float(meta.get("preprocess_ms", 0.0)),
                inference_ms=float(meta.get("inference_ms", 0.0)),
                total_ms=float(meta.get("total_ms", 0.0)),
                frames_processed=self.inspection.frames_analyzed,
            )
            self.neural_observer_widget.update_snapshot(snap)

        # Processa ocorrências confirmadas: pausa + evento pendente (original + crop) + notificação não-bloqueante
        for evt in confirmed_events:
            record = self.pause_system.register_confirmed_defect(
                category_name=evt["category_name"],
                confidence=evt["confidence"],
                bbox=evt["bbox"],
                annotated_frame_bgr=rendered,
                model_name=self.detector.model_name,
            )
            self._show_pause_alert(record["pause_code"], record["pause_description"])

            probs = sorted(meta.get("class_probabilities", {}).values(), reverse=True)
            second_best = probs[1] if len(probs) > 1 else None

            pending_event = self.learning_mgr.create_pending_detection_event(
                original_frame_bgr=frame_bgr,
                bbox_xyxy=evt["bbox"],
                predicted_category=evt["category_name"],
                confidence=float(evt["confidence"]),
                model_version=self.detector.model_name,
                pause_code=record["pause_code"],
                occurrence_id=int(record["id"]),
                inspection_id=self._current_inspection_id,
                second_best_confidence=second_best,
                high_conf_audit_rate=float(self.settings.get("high_conf_audit_rate", 0.05)),
            )

            if self.settings.get("validation_mode", "notification") == "notification":
                self._show_non_blocking_feedback(pending_event)

            self._refresh_recent_faults()
            self._refresh_pending_badge()
            self.ai_lab_widget.refresh_validation_photos()

        self.camera_view.update_frame(bgr_to_qimage(rendered))
        self.val_frames.setText(str(self.inspection.frames_analyzed))
        self.val_defects.setText(str(self.inspection.defects_found))
        self.val_occurrences.setText(str(self.inspection.occurrences_count))
        self.val_fps.setText(f"{fps:.1f} FPS")
        self.val_last_code.setText(self.pause_system.last_code)

    # ------------------------------------------------------------------
    # Human Feedback não-bloqueante na tela de inspeção
    # ------------------------------------------------------------------
    def _show_non_blocking_feedback(self, event: Dict) -> None:
        self._active_feedback_event = event
        self._correction_mode_open = False
        self.fb_correction_row_widget.setVisible(False)
        self.lbl_feedback_prompt.setText(
            f"DEFEITO IDENTIFICADO: {event['predicted_category'].upper()} "
            f"({event['confidence'] * 100:.1f}% · Cód. {event['pause_code']} · "
            f"Prioridade {event['learning_priority']:.0f}) — A classificação está correta?"
        )
        self.feedback_banner.setVisible(True)

    def _on_inline_feedback_yes(self) -> None:
        if not self._active_feedback_event:
            return
        self.learning_mgr.submit_human_feedback(
            event_id=int(self._active_feedback_event["id"]),
            decision="confirmed",
        )
        self.feedback_banner.setVisible(False)
        self._active_feedback_event = None
        self._on_feedback_submitted_anywhere()

    def _on_inline_feedback_toggle_correction(self) -> None:
        self._correction_mode_open = not self._correction_mode_open
        self.fb_correction_row_widget.setVisible(self._correction_mode_open)

    def _on_inline_feedback_confirm_correction(self) -> None:
        if not self._active_feedback_event:
            return
        chosen = self.inline_correction_combo.currentText()
        self.learning_mgr.submit_human_feedback(
            event_id=int(self._active_feedback_event["id"]),
            decision="corrected",
            corrected_category=chosen,
        )
        self.feedback_banner.setVisible(False)
        self.fb_correction_row_widget.setVisible(False)
        self._active_feedback_event = None
        self._on_feedback_submitted_anywhere()

    def _on_inline_feedback_unsure(self) -> None:
        if not self._active_feedback_event:
            return
        self.learning_mgr.submit_human_feedback(
            event_id=int(self._active_feedback_event["id"]),
            decision="unsure",
        )
        self.feedback_banner.setVisible(False)
        self._active_feedback_event = None
        self._on_feedback_submitted_anywhere()

    def _on_inline_feedback_open_center(self) -> None:
        if not self._active_feedback_event:
            return
        eid = int(self._active_feedback_event["id"])
        self._switch_page(3)
        self.validation_widget.focus_event(eid)

    def _on_feedback_submitted_anywhere(self) -> None:
        self._refresh_pending_badge()
        self.validation_widget.refresh_queue()
        self.learning_db_widget.refresh_data()
        self.ai_lab_widget.refresh_training_readiness()
        self.ai_lab_widget.refresh_validation_photos()

    # ------------------------------------------------------------------
    # Alertas, falhas recentes e ROI
    # ------------------------------------------------------------------
    def _show_pause_alert(self, code: str, description: str) -> None:
        self.pause_banner_text.setText(
            f"SINAL DE PAUSA SOLICITADO (SIMULADO) — Código {code}: {description}"
        )
        self.pause_banner.setVisible(True)

    def _on_acknowledge_pause(self) -> None:
        self.pause_system.acknowledge_pause()
        self.pause_banner.setVisible(False)
        self.val_last_code.setText(self.pause_system.last_code)

    def _refresh_recent_faults(self) -> None:
        recent = self.db.get_occurrences(limit=25)
        self.recent_faults_list.clear()
        if not recent:
            self.recent_faults_list.addItem("Nenhuma falha confirmada até o momento.")
            return
        for rec in recent:
            txt = (
                f"[{rec['pause_code']}] {rec['category_name']} ({rec['confidence'] * 100:.1f}%)\n"
                f"{rec['timestamp']} — Clique p/ abrir detalhes"
            )
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, int(rec["id"]))
            self.recent_faults_list.addItem(item)

    def _on_recent_fault_clicked(self, item: QListWidgetItem) -> None:
        occ_id = item.data(Qt.ItemDataRole.UserRole)
        if occ_id is not None:
            self._open_occurrence_in_validation(int(occ_id))

    def _on_reset_counters(self) -> None:
        self.inspection.reset_counters()
        self.val_frames.setText("0")
        self.val_defects.setText("0")
        self.val_occurrences.setText("0")

    def _enable_roi_selection(self) -> None:
        self.camera_view.set_roi_edit_mode(True)
        QMessageBox.information(
            self,
            "Ajuste de ROI",
            "Clique e arraste diretamente sobre o vídeo da câmera para definir a Região de Interesse.",
        )

    def _on_roi_drawn(self, rx: float, ry: float, rw: float, rh: float) -> None:
        self.settings_widget.update_roi_fields(rx, ry, rw, rh)

    def _on_settings_updated(self, new_settings: Dict) -> None:
        self.settings = new_settings
        self._sync_status_indicators()

    def closeEvent(self, event) -> None:
        """Encerra câmera e treinamento com segurança ao fechar o programa."""
        self._stop_camera()
        if self.ai_lab_widget.training_worker and self.ai_lab_widget.training_worker.isRunning():
            self.ai_lab_widget.training_worker.request_stop()
            self.ai_lab_widget.training_worker.wait(5000)
        super().closeEvent(event)
