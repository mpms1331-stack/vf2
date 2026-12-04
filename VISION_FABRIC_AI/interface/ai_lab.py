"""
LABORATÓRIO DE IA — Gerenciamento de imagens, anotação manual de defeitos,
preparação de dataset YOLO (70/20/10) e treinamento local da rede neural.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config.constants import (
    CAPTURED_DIR,
    CATEGORY_BY_ID,
    CATEGORY_BY_NAME,
    DATASET_DIR,
    LEARNING_DB_DIR,
    MODELS_DIR,
    OCCURRENCE_CROPS_DIR,
    OCCURRENCES_DIR,
    PRETRAINED_YOLO_MODELS,
    ensure_directories,
)
from core.database import DatabaseManager
from core.dataset_manager import DatasetManager
from core.training import TrainingWorker


class AnnotationCanvas(QWidget):
    """
    Canvas interativo para desenhar caixas delimitadoras (bounding boxes) sobre defeitos.
    Regra de negócio: imagens da categoria Normal não permitem desenhar caixas de defeito.
    """

    boxes_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)

        self._pixmap: Optional[QPixmap] = None
        self._image_rect = QRect()
        self._is_normal_image: bool = False
        self._active_category_id: int = 3
        self._boxes: List[Dict] = []

        self._dragging = False
        self._start_pt: Optional[QPoint] = None
        self._curr_pt: Optional[QPoint] = None

    def set_active_category(self, category_id: int) -> None:
        self._active_category_id = category_id

    def load_image(self, filepath: str, is_normal: bool, boxes: List[Dict]) -> None:
        self._is_normal_image = is_normal
        self._boxes = [dict(b) for b in boxes] if not is_normal else []
        pm = QPixmap(filepath)
        self._pixmap = pm if not pm.isNull() else None
        self.setCursor(Qt.CursorShape.ArrowCursor if is_normal else Qt.CursorShape.CrossCursor)
        self.update()

    def clear_canvas(self) -> None:
        self._pixmap = None
        self._boxes = []
        self._is_normal_image = False
        self.update()

    def get_boxes(self) -> List[Dict]:
        return list(self._boxes)

    def remove_last_box(self) -> None:
        if self._boxes:
            self._boxes.pop()
            self.boxes_changed.emit()
            self.update()

    def clear_boxes(self) -> None:
        if self._boxes:
            self._boxes.clear()
            self.boxes_changed.emit()
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#05070B"))
        painter.setPen(QPen(QColor("#1E293B"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if not self._pixmap:
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Selecione uma imagem na galeria para visualizar ou anotar defeitos.",
            )
            return

        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._image_rect = QRect(x, y, scaled.width(), scaled.height())
        painter.drawPixmap(self._image_rect, scaled)

        # Desenha caixas existentes
        font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        painter.setFont(font)
        for box in self._boxes:
            cat = CATEGORY_BY_ID.get(int(box["category_id"]), CATEGORY_BY_ID[3])
            color = QColor(cat["hex_color"])
            bx = self._image_rect.left() + (box["x_center"] - box["width"] / 2.0) * self._image_rect.width()
            by = self._image_rect.top() + (box["y_center"] - box["height"] / 2.0) * self._image_rect.height()
            bw = box["width"] * self._image_rect.width()
            bh = box["height"] * self._image_rect.height()
            rect = QRect(int(bx), int(by), int(bw), int(bh))

            painter.setPen(QPen(color, 2))
            painter.fillRect(rect, QColor(color.red(), color.green(), color.blue(), 40))
            painter.drawRect(rect)

            label_rect = QRect(rect.left(), max(self._image_rect.top(), rect.top() - 20), 120, 20)
            painter.fillRect(label_rect, color)
            painter.setPen(QColor("#080B10"))
            painter.drawText(label_rect.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, cat["name"])

        # Caixa em desenho
        if self._dragging and self._start_pt and self._curr_pt:
            sel = QRect(self._start_pt, self._curr_pt).normalized().intersected(self._image_rect)
            painter.setPen(QPen(QColor("#22D3EE"), 2, Qt.PenStyle.DashLine))
            painter.fillRect(sel, QColor(34, 211, 238, 45))
            painter.drawRect(sel)

        # Aviso discreto quando imagem é Normal
        if self._is_normal_image:
            banner = QRect(self._image_rect.left(), self._image_rect.top(), self._image_rect.width(), 32)
            painter.fillRect(banner, QColor(16, 185, 129, 190))
            painter.setPen(QColor("#04120D"))
            painter.drawText(
                banner,
                Qt.AlignmentFlag.AlignCenter,
                "IMAGEM NORMAL — Sem caixas de defeito (usada como exemplo negativo no treinamento)",
            )

    def mousePressEvent(self, event) -> None:
        if (
            not self._pixmap
            or self._is_normal_image
            or event.button() != Qt.MouseButton.LeftButton
        ):
            return
        pt = event.position().toPoint()
        if self._image_rect.contains(pt):
            self._dragging = True
            self._start_pt = pt
            self._curr_pt = pt
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._curr_pt = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if not self._dragging or not self._start_pt or not self._curr_pt:
            return
        self._dragging = False
        sel = QRect(self._start_pt, self._curr_pt).normalized().intersected(self._image_rect)
        self._start_pt = None
        self._curr_pt = None

        if sel.width() >= 10 and sel.height() >= 10 and self._image_rect.width() > 0:
            x_center = ((sel.left() + sel.width() / 2.0) - self._image_rect.left()) / self._image_rect.width()
            y_center = ((sel.top() + sel.height() / 2.0) - self._image_rect.top()) / self._image_rect.height()
            width = sel.width() / self._image_rect.width()
            height = sel.height() / self._image_rect.height()
            self._boxes.append(
                {
                    "category_id": self._active_category_id,
                    "x_center": max(0.0, min(1.0, x_center)),
                    "y_center": max(0.0, min(1.0, y_center)),
                    "width": max(0.005, min(1.0, width)),
                    "height": max(0.005, min(1.0, height)),
                }
            )
            self.boxes_changed.emit()
        self.update()


class AILabWidget(QWidget):
    """Seção independente: Laboratório de Inteligência Artificial (v2.2.0 — 2 Classes)."""

    model_activated = Signal(str)  # emite weights_path quando operador ativa explicitamente
    training_progress_signal = Signal(int, int, dict)  # época, total, métricas -> Neural Observer
    generation_created = Signal(dict)  # nova geração criada para revisão em Model Generations
    database_cleared = Signal()  # emitido após confirmação explícita de 'Limpar Dados'

    def __init__(
        self,
        db: DatabaseManager,
        get_camera_frame_cb: Callable[[], Optional[np.ndarray]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.dataset_manager = DatasetManager(db)
        self.get_camera_frame_cb = get_camera_frame_cb
        self.training_worker: Optional[TrainingWorker] = None
        self._selected_image: Optional[Dict] = None
        self._selected_validation_event: Optional[Dict] = None

        self._build_ui()
        self.refresh_all()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Laboratório de Inteligência Artificial")
        title.setObjectName("SectionTitle")
        subtitle = QLabel(
            "Inspeção 2 Classes (000 Normal · 001 Rasgo · 002 Deformação) · "
            "Dataset YOLO (70/20/10), Fotos da Validação e Treinamento Local"
        )
        subtitle.setObjectName("MutedLabel")
        title_box = QVBoxLayout()
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()

        self.btn_clear_data = QPushButton("Limpar Dados")
        self.btn_clear_data.setObjectName("DangerBtn")
        self.btn_clear_data.setToolTip(
            "Remove todos os registros de treinamento, imagens, fotos da validação e modelos da IA (com confirmação)."
        )
        self.btn_clear_data.clicked.connect(self._on_clear_ai_database)
        header.addWidget(self.btn_clear_data)
        layout.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_dataset_tab(), "1. Imagens e Anotação")
        self.tabs.addTab(self._build_training_tab(), "2. Treinamento e Modelos")
        self.tabs.addTab(self._build_validation_photos_tab(), "3. Fotos da Central de Validação")
        layout.addWidget(self.tabs)

    # ------------------------------------------------------------------
    # Aba 1: Gerenciamento de Imagens e Anotação Manual
    # ------------------------------------------------------------------
    def _build_dataset_tab(self) -> QWidget:
        widget = QWidget()
        main_layout = QVBoxLayout(widget)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # Barra superior de ações de captura/importação
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Categoria ao cadastrar:"))
        self.import_category_combo = QComboBox()
        for cat in self.db.get_categories():
            self.import_category_combo.addItem(cat["name"], cat["id"])
        toolbar.addWidget(self.import_category_combo)

        btn_import = QPushButton("Importar Imagens...")
        btn_import.clicked.connect(self._on_import_images)
        toolbar.addWidget(btn_import)

        btn_capture = QPushButton("Capturar da Câmera")
        btn_capture.setObjectName("PrimaryBtn")
        btn_capture.clicked.connect(self._on_capture_from_camera)
        toolbar.addWidget(btn_capture)

        toolbar.addSpacing(16)
        toolbar.addWidget(QLabel("Filtro:"))
        self.filter_type_combo = QComboBox()
        self.filter_type_combo.addItem("Todas as imagens", "all")
        self.filter_type_combo.addItem("Somente Normais", "normal")
        self.filter_type_combo.addItem("Somente Defeituosas", "defect")
        self.filter_type_combo.currentIndexChanged.connect(self.refresh_gallery)
        toolbar.addWidget(self.filter_type_combo)

        self.filter_cat_combo = QComboBox()
        self.filter_cat_combo.addItem("Todas as categorias", None)
        for cat in self.db.get_categories():
            self.filter_cat_combo.addItem(cat["name"], cat["id"])
        self.filter_cat_combo.currentIndexChanged.connect(self.refresh_gallery)
        toolbar.addWidget(self.filter_cat_combo)

        toolbar.addStretch()
        btn_prepare = QPushButton("Preparar Dataset YOLO (70/20/10)")
        btn_prepare.clicked.connect(self._on_prepare_dataset)
        toolbar.addWidget(btn_prepare)
        main_layout.addLayout(toolbar)

        # Resumo de quantidade por categoria
        self.category_summary_label = QLabel()
        self.category_summary_label.setObjectName("MutedLabel")
        self.category_summary_label.setWordWrap(True)
        main_layout.addWidget(self.category_summary_label)

        # Splitter: Galeria à esquerda | Ferramenta de anotação à direita
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("Imagens cadastradas"))
        self.image_list = QListWidget()
        self.image_list.currentItemChanged.connect(self._on_select_image)
        left_layout.addWidget(self.image_list)

        img_actions = QHBoxLayout()
        self.btn_delete_img = QPushButton("Excluir Imagem")
        self.btn_delete_img.setObjectName("DangerBtn")
        self.btn_delete_img.clicked.connect(self._on_delete_selected_image)
        img_actions.addWidget(self.btn_delete_img)
        left_layout.addLayout(img_actions)
        splitter.addWidget(left_panel)

        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_layout = QVBoxLayout(right_panel)

        ann_bar = QHBoxLayout()
        ann_bar.addWidget(QLabel("Classificação da imagem:"))
        self.selected_img_cat_combo = QComboBox()
        for cat in self.db.get_categories():
            self.selected_img_cat_combo.addItem(cat["name"], cat["id"])
        self.selected_img_cat_combo.currentIndexChanged.connect(self._on_change_image_category)
        ann_bar.addWidget(self.selected_img_cat_combo)

        ann_bar.addSpacing(12)
        ann_bar.addWidget(QLabel("Rótulo do retângulo:"))
        self.box_class_combo = QComboBox()
        for cat in self.db.get_categories():
            if cat["is_defect"]:
                self.box_class_combo.addItem(cat["name"], cat["id"])
        self.box_class_combo.currentIndexChanged.connect(self._on_box_class_changed)
        ann_bar.addWidget(self.box_class_combo)
        ann_bar.addStretch()
        right_layout.addLayout(ann_bar)

        self.canvas = AnnotationCanvas()
        self.canvas.boxes_changed.connect(self._on_boxes_changed)
        right_layout.addWidget(self.canvas, 1)

        box_actions = QHBoxLayout()
        self.box_info_label = QLabel("Arraste o mouse sobre a imagem para marcar um defeito.")
        self.box_info_label.setObjectName("MutedLabel")
        box_actions.addWidget(self.box_info_label)
        box_actions.addStretch()

        btn_undo_box = QPushButton("Remover Última Caixa")
        btn_undo_box.clicked.connect(self.canvas.remove_last_box)
        box_actions.addWidget(btn_undo_box)

        btn_clear_boxes = QPushButton("Limpar Caixas")
        btn_clear_boxes.clicked.connect(self.canvas.clear_boxes)
        box_actions.addWidget(btn_clear_boxes)

        btn_save_ann = QPushButton("Salvar Anotações")
        btn_save_ann.setObjectName("PrimaryBtn")
        btn_save_ann.clicked.connect(self._on_save_annotations)
        box_actions.addWidget(btn_save_ann)
        right_layout.addLayout(box_actions)

        splitter.addWidget(right_panel)
        splitter.setSizes([340, 760])
        main_layout.addWidget(splitter, 1)
        return widget

    # ------------------------------------------------------------------
    # Aba 2: Treinamento Real YOLO e Gerenciamento de Modelos
    # ------------------------------------------------------------------
    def _build_training_tab(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        # Coluna esquerda: Hiperparâmetros e controle do treinamento
        left_frame = QFrame()
        left_frame.setObjectName("Panel")
        left_frame.setFixedWidth(360)
        left_layout = QVBoxLayout(left_frame)
        left_layout.setSpacing(12)

        lbl = QLabel("Configuração de Treinamento (YOLO)")
        lbl.setObjectName("SectionTitle")
        left_layout.addWidget(lbl)

        self.dataset_readiness_label = QLabel()
        self.dataset_readiness_label.setWordWrap(True)
        left_layout.addWidget(self.dataset_readiness_label)

        form = QFormLayout()
        self.model_name_input = QLineEdit()
        self.model_name_input.setPlaceholderText("Ex: papel_v1 (opcional)")
        form.addRow("Nome do modelo:", self.model_name_input)

        self.base_model_combo = QComboBox()
        for m in PRETRAINED_YOLO_MODELS:
            self.base_model_combo.addItem(m, m)
        form.addRow("Modelo pré-treinado:", self.base_model_combo)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 300)
        self.epochs_spin.setValue(30)
        form.addRow("Épocas:", self.epochs_spin)

        self.imgsz_combo = QComboBox()
        for sz in (320, 416, 512, 640, 800):
            self.imgsz_combo.addItem(f"{sz} x {sz} px", sz)
        self.imgsz_combo.setCurrentText("640 x 640 px")
        form.addRow("Tamanho da imagem:", self.imgsz_combo)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.batch_spin.setValue(8)
        form.addRow("Tamanho do lote (batch):", self.batch_spin)
        left_layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_start_train = QPushButton("Iniciar Treinamento")
        self.btn_start_train.setObjectName("PrimaryBtn")
        self.btn_start_train.clicked.connect(self._on_start_training)
        btn_row.addWidget(self.btn_start_train)

        self.btn_stop_train = QPushButton("Interromper")
        self.btn_stop_train.setObjectName("DangerBtn")
        self.btn_stop_train.setEnabled(False)
        self.btn_stop_train.clicked.connect(self._on_stop_training)
        btn_row.addWidget(self.btn_stop_train)
        left_layout.addLayout(btn_row)

        self.train_progress = QProgressBar()
        self.train_progress.setValue(0)
        left_layout.addWidget(self.train_progress)

        self.metrics_readout = QLabel(
            "Perda: --   |   mAP50: --   |   mAP50-95: --\nPrecisão: --   |   Revocação: --"
        )
        self.metrics_readout.setStyleSheet("font-family: Consolas, monospace; color: #22D3EE;")
        left_layout.addWidget(self.metrics_readout)

        left_layout.addWidget(QLabel("Registro real do treinamento:"))
        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        left_layout.addWidget(self.train_log, 1)

        layout.addWidget(left_frame)

        # Coluna direita: Modelos treinados e salvos localmente
        right_frame = QFrame()
        right_frame.setObjectName("Panel")
        right_layout = QVBoxLayout(right_frame)

        models_header = QHBoxLayout()
        m_title = QLabel("Modelos Treinados Armazenados Localmente")
        m_title.setObjectName("SectionTitle")
        models_header.addWidget(m_title)
        models_header.addStretch()

        btn_load_external = QPushButton("Carregar Arquivo .pt...")
        btn_load_external.clicked.connect(self._on_load_external_weights)
        models_header.addWidget(btn_load_external)

        btn_activate_model = QPushButton("Ativar Modelo Selecionado")
        btn_activate_model.setObjectName("PrimaryBtn")
        btn_activate_model.clicked.connect(self._on_activate_selected_model)
        models_header.addWidget(btn_activate_model)
        right_layout.addLayout(models_header)

        self.models_table = QTableWidget(0, 8)
        self.models_table.setHorizontalHeaderLabels(
            ["ID", "Nome", "Base", "Épocas", "Perda", "mAP50", "Data", "Status"]
        )
        self.models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.models_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.models_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        right_layout.addWidget(self.models_table, 1)

        layout.addWidget(right_frame, 1)
        return widget

    # ------------------------------------------------------------------
    # Aba 3: Fotos da Central de Validação (visualização e envio ao Dataset)
    # ------------------------------------------------------------------
    def _build_validation_photos_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Filtrar status:"))
        self.val_photos_status_combo = QComboBox()
        for label, key in [
            ("Todos", "Todos"),
            ("Pendentes", "pending"),
            ("Aprovadas", "approved"),
            ("Corrigidas", "corrected"),
            ("Rejeitadas (Normal)", "rejected"),
        ]:
            self.val_photos_status_combo.addItem(label, key)
        self.val_photos_status_combo.currentIndexChanged.connect(self.refresh_validation_photos)
        bar.addWidget(self.val_photos_status_combo)

        btn_ref_val = QPushButton("Atualizar Fotos")
        btn_ref_val.clicked.connect(self.refresh_validation_photos)
        bar.addWidget(btn_ref_val)
        bar.addStretch()

        self.lbl_val_photos_count = QLabel("0 foto(s) recebida(s) da Central de Validação")
        self.lbl_val_photos_count.setObjectName("MutedLabel")
        bar.addWidget(self.lbl_val_photos_count)
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        vl = QVBoxLayout(left_panel)
        vl.addWidget(QLabel("Fotos capturadas / enviadas para a Central de Validação"))
        self.val_photos_list = QListWidget()
        self.val_photos_list.currentItemChanged.connect(self._on_select_validation_photo)
        vl.addWidget(self.val_photos_list)
        splitter.addWidget(left_panel)

        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        vr = QVBoxLayout(right_panel)

        top_row = QHBoxLayout()
        self.lbl_val_photo_title = QLabel("Selecione uma foto da Central de Validação")
        self.lbl_val_photo_title.setObjectName("SectionTitle")
        top_row.addWidget(self.lbl_val_photo_title)
        top_row.addStretch()
        self.btn_import_val_to_lab = QPushButton("Enviar para Dataset do Laboratório")
        self.btn_import_val_to_lab.setObjectName("PrimaryBtn")
        self.btn_import_val_to_lab.setEnabled(False)
        self.btn_import_val_to_lab.clicked.connect(self._on_import_validation_event_to_lab)
        top_row.addWidget(self.btn_import_val_to_lab)
        vr.addLayout(top_row)

        previews = QHBoxLayout()
        self.val_orig_preview = QLabel("Sem imagem original")
        self.val_orig_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.val_orig_preview.setMinimumSize(360, 260)
        self.val_orig_preview.setStyleSheet("background-color: #05070B; border: 1px solid #1E293B; color: #64748B;")
        previews.addWidget(self.val_orig_preview, 3)

        crop_col = QVBoxLayout()
        crop_col.addWidget(QLabel("Recorte do defeito"))
        self.val_crop_preview = QLabel("Sem recorte")
        self.val_crop_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.val_crop_preview.setMinimumSize(180, 180)
        self.val_crop_preview.setStyleSheet("background-color: #05070B; border: 1px solid #1E293B; color: #64748B;")
        crop_col.addWidget(self.val_crop_preview, 1)

        self.lbl_val_photo_meta = QLabel("")
        self.lbl_val_photo_meta.setObjectName("MutedLabel")
        self.lbl_val_photo_meta.setWordWrap(True)
        crop_col.addWidget(self.lbl_val_photo_meta)
        previews.addLayout(crop_col, 1)
        vr.addLayout(previews, 1)

        splitter.addWidget(right_panel)
        splitter.setSizes([360, 740])
        layout.addWidget(splitter, 1)
        return widget

    # ------------------------------------------------------------------
    # Atualizações de estado
    # ------------------------------------------------------------------
    def refresh_all(self) -> None:
        self.refresh_gallery()
        self.refresh_training_readiness()
        self.refresh_models_table()
        self.refresh_validation_photos()

    def refresh_validation_photos(self) -> None:
        status_val = self.val_photos_status_combo.currentData() if hasattr(self, "val_photos_status_combo") else "Todos"
        events = self.db.get_detection_events(
            status=status_val,
            order_by_priority=False,
            limit=300,
        )
        self.lbl_val_photos_count.setText(f"{len(events)} foto(s) da Central de Validação")
        self.tabs.setTabText(2, f"3. Fotos da Central de Validação ({len(events)})")

        status_map = {
            "pending": "PENDENTE",
            "approved": "APROVADA",
            "corrected": "CORRIGIDA",
            "rejected": "NORMAL (REJEITADA)",
        }

        self.val_photos_list.blockSignals(True)
        self.val_photos_list.clear()
        for evt in events:
            effective = evt.get("validated_category") or evt.get("predicted_category") or "Normal"
            st_lbl = status_map.get(evt["validation_status"], evt["validation_status"])
            text = (
                f"[{evt['pause_code']}] {effective} (IA: {evt['predicted_category']} · {evt['confidence'] * 100:.1f}%)\n"
                f"{evt['timestamp']} · {st_lbl}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, evt)
            self.val_photos_list.addItem(item)
        self.val_photos_list.blockSignals(False)

        if self.val_photos_list.count() > 0:
            self.val_photos_list.setCurrentRow(0)
        else:
            self._selected_validation_event = None
            self.btn_import_val_to_lab.setEnabled(False)
            self.lbl_val_photo_title.setText("Nenhuma foto da Central de Validação neste filtro")
            self.val_orig_preview.setPixmap(QPixmap())
            self.val_orig_preview.setText("Sem imagem original")
            self.val_crop_preview.setPixmap(QPixmap())
            self.val_crop_preview.setText("Sem recorte")
            self.lbl_val_photo_meta.setText("")

    def _on_select_validation_photo(self, current: Optional[QListWidgetItem], _prev) -> None:
        if not current:
            self._selected_validation_event = None
            self.btn_import_val_to_lab.setEnabled(False)
            return
        evt = current.data(Qt.ItemDataRole.UserRole)
        self._selected_validation_event = evt
        self.btn_import_val_to_lab.setEnabled(True)

        effective = evt.get("validated_category") or evt.get("predicted_category") or "Normal"
        self.lbl_val_photo_title.setText(
            f"Evento #{evt['id']} — {effective} (Código {evt['pause_code']})"
        )

        orig_path = evt.get("original_image_path", "")
        if orig_path and Path(orig_path).exists():
            pm = QPixmap(orig_path).scaled(
                520, 360, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.val_orig_preview.setPixmap(pm)
            self.val_orig_preview.setText("")
        else:
            self.val_orig_preview.setPixmap(QPixmap())
            self.val_orig_preview.setText("Imagem original não encontrada no disco")

        crop_path = evt.get("crop_image_path", "")
        if crop_path and Path(crop_path).exists():
            pm_c = QPixmap(crop_path).scaled(
                200, 200, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.val_crop_preview.setPixmap(pm_c)
            self.val_crop_preview.setText("")
        else:
            self.val_crop_preview.setPixmap(QPixmap())
            self.val_crop_preview.setText("Recorte indisponível")

        self.lbl_val_photo_meta.setText(
            f"Predição IA: {evt['predicted_category']} ({evt['confidence'] * 100:.1f}%)\n"
            f"Validada como: {evt.get('validated_category') or 'Pendente'}\n"
            f"Status: {evt['validation_status']}\n"
            f"Modelo: {evt['model_version']}\n"
            f"Data: {evt['timestamp']}"
        )

    def _on_import_validation_event_to_lab(self) -> None:
        evt = self._selected_validation_event
        if not evt:
            return
        orig_path = Path(evt.get("original_image_path", ""))
        if not orig_path.exists():
            QMessageBox.warning(
                self,
                "Imagem não encontrada",
                "O arquivo de imagem original deste evento não está mais disponível no disco.",
            )
            return

        effective_name = evt.get("validated_category") or evt.get("predicted_category") or "Normal"
        cat = CATEGORY_BY_NAME.get(effective_name, CATEGORY_BY_NAME["Normal"])
        try:
            saved_img = self.dataset_manager.import_image_file(orig_path, int(cat["id"]))
            if cat["is_defect"]:
                bbox = json.loads(evt.get("bbox_json") or "{}")
                if {"x_center", "y_center", "width", "height"}.issubset(bbox.keys()):
                    self.db.replace_annotations(
                        int(saved_img["id"]),
                        [
                            {
                                "category_id": int(cat["id"]),
                                "x_center": float(bbox["x_center"]),
                                "y_center": float(bbox["y_center"]),
                                "width": float(bbox["width"]),
                                "height": float(bbox["height"]),
                            }
                        ],
                    )
            self.refresh_all()
            self.tabs.setCurrentIndex(0)
            QMessageBox.information(
                self,
                "Foto importada para o Laboratório",
                f"A foto do evento #{evt['id']} foi adicionada ao dataset do Laboratório como '{cat['name']}'.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao importar foto", str(exc))

    def _on_clear_ai_database(self) -> None:
        if self.training_worker and self.training_worker.isRunning():
            QMessageBox.warning(
                self,
                "Treinamento em andamento",
                "Interrompa o treinamento ativo antes de limpar os dados da base da IA.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Confirmar Limpeza da Base de Dados da IA",
            (
                "ATENÇÃO: Esta ação removerá permanentemente:\n\n"
                "• Todas as imagens e anotações de treinamento do Laboratório de IA\n"
                "• Todas as fotos da Central de Validação e da Base de Aprendizagem\n"
                "• Todas as ocorrências, sessões de inspeção e histórico de treinamento\n"
                "• Todos os modelos treinados e gerações locais (.pt)\n\n"
                "As configurações da câmera, ROI e inspeção serão preservadas.\n"
                "Deseja realmente apagar todos os dados da IA?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.db.clear_ai_database()

        # Remove arquivos físicos de imagens, dataset, ocorrências, learning database e pesos treinados
        dirs_to_clean = [
            CAPTURED_DIR,
            DATASET_DIR / "images",
            DATASET_DIR / "labels",
            LEARNING_DB_DIR,
            OCCURRENCES_DIR,
            OCCURRENCE_CROPS_DIR,
            MODELS_DIR,
        ]
        for target_dir in dirs_to_clean:
            if not target_dir.exists():
                continue
            for child in list(target_dir.iterdir()):
                if child.name == ".gitkeep":
                    continue
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                except OSError:
                    pass

        ensure_directories()
        self._selected_image = None
        self._selected_validation_event = None
        self.canvas.clear_canvas()
        self.train_log.clear()
        self.train_progress.setValue(0)
        self.metrics_readout.setText(
            "Perda: --   |   mAP50: --   |   mAP50-95: --\nPrecisão: --   |   Revocação: --"
        )

        self.refresh_all()
        self.database_cleared.emit()
        QMessageBox.information(
            self,
            "Dados da IA removidos",
            "Todos os registros de treinamento, imagens, fotos da validação e modelos locais foram apagados com sucesso.",
        )

    def refresh_gallery(self) -> None:
        counts = self.db.get_category_counts()
        parts = [f"{c['name']}: {c['total_images']}" for c in counts]
        self.category_summary_label.setText("Quantidade por categoria — " + "  ·  ".join(parts))

        filter_type = self.filter_type_combo.currentData()
        normal_filter = True if filter_type == "normal" else (False if filter_type == "defect" else None)
        cat_filter = self.filter_cat_combo.currentData()

        images = self.db.get_images(category_id=cat_filter, normal_filter=normal_filter)
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for img in images:
            status_txt = "NORMAL" if img["is_normal"] else f"{img['annotation_count']} caixa(s)"
            item = QListWidgetItem(
                f"#{img['id']}  {img['filename']}  [{img['category_name']} · {status_txt}]"
            )
            item.setData(Qt.ItemDataRole.UserRole, img)
            self.image_list.addItem(item)
        self.image_list.blockSignals(False)

        if self.image_list.count() > 0:
            self.image_list.setCurrentRow(0)
        else:
            self._selected_image = None
            self.canvas.clear_canvas()

    def refresh_training_readiness(self) -> None:
        ok, msg, stats = self.dataset_manager.validate_for_training()
        color = "#10B981" if ok else "#F59E0B"
        self.dataset_readiness_label.setStyleSheet(f"color: {color}; font-weight: 600;")
        extra_ls = stats.get("validated_learning_samples", 0)
        self.dataset_readiness_label.setText(
            f"{msg}\nTotal combinado (2 classes): {stats['total_images']} imagens "
            f"({stats['normal_images']} normais, {stats['annotated_defect_images']} defeituosas anotadas, "
            f"{extra_ls} validadas da Central de Validação, {stats['total_annotations']} caixas)."
        )

    def refresh_models_table(self) -> None:
        models = self.db.get_trained_models()
        self.models_table.setRowCount(len(models))
        for row_idx, m in enumerate(models):
            loss_txt = f"{m['final_loss']:.4f}" if m["final_loss"] is not None else "--"
            map_txt = f"{m['map50']:.3f}" if m["map50"] is not None else "--"
            status_txt = "ATIVO" if m["is_active"] else "Disponível"
            values = [
                str(m["id"]),
                m["name"],
                m["base_model"],
                str(m["epochs"]),
                loss_txt,
                map_txt,
                m["created_at"],
                status_txt,
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, m)
                self.models_table.setItem(row_idx, col_idx, item)

    # ------------------------------------------------------------------
    # Handlers de Imagens e Anotação
    # ------------------------------------------------------------------
    def _on_import_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Selecionar imagens para o Laboratório de IA",
            "",
            "Imagens (*.jpg *.jpeg *.png *.bmp)",
        )
        if not files:
            return

        category_id = int(self.import_category_combo.currentData())
        imported = 0
        errors = []
        for path_str in files:
            try:
                self.dataset_manager.import_image_file(Path(path_str), category_id)
                imported += 1
            except Exception as exc:
                errors.append(str(exc))

        self.refresh_all()
        if errors:
            QMessageBox.warning(
                self,
                "Importação parcial",
                f"{imported} imagem(ns) importada(s).\nFalhas:\n" + "\n".join(errors[:5]),
            )

    def _on_capture_from_camera(self) -> None:
        frame = self.get_camera_frame_cb()
        if frame is None:
            QMessageBox.warning(
                self,
                "Câmera indisponível",
                "Conecte e inicie a câmera antes de capturar fotografias para o Laboratório de IA.",
            )
            return

        category_id = int(self.import_category_combo.currentData())
        try:
            self.dataset_manager.save_camera_capture(frame, category_id)
            self.refresh_all()
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao capturar imagem", str(exc))

    def _on_select_image(self, current: Optional[QListWidgetItem], _prev) -> None:
        if not current:
            self._selected_image = None
            self.canvas.clear_canvas()
            return

        img = current.data(Qt.ItemDataRole.UserRole)
        self._selected_image = img
        annotations = self.db.get_annotations(img["id"])

        self.selected_img_cat_combo.blockSignals(True)
        idx = self.selected_img_cat_combo.findData(img["category_id"])
        if idx >= 0:
            self.selected_img_cat_combo.setCurrentIndex(idx)
        self.selected_img_cat_combo.blockSignals(False)

        if not img["is_normal"]:
            box_idx = self.box_class_combo.findData(img["category_id"])
            if box_idx >= 0:
                self.box_class_combo.setCurrentIndex(box_idx)
            self.canvas.set_active_category(int(self.box_class_combo.currentData()))

        self.canvas.load_image(img["filepath"], bool(img["is_normal"]), annotations)
        self._update_box_info_label()

    def _on_change_image_category(self) -> None:
        if not self._selected_image:
            return
        new_cat_id = int(self.selected_img_cat_combo.currentData())
        cat = CATEGORY_BY_ID[new_cat_id]
        is_normal = not cat["is_defect"]
        self.db.update_image_category(self._selected_image["id"], new_cat_id, is_normal)
        self.refresh_all()

    def _on_box_class_changed(self) -> None:
        cat_id = self.box_class_combo.currentData()
        if cat_id is not None:
            self.canvas.set_active_category(int(cat_id))

    def _on_boxes_changed(self) -> None:
        self._update_box_info_label()

    def _update_box_info_label(self) -> None:
        if not self._selected_image:
            self.box_info_label.setText("Nenhuma imagem selecionada.")
            return
        if self._selected_image["is_normal"]:
            self.box_info_label.setText("Imagem classificada como Normal: caixas de defeito desabilitadas.")
        else:
            count = len(self.canvas.get_boxes())
            self.box_info_label.setText(f"{count} caixa(s) marcada(s). Clique em 'Salvar Anotações' para persistir.")

    def _on_save_annotations(self) -> None:
        if not self._selected_image:
            return
        self.db.replace_annotations(self._selected_image["id"], self.canvas.get_boxes())
        self.refresh_all()
        QMessageBox.information(self, "Anotações salvas", "Caixas delimitadoras salvas no banco SQLite.")

    def _on_delete_selected_image(self) -> None:
        if not self._selected_image:
            return
        reply = QMessageBox.question(
            self,
            "Excluir imagem",
            f"Deseja remover permanentemente a imagem '{self._selected_image['filename']}' e suas anotações?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        filepath = self.db.delete_image(self._selected_image["id"])
        if filepath:
            path = Path(filepath)
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        self._selected_image = None
        self.refresh_all()

    def _on_prepare_dataset(self) -> None:
        try:
            summary = self.dataset_manager.prepare_yolo_dataset()
            QMessageBox.information(
                self,
                "Dataset YOLO preparado",
                (
                    f"Estrutura YOLO atualizada com sucesso (70/20/10 sem vazamento de duplicatas):\n\n"
                    f"Treinamento: {summary['train_count']} imagens\n"
                    f"Validação: {summary['val_count']} imagens\n"
                    f"Teste: {summary['test_count']} imagens\n\n"
                    f"Arquivo de configuração: {summary['yaml_path']}"
                ),
            )
            self.refresh_training_readiness()
        except Exception as exc:
            QMessageBox.warning(self, "Não foi possível preparar o dataset", str(exc))

    # ------------------------------------------------------------------
    # Handlers de Treinamento e Modelos
    # ------------------------------------------------------------------
    def _on_start_training(self) -> None:
        ok, msg, _stats = self.dataset_manager.validate_for_training()
        if not ok:
            QMessageBox.warning(self, "Dados insuficientes para treinamento", msg)
            return

        if self.training_worker and self.training_worker.isRunning():
            return

        self.train_log.clear()
        self.train_progress.setValue(0)
        self.btn_start_train.setEnabled(False)
        self.btn_stop_train.setEnabled(True)

        self.training_worker = TrainingWorker(
            db=self.db,
            base_model=str(self.base_model_combo.currentData()),
            epochs=int(self.epochs_spin.value()),
            imgsz=int(self.imgsz_combo.currentData()),
            batch_size=int(self.batch_spin.value()),
            model_label=self.model_name_input.text().strip(),
        )
        self.training_worker.log_message.connect(self.train_log.appendPlainText)
        self.training_worker.progress_updated.connect(self._on_train_progress)
        self.training_worker.training_finished.connect(self._on_train_finished)
        self.training_worker.training_failed.connect(self._on_train_failed)
        self.training_worker.start()

    def _on_stop_training(self) -> None:
        if self.training_worker and self.training_worker.isRunning():
            self.training_worker.request_stop()
            self.btn_stop_train.setEnabled(False)

    def _on_train_progress(self, epoch: int, total: int, metrics: Dict) -> None:
        pct = int(round((epoch / max(1, total)) * 100))
        self.train_progress.setValue(pct)
        loss_s = f"{metrics['loss']:.4f}" if metrics.get("loss") is not None else "--"
        m50_s = f"{metrics['map50']:.3f}" if metrics.get("map50") is not None else "--"
        m95_s = f"{metrics['map50_95']:.3f}" if metrics.get("map50_95") is not None else "--"
        prec_s = f"{metrics['precision']:.3f}" if metrics.get("precision") is not None else "--"
        rec_s = f"{metrics['recall']:.3f}" if metrics.get("recall") is not None else "--"
        self.metrics_readout.setText(
            f"Perda: {loss_s}   |   mAP50: {m50_s}   |   mAP50-95: {m95_s}\n"
            f"Precisão: {prec_s}   |   Revocação: {rec_s}"
        )
        self.training_progress_signal.emit(epoch, total, metrics)

    def _on_train_finished(self, result: Dict) -> None:
        self.btn_start_train.setEnabled(True)
        self.btn_stop_train.setEnabled(False)
        self.train_progress.setValue(100)
        self.refresh_models_table()
        self.generation_created.emit(result)

        gen_name = result.get("generation_name") or result.get("name", "Nova Geração")
        reg = result.get("regression_check") or {}
        reg_note = reg.get("reason", "Avaliação independente registrada.")
        QMessageBox.information(
            self,
            "Nova geração treinada (Aguardando aprovação)",
            (
                f"Geração '{gen_name}' salva localmente.\n\n"
                f"Regra de segurança v0.2.0: o modelo em produção NÃO foi substituído automaticamente.\n"
                f"Resultado da análise de regressão: {reg_note}\n\n"
                f"Abra a seção 'Gerações de Modelos' para comparar métricas e aprovar a promoção."
            ),
        )

    def _on_train_failed(self, err_msg: str) -> None:
        self.btn_start_train.setEnabled(True)
        self.btn_stop_train.setEnabled(False)
        self.train_log.appendPlainText(f"[ERRO] {err_msg}")
        QMessageBox.critical(self, "Falha no treinamento", err_msg)

    def _on_activate_selected_model(self) -> None:
        row = self.models_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Selecione um modelo", "Escolha um modelo na tabela para ativar.")
            return
        item = self.models_table.item(row, 0)
        model = item.data(Qt.ItemDataRole.UserRole)
        activated = self.db.set_active_model(model["id"])
        if activated:
            self.refresh_models_table()
            self.model_activated.emit(activated["weights_path"])

    def _on_load_external_weights(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar arquivo de pesos YOLO (.pt)",
            "",
            "Pesos PyTorch/YOLO (*.pt)",
        )
        if not file_path:
            return
        p = Path(file_path)
        self.db.register_model(
            name=p.stem,
            base_model="Importado (.pt)",
            weights_path=str(p),
            epochs=0,
            imgsz=640,
            batch_size=0,
            train_images=0,
            val_images=0,
            final_loss=None,
            map50=None,
            map50_95=None,
            precision_val=None,
            recall_val=None,
            set_active=True,
        )
        self.refresh_models_table()
        self.model_activated.emit(str(p))
