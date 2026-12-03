"""
CENTRAL DE VALIDAÇÃO (PySide6) — Fila priorizada por Active Learning (LEARNING PRIORITY),
inspeção ampliada (original + recorte), aprovação, rejeição, correção de classe e
ajuste manual de caixas delimitadoras.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config.constants import CATEGORIES, CATEGORY_BY_NAME
from core.continuous_learning import ContinuousLearningManager
from core.database import DatabaseManager


class ValidationImageEditor(QWidget):
    """Exibe a fotografia original em tamanho ampliado e permite redesenhar a caixa delimitadora."""

    bbox_edited = Signal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 320)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._pixmap: Optional[QPixmap] = None
        self._image_rect = QRect()
        self._bbox_norm: Dict = {}
        self._dragging = False
        self._start: Optional[QPoint] = None
        self._curr: Optional[QPoint] = None

    def load_event_image(self, image_path: str, bbox_norm: Dict) -> None:
        pm = QPixmap(image_path) if image_path and Path(image_path).exists() else QPixmap()
        self._pixmap = pm if not pm.isNull() else None
        self._bbox_norm = dict(bbox_norm) if bbox_norm else {}
        self.update()

    def get_bbox_norm(self) -> Dict:
        return dict(self._bbox_norm)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#05070B"))
        painter.setPen(QPen(QColor("#1E293B"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if not self._pixmap:
            painter.setPen(QColor("#64748B"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Selecione uma ocorrência na fila.")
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

        if {"x_center", "y_center", "width", "height"}.issubset(self._bbox_norm.keys()):
            bx = self._image_rect.left() + (self._bbox_norm["x_center"] - self._bbox_norm["width"] / 2) * self._image_rect.width()
            by = self._image_rect.top() + (self._bbox_norm["y_center"] - self._bbox_norm["height"] / 2) * self._image_rect.height()
            bw = self._bbox_norm["width"] * self._image_rect.width()
            bh = self._bbox_norm["height"] * self._image_rect.height()
            painter.setPen(QPen(QColor("#22D3EE"), 2))
            painter.fillRect(int(bx), int(by), int(bw), int(bh), QColor(34, 211, 238, 35))
            painter.drawRect(int(bx), int(by), int(bw), int(bh))

        if self._dragging and self._start and self._curr:
            sel = QRect(self._start, self._curr).normalized().intersected(self._image_rect)
            painter.setPen(QPen(QColor("#F59E0B"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(sel)

    def mousePressEvent(self, event) -> None:
        if self._pixmap and event.button() == Qt.MouseButton.LeftButton:
            pt = event.position().toPoint()
            if self._image_rect.contains(pt):
                self._dragging = True
                self._start = pt
                self._curr = pt

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._curr = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if not self._dragging or not self._start or not self._curr:
            return
        self._dragging = False
        sel = QRect(self._start, self._curr).normalized().intersected(self._image_rect)
        self._start = None
        self._curr = None
        if sel.width() >= 12 and sel.height() >= 12 and self._image_rect.width() > 0:
            self._bbox_norm = {
                "x_center": round(((sel.left() + sel.width() / 2.0) - self._image_rect.left()) / self._image_rect.width(), 6),
                "y_center": round(((sel.top() + sel.height() / 2.0) - self._image_rect.top()) / self._image_rect.height(), 6),
                "width": round(sel.width() / self._image_rect.width(), 6),
                "height": round(sel.height() / self._image_rect.height(), 6),
            }
            self.bbox_edited.emit(dict(self._bbox_norm))
        self.update()


class ValidationCenterWidget(QWidget):
    """Central de Validação Humana (Human-in-the-Loop + Active Learning)."""

    feedback_submitted = Signal()

    def __init__(self, db: DatabaseManager, learning_mgr: ContinuousLearningManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self.learning_mgr = learning_mgr
        self._selected_event: Optional[Dict] = None
        self._build_ui()
        self.refresh_queue()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        t = QLabel("Central de Validação — Human-in-the-Loop & Active Learning")
        t.setObjectName("SectionTitle")
        header.addWidget(t)
        header.addStretch()
        self.lbl_pending_summary = QLabel("0 pendentes")
        self.lbl_pending_summary.setStyleSheet("color: #F59E0B; font-weight: 700;")
        header.addWidget(self.lbl_pending_summary)
        btn_ref = QPushButton("Atualizar Fila")
        btn_ref.clicked.connect(self.refresh_queue)
        header.addWidget(btn_ref)
        layout.addLayout(header)

        # Barra de filtros (Status, Categoria, Confiança mínima, Data)
        filters = QHBoxLayout()
        filters.addWidget(QLabel("Status:"))
        self.filter_status = QComboBox()
        for label, key in [
            ("Pendentes", "pending"),
            ("Todos", "Todos"),
            ("Aprovadas", "approved"),
            ("Corrigidas", "corrected"),
            ("Rejeitadas (Normal)", "rejected"),
        ]:
            self.filter_status.addItem(label, key)
        self.filter_status.currentIndexChanged.connect(self.refresh_queue)
        filters.addWidget(self.filter_status)

        filters.addWidget(QLabel("Categoria:"))
        self.filter_cat = QComboBox()
        self.filter_cat.addItem("Todas")
        for c in CATEGORIES:
            self.filter_cat.addItem(c["name"])
        self.filter_cat.currentIndexChanged.connect(self.refresh_queue)
        filters.addWidget(self.filter_cat)

        filters.addWidget(QLabel("Confiança máx.:"))
        self.filter_max_conf = QDoubleSpinBox()
        self.filter_max_conf.setRange(0.10, 1.00)
        self.filter_max_conf.setSingleStep(0.05)
        self.filter_max_conf.setValue(1.00)
        self.filter_max_conf.valueChanged.connect(self.refresh_queue)
        filters.addWidget(self.filter_max_conf)

        filters.addWidget(QLabel("Data (AAAA-MM-DD):"))
        self.filter_date = QLineEdit()
        self.filter_date.setPlaceholderText("Opcional")
        self.filter_date.setFixedWidth(120)
        self.filter_date.editingFinished.connect(self.refresh_queue)
        filters.addWidget(self.filter_date)
        filters.addStretch()
        layout.addLayout(filters)

        # Splitter principal
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Esquerda: Fila ordenada por LEARNING PRIORITY
        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        vl = QVBoxLayout(left_panel)
        vl.addWidget(QLabel("Ocorrências (priorizadas por LEARNING PRIORITY)"))
        self.queue_list = QListWidget()
        self.queue_list.currentItemChanged.connect(self._on_event_selected)
        vl.addWidget(self.queue_list)
        splitter.addWidget(left_panel)

        # Direita: Original ampliado + Recorte + Controles de validação humana
        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        vr = QVBoxLayout(right_panel)

        top_info = QHBoxLayout()
        self.lbl_event_header = QLabel("Selecione uma ocorrência para validar")
        self.lbl_event_header.setObjectName("SectionTitle")
        top_info.addWidget(self.lbl_event_header)
        top_info.addStretch()
        self.lbl_priority = QLabel("")
        self.lbl_priority.setStyleSheet("font-family: Consolas, monospace; color: #F59E0B; font-weight: 700;")
        top_info.addWidget(self.lbl_priority)
        vr.addLayout(top_info)

        self.lbl_priority_reasons = QLabel("")
        self.lbl_priority_reasons.setObjectName("MutedLabel")
        self.lbl_priority_reasons.setWordWrap(True)
        vr.addWidget(self.lbl_priority_reasons)

        imgs_row = QHBoxLayout()
        self.image_editor = ValidationImageEditor()
        imgs_row.addWidget(self.image_editor, 3)

        crop_box = QVBoxLayout()
        crop_box.addWidget(QLabel("Recorte do defeito"))
        self.crop_preview = QLabel("Sem recorte")
        self.crop_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop_preview.setMinimumSize(180, 180)
        self.crop_preview.setStyleSheet("background-color: #05070B; border: 1px solid #1E293B; color: #64748B;")
        crop_box.addWidget(self.crop_preview, 1)
        self.lbl_meta = QLabel("")
        self.lbl_meta.setObjectName("MutedLabel")
        self.lbl_meta.setWordWrap(True)
        crop_box.addWidget(self.lbl_meta)
        imgs_row.addLayout(crop_box, 1)
        vr.addLayout(imgs_row, 1)

        # Decisão Humana
        decision_box = QFrame()
        decision_box.setObjectName("MetricCard")
        vd = QVBoxLayout(decision_box)
        self.lbl_question = QLabel("Essa classificação está correta? (Arraste sobre a foto original se precisar ajustar a caixa)")
        self.lbl_question.setStyleSheet("font-weight: 600; color: #F8FAFC;")
        vd.addWidget(self.lbl_question)

        btn_row = QHBoxLayout()
        self.btn_confirm = QPushButton("SIM, ESTÁ CORRETO")
        self.btn_confirm.setObjectName("PrimaryBtn")
        self.btn_confirm.clicked.connect(self._on_confirm)
        btn_row.addWidget(self.btn_confirm)

        self.btn_unsure = QPushButton("NÃO SEI / PRECISA DE ANÁLISE")
        self.btn_unsure.clicked.connect(self._on_unsure)
        btn_row.addWidget(self.btn_unsure)
        vd.addLayout(btn_row)

        corr_row = QHBoxLayout()
        corr_row.addWidget(QLabel("Se INCORRETO — Qual é a classificação correta?"))
        self.correct_cat_combo = QComboBox()
        for c in CATEGORIES:
            self.correct_cat_combo.addItem(c["name"])
        corr_row.addWidget(self.correct_cat_combo)

        self.btn_correct = QPushButton("NÃO, SALVAR CORREÇÃO")
        self.btn_correct.setObjectName("DangerBtn")
        self.btn_correct.clicked.connect(self._on_correct)
        corr_row.addWidget(self.btn_correct)
        vd.addLayout(corr_row)

        vr.addWidget(decision_box)
        splitter.addWidget(right_panel)
        splitter.setSizes([340, 760])
        layout.addWidget(splitter, 1)

    def focus_event(self, event_id: int) -> None:
        """Abre diretamente os detalhes de um evento específico (ex: ao clicar em um código de ocorrência)."""
        self.filter_status.setCurrentIndex(1)  # Todos
        self.refresh_queue()
        for idx in range(self.queue_list.count()):
            item = self.queue_list.item(idx)
            evt = item.data(Qt.ItemDataRole.UserRole)
            if evt and evt["id"] == event_id:
                self.queue_list.setCurrentRow(idx)
                break

    def refresh_queue(self) -> None:
        status_val = self.filter_status.currentData()
        cat_val = self.filter_cat.currentText()
        max_conf = float(self.filter_max_conf.value())
        date_val = self.filter_date.text().strip() or None

        events = self.db.get_detection_events(
            status=status_val,
            category=cat_val,
            date_from=date_val,
            date_to=date_val,
            max_confidence=max_conf,
            order_by_priority=True,
        )

        pending_total = len(self.db.get_detection_events(status="pending", limit=1000))
        self.lbl_pending_summary.setText(f"{pending_total} pendente(s) de validação")

        self.queue_list.blockSignals(True)
        self.queue_list.clear()
        for evt in events:
            status_map = {
                "pending": "PENDENTE",
                "approved": "VALIDADA",
                "corrected": "CORRIGIDA",
                "rejected": "REJEITADA (NORMAL)",
            }
            st_lbl = status_map.get(evt["validation_status"], evt["validation_status"])
            text = (
                f"[{evt['pause_code']}] {evt['predicted_category']} ({evt['confidence'] * 100:.1f}%) · "
                f"LP {evt['learning_priority']:.0f} ({evt['priority_level']})\n"
                f"{evt['timestamp']} · {st_lbl}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, evt)
            self.queue_list.addItem(item)
        self.queue_list.blockSignals(False)

        if self.queue_list.count() > 0:
            self.queue_list.setCurrentRow(0)
        else:
            self._selected_event = None
            self.lbl_event_header.setText("Nenhuma ocorrência neste filtro")
            self.image_editor.load_event_image("", {})
            self.crop_preview.setPixmap(QPixmap())
            self.crop_preview.setText("Sem recorte")

    def _on_event_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        if not current:
            self._selected_event = None
            return
        evt = current.data(Qt.ItemDataRole.UserRole)
        self._selected_event = evt
        bbox = json.loads(evt.get("bbox_json") or "{}")
        reasons = json.loads(evt.get("priority_reasons_json") or "[]")

        self.lbl_event_header.setText(
            f"DEFEITO IDENTIFICADO: {evt['predicted_category'].upper()} — Código [{evt['pause_code']}]"
        )
        self.lbl_priority.setText(f"LEARNING PRIORITY: {evt['learning_priority']:.1f} ({evt['priority_level']})")
        self.lbl_priority_reasons.setText("Fatores de priorização: " + " · ".join(reasons))
        self.lbl_question.setText(
            f"A IA previu {evt['predicted_category']} com {evt['confidence'] * 100:.1f}% de confiança. Essa classificação está correta?"
        )
        self.btn_confirm.setText(f"SIM, É {evt['predicted_category'].upper()}")

        self.image_editor.load_event_image(evt["original_image_path"], bbox)

        crop_path = evt.get("crop_image_path", "")
        if crop_path and Path(crop_path).exists():
            pm = QPixmap(crop_path).scaled(
                200, 200, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.crop_preview.setPixmap(pm)
            self.crop_preview.setText("")
        else:
            self.crop_preview.setPixmap(QPixmap())
            self.crop_preview.setText("Recorte indisponível")

        self.lbl_meta.setText(
            f"Evento #{evt['id']}\nModelo: {evt['model_version']}\n"
            f"Data: {evt['timestamp']}\nStatus: {evt['validation_status']}\n"
            f"Validada como: {evt.get('validated_category') or '--'}"
        )

    def _on_confirm(self) -> None:
        if not self._selected_event:
            return
        self.learning_mgr.submit_human_feedback(
            event_id=self._selected_event["id"],
            decision="confirmed",
            corrected_bbox_norm=self.image_editor.get_bbox_norm(),
        )
        self.refresh_queue()
        self.feedback_submitted.emit()

    def _on_correct(self) -> None:
        if not self._selected_event:
            return
        chosen = self.correct_cat_combo.currentText()
        if chosen not in CATEGORY_BY_NAME:
            return
        self.learning_mgr.submit_human_feedback(
            event_id=self._selected_event["id"],
            decision="corrected",
            corrected_category=chosen,
            corrected_bbox_norm=self.image_editor.get_bbox_norm(),
        )
        self.refresh_queue()
        self.feedback_submitted.emit()

    def _on_unsure(self) -> None:
        if not self._selected_event:
            return
        self.learning_mgr.submit_human_feedback(
            event_id=self._selected_event["id"],
            decision="unsure",
        )
        QMessageBox.information(
            self,
            "Mantida em revisão",
            "A ocorrência foi mantida em PENDING_REVIEW e NÃO será usada como rótulo confiável de treinamento.",
        )
        self.refresh_queue()
        self.feedback_submitted.emit()
