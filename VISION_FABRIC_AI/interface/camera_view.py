"""
Componente de visualização ao vivo da câmera com suporte a renderização em alta taxa
de quadros e desenho interativo da Região de Interesse (ROI).
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget


class CameraViewWidget(QWidget):
    """Viewport central para exibição de vídeo OpenCV em tempo real e edição opcional de ROI."""

    roi_changed = Signal(float, float, float, float)  # x, y, w, h normalizados (0..1)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._pixmap: Optional[QPixmap] = None
        self._status_message: str = "Câmera desconectada. Clique em 'Conectar Câmera' para iniciar a captura."
        self._image_rect = QRect()

        # Modo opcional para o operador arrastar e definir a ROI diretamente no vídeo
        self._roi_edit_mode = False
        self._drag_start: Optional[QPoint] = None
        self._drag_current: Optional[QPoint] = None

    def set_roi_edit_mode(self, enabled: bool) -> None:
        self._roi_edit_mode = enabled
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self._drag_start = None
        self._drag_current = None
        self.update()

    def update_frame(self, qimage: QImage) -> None:
        self._pixmap = QPixmap.fromImage(qimage)
        self.update()

    def clear_frame(self, message: str = "Sem sinal de vídeo") -> None:
        self._pixmap = None
        self._status_message = message
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#05070B"))

        # Borda técnica discreta do visor
        painter.setPen(QPen(QColor("#1E293B"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._pixmap and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            self._image_rect = QRect(x, y, scaled.width(), scaled.height())
            painter.drawPixmap(self._image_rect, scaled)

            if self._roi_edit_mode and self._drag_start and self._drag_current:
                sel = QRect(self._drag_start, self._drag_current).normalized()
                sel = sel.intersected(self._image_rect)
                painter.setPen(QPen(QColor("#22D3EE"), 2, Qt.PenStyle.DashLine))
                painter.fillRect(sel, QColor(6, 182, 212, 45))
                painter.drawRect(sel)
        else:
            self._image_rect = QRect()
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._status_message,
            )

    def mousePressEvent(self, event) -> None:
        if (
            self._roi_edit_mode
            and event.button() == Qt.MouseButton.LeftButton
            and self._image_rect.contains(event.position().toPoint())
        ):
            self._drag_start = event.position().toPoint()
            self._drag_current = self._drag_start
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._roi_edit_mode and self._drag_start is not None:
            self._drag_current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._roi_edit_mode
            and self._drag_start is not None
            and self._drag_current is not None
            and not self._image_rect.isEmpty()
        ):
            sel = QRect(self._drag_start, self._drag_current).normalized()
            sel = sel.intersected(self._image_rect)
            if sel.width() >= 24 and sel.height() >= 24:
                rx = (sel.left() - self._image_rect.left()) / self._image_rect.width()
                ry = (sel.top() - self._image_rect.top()) / self._image_rect.height()
                rw = sel.width() / self._image_rect.width()
                rh = sel.height() / self._image_rect.height()
                self.roi_changed.emit(
                    max(0.0, min(0.95, rx)),
                    max(0.0, min(0.95, ry)),
                    max(0.05, min(1.0 - rx, rw)),
                    max(0.05, min(1.0 - ry, rh)),
                )
            self._drag_start = None
            self._drag_current = None
            self.set_roi_edit_mode(False)
            self.update()
