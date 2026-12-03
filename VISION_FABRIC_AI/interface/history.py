"""
Tela de histórico de ocorrências de inspeção, filtros por data/categoria/código
e exportação de relatórios para CSV.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config.constants import CATEGORIES, PAUSE_CODES
from core.database import DatabaseManager


class HistoryWidget(QWidget):
    """Consulta de ocorrências persistidas no SQLite com visualização de evidência, vínculo à Central de Validação e CSV."""

    open_occurrence_details = Signal(int)  # occurrence_id

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._selected_rec = None
        self._build_ui()
        self.refresh_history()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Histórico de Ocorrências e Códigos de Pausa")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        header.addStretch()

        btn_refresh = QPushButton("Atualizar")
        btn_refresh.clicked.connect(self.refresh_history)
        header.addWidget(btn_refresh)

        btn_export = QPushButton("Exportar CSV")
        btn_export.setObjectName("PrimaryBtn")
        btn_export.clicked.connect(self._on_export_csv)
        header.addWidget(btn_export)
        layout.addLayout(header)

        # Barra de filtros
        filter_bar = QHBoxLayout()
        self.use_date_filter = QCheckBox("Filtrar por período:")
        self.use_date_filter.stateChanged.connect(self.refresh_history)
        filter_bar.addWidget(self.use_date_filter)

        self.date_from = QDateEdit()
        self.date_from.setCalendarPopup(True)
        self.date_from.setDate(QDate.currentDate().addDays(-7))
        self.date_from.dateChanged.connect(self.refresh_history)
        filter_bar.addWidget(self.date_from)

        filter_bar.addWidget(QLabel("até"))
        self.date_to = QDateEdit()
        self.date_to.setCalendarPopup(True)
        self.date_to.setDate(QDate.currentDate())
        self.date_to.dateChanged.connect(self.refresh_history)
        filter_bar.addWidget(self.date_to)

        filter_bar.addSpacing(14)
        filter_bar.addWidget(QLabel("Categoria:"))
        self.category_combo = QComboBox()
        self.category_combo.addItem("Todas")
        for cat in CATEGORIES:
            if cat["is_defect"]:
                self.category_combo.addItem(cat["name"])
        self.category_combo.currentIndexChanged.connect(self.refresh_history)
        filter_bar.addWidget(self.category_combo)

        filter_bar.addSpacing(10)
        filter_bar.addWidget(QLabel("Código:"))
        self.code_combo = QComboBox()
        self.code_combo.addItem("Todos")
        for code in sorted(PAUSE_CODES.keys()):
            self.code_combo.addItem(code)
        self.code_combo.currentIndexChanged.connect(self.refresh_history)
        filter_bar.addWidget(self.code_combo)

        filter_bar.addStretch()
        layout.addLayout(filter_bar)

        # Corpo: tabela + pré-visualização da imagem salva da ocorrência
        content = QHBoxLayout()

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Data e Horário", "Código", "Descrição", "Categoria", "Confiança", "Modelo"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.currentCellChanged.connect(self._on_row_selected)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._on_open_in_validation())
        content.addWidget(self.table, 3)

        preview_panel = QFrame()
        preview_panel.setObjectName("Panel")
        preview_panel.setFixedWidth(340)
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.addWidget(QLabel("Imagem da ocorrência (duplo clique abre validação)"))

        self.preview_label = QLabel("Selecione um registro para visualizar a captura.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(240)
        self.preview_label.setStyleSheet("background-color: #05070B; border: 1px solid #1E293B; color: #64748B;")
        preview_layout.addWidget(self.preview_label, 1)

        self.details_label = QLabel("")
        self.details_label.setObjectName("MutedLabel")
        self.details_label.setWordWrap(True)
        preview_layout.addWidget(self.details_label)

        self.btn_open_validation = QPushButton("Abrir na Central de Validação")
        self.btn_open_validation.setObjectName("PrimaryBtn")
        self.btn_open_validation.setEnabled(False)
        self.btn_open_validation.clicked.connect(self._on_open_in_validation)
        preview_layout.addWidget(self.btn_open_validation)

        content.addWidget(preview_panel, 1)
        layout.addLayout(content, 1)

    def _current_filters(self):
        d_from = self.date_from.date().toString("yyyy-MM-dd") if self.use_date_filter.isChecked() else None
        d_to = self.date_to.date().toString("yyyy-MM-dd") if self.use_date_filter.isChecked() else None
        cat = self.category_combo.currentText()
        code = self.code_combo.currentText()
        return d_from, d_to, cat, code

    def refresh_history(self) -> None:
        d_from, d_to, cat, code = self._current_filters()
        rows = self.db.get_occurrences(
            date_from=d_from,
            date_to=d_to,
            category_name=cat,
            pause_code=code,
        )
        self.table.setRowCount(len(rows))
        for idx, rec in enumerate(rows):
            vals = [
                str(rec["id"]),
                rec["timestamp"],
                rec["pause_code"],
                rec["pause_description"],
                rec["category_name"],
                f"{rec['confidence'] * 100:.1f}%",
                rec["model_name"] or "--",
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, rec)
                self.table.setItem(idx, col, item)

        if not rows:
            self._selected_rec = None
            self.btn_open_validation.setEnabled(False)
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("Nenhuma ocorrência registrada para os filtros atuais.")
            self.details_label.setText("")

    def _on_row_selected(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if row < 0:
            return
        item = self.table.item(row, 0)
        if not item:
            return
        rec = item.data(Qt.ItemDataRole.UserRole)
        self._selected_rec = rec
        self.btn_open_validation.setEnabled(True)
        img_path = rec.get("image_path", "")
        if img_path and Path(img_path).exists():
            pm = QPixmap(img_path).scaled(
                310, 240, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.preview_label.setPixmap(pm)
            self.preview_label.setText("")
        else:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("Arquivo de imagem não disponível em disco.")

        self.details_label.setText(
            f"Ocorrência #{rec['id']} · Código {rec['pause_code']}\n"
            f"Categoria: {rec['category_name']} ({rec['confidence'] * 100:.1f}%)\n"
            f"Sinal de pausa: {'Simulado (v0.2.0)' if rec['pause_simulated'] else 'CLP'}"
        )

    def _on_open_in_validation(self) -> None:
        if self._selected_rec and "id" in self._selected_rec:
            self.open_occurrence_details.emit(int(self._selected_rec["id"]))

    def _on_export_csv(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar histórico de ocorrências",
            "historico_vision_fabric_ai.csv",
            "Arquivo CSV (*.csv)",
        )
        if not dest:
            return
        d_from, d_to, cat, code = self._current_filters()
        try:
            count = self.db.export_occurrences_csv(
                Path(dest),
                date_from=d_from,
                date_to=d_to,
                category_name=cat,
                pause_code=code,
            )
            QMessageBox.information(
                self,
                "Exportação concluída",
                f"{count} registro(s) exportado(s) com sucesso para:\n{dest}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro na exportação", str(exc))
