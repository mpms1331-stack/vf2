"""
LEARNING DATABASE (PySide6) — Biblioteca de aprendizagem contínua organizada
por categoria e painel de estatísticas reais de desempenho humano-IA.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config.constants import CATEGORIES, LEARNING_DB_DIR
from core.database import DatabaseManager


class LearningDatabaseWidget(QWidget):
    """Visualização da LEARNING_DATABASE/ e estatísticas reais de aprendizado supervisionado."""

    open_training_requested = Signal()

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        t_box = QVBoxLayout()
        t = QLabel("Base de Aprendizagem Contínua (LEARNING_DATABASE)")
        t.setObjectName("SectionTitle")
        sub = QLabel(
            f"Diretório físico: {LEARNING_DB_DIR} — Somente amostras validadas/corrigidas pelo operador entram no treinamento."
        )
        sub.setObjectName("MutedLabel")
        t_box.addWidget(t)
        t_box.addWidget(sub)
        header.addLayout(t_box)
        header.addStretch()

        btn_ref = QPushButton("Atualizar")
        btn_ref.clicked.connect(self.refresh_data)
        header.addWidget(btn_ref)

        btn_train = QPushButton("Treinar Nova Geração com Base Validada")
        btn_train.setObjectName("PrimaryBtn")
        btn_train.clicked.connect(self.open_training_requested.emit)
        header.addWidget(btn_train)
        layout.addLayout(header)

        # Estatísticas reais
        kpi_row = QHBoxLayout()
        self.kpi_validated = self._kpi(kpi_row, "Imagens validadas", "0")
        self.kpi_hits = self._kpi(kpi_row, "Acertos da IA", "0")
        self.kpi_fp = self._kpi(kpi_row, "Falsos positivos", "0")
        self.kpi_fn = self._kpi(kpi_row, "Falsos negativos", "0")
        self.kpi_rate = self._kpi(kpi_row, "Taxa de acerto real", "0.0%")
        self.kpi_pending = self._kpi(kpi_row, "Pendentes revisão", "0")
        layout.addLayout(kpi_row)

        # Painel de categorias mais difíceis e distribuição
        mid = QHBoxLayout()
        self.lbl_hardest = QLabel("Categorias com maior dificuldade: --")
        self.lbl_hardest.setObjectName("MutedLabel")
        self.lbl_hardest.setWordWrap(True)
        mid.addWidget(self.lbl_hardest, 1)

        mid.addWidget(QLabel("Filtrar categoria:"))
        self.cat_filter = QComboBox()
        self.cat_filter.addItem("Todas")
        for c in CATEGORIES:
            self.cat_filter.addItem(c["name"])
        self.cat_filter.currentIndexChanged.connect(self.refresh_data)
        mid.addWidget(self.cat_filter)
        layout.addLayout(mid)

        # Tabela de amostras validadas
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Pasta", "Origem", "Previsto pela IA", "Validado (Verdade)", "Confiança", "Decisão", "Modelo"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)

    def _kpi(self, parent_layout: QHBoxLayout, label: str, initial: str) -> QLabel:
        card = QFrame()
        card.setObjectName("MetricCard")
        v = QVBoxLayout(card)
        l = QLabel(label)
        l.setObjectName("MutedLabel")
        val = QLabel(initial)
        val.setObjectName("MetricValueCyan")
        v.addWidget(l)
        v.addWidget(val)
        parent_layout.addWidget(card)
        return val

    def refresh_data(self) -> None:
        stats = self.db.get_learning_statistics()
        self.kpi_validated.setText(str(stats["total_validated"]))
        self.kpi_hits.setText(str(stats["ai_hits"]))
        self.kpi_fp.setText(str(stats["false_positives"]))
        self.kpi_fn.setText(str(stats["false_negatives"]))
        self.kpi_rate.setText(f"{stats['hit_rate'] * 100:.1f}%")
        self.kpi_pending.setText(str(stats["pending_review"]))

        hardest = stats.get("hardest_categories", [])
        if hardest:
            parts = [
                f"{h['category']}: {h['errors']}/{h['total']} erros ({h['error_rate'] * 100:.0f}%)"
                for h in hardest[:5]
            ]
            self.lbl_hardest.setText("Dificuldade por categoria (prevista) — " + "  ·  ".join(parts))
        else:
            self.lbl_hardest.setText("Valide ocorrências na Central de Validação para calcular métricas reais de erro por classe.")

        cat_val = self.cat_filter.currentText()
        samples = self.db.get_learning_samples(validated_category=cat_val)
        self.table.setRowCount(len(samples))
        for idx, s in enumerate(samples):
            vals = [
                f"#{s['id']}",
                s["learning_folder"],
                s["source_type"],
                s["predicted_category"],
                s["validated_category"],
                f"{s['original_confidence'] * 100:.1f}%",
                s["validation_result"],
                s["model_version"] or "--",
            ]
            for col, val in enumerate(vals):
                self.table.setItem(idx, col, QTableWidgetItem(val))
