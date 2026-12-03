"""
MODEL GENERATIONS (PySide6) — Gerenciador de gerações (VISION AI GEN 001, GEN 002...),
comparação lado a lado, guarda de regressão, aprovação manual para produção e rollback.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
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

from core.database import DatabaseManager
from core.model_generations import ModelGenerationsManager


class ModelGenerationsWidget(QWidget):
    """Controle MLOps local de gerações treinadas com comparação, promoção e reversão."""

    production_model_changed = Signal(str)  # weights_path

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self.gen_mgr = ModelGenerationsManager(db)
        self._build_ui()
        self.refresh_generations()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        t_box = QVBoxLayout()
        t = QLabel("Gerenciador de Gerações da IA (MODEL GENERATIONS)")
        t.setObjectName("SectionTitle")
        sub = QLabel(
            "Novas gerações nunca substituem automaticamente o modelo em operação. Compare métricas em teste independente antes de promover."
        )
        sub.setObjectName("MutedLabel")
        t_box.addWidget(t)
        t_box.addWidget(sub)
        header.addLayout(t_box)
        header.addStretch()

        btn_ref = QPushButton("Atualizar")
        btn_ref.clicked.connect(self.refresh_generations)
        header.addWidget(btn_ref)

        btn_promote = QPushButton("Aprovar e Promover para Produção")
        btn_promote.setObjectName("PrimaryBtn")
        btn_promote.clicked.connect(self._on_promote)
        header.addWidget(btn_promote)

        btn_rollback = QPushButton("Reverter para Geração Selecionada")
        btn_rollback.clicked.connect(self._on_rollback)
        header.addWidget(btn_rollback)
        layout.addLayout(header)

        # Tabela principal de gerações
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            ["Geração", "Origem", "Data", "Imagens", "Épocas", "Precision", "Recall", "mAP50", "Status"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 2)

        # Painel de comparação entre duas gerações
        comp_panel = QFrame()
        comp_panel.setObjectName("Panel")
        vc = QVBoxLayout(comp_panel)

        comp_bar = QHBoxLayout()
        comp_bar.addWidget(QLabel("Comparar Geração A:"))
        self.combo_a = QComboBox()
        comp_bar.addWidget(self.combo_a)
        comp_bar.addWidget(QLabel("vs Geração B:"))
        self.combo_b = QComboBox()
        comp_bar.addWidget(self.combo_b)
        btn_comp = QPushButton("Comparar Gerações")
        btn_comp.clicked.connect(self._on_compare)
        comp_bar.addWidget(btn_comp)
        comp_bar.addStretch()
        vc.addLayout(comp_bar)

        self.lbl_comparison = QLabel("Selecione duas gerações para comparar Precisão, Recall, mAP e desempenho por classe.")
        self.lbl_comparison.setWordWrap(True)
        self.lbl_comparison.setStyleSheet("font-family: Consolas, monospace; color: #E2E8F0;")
        vc.addWidget(self.lbl_comparison)
        layout.addWidget(comp_panel, 1)

    def refresh_generations(self) -> None:
        gens = self.db.get_model_generations()
        self.table.setRowCount(len(gens))
        self.combo_a.clear()
        self.combo_b.clear()

        status_labels = {
            "production": "PRODUÇÃO (ATIVA)",
            "evaluated": "Avaliada (Pronta p/ aprovação)",
            "regression_blocked": "REGRESSÃO BLOQUEADA",
            "candidate": "Candidata",
            "archived": "Arquivada (Reversível)",
        }

        for idx, g in enumerate(gens):
            m = g.get("test_metrics") or g.get("val_metrics") or {}
            prec = f"{float(m['precision']):.3f}" if m.get("precision") is not None else "--"
            rec = f"{float(m['recall']):.3f}" if m.get("recall") is not None else "--"
            m50 = f"{float(m['map50']):.3f}" if m.get("map50") is not None else "--"
            vals = [
                g["generation_name"],
                g["parent_model"],
                g["training_date"],
                str(g["total_images"]),
                str(g["epochs"]),
                prec,
                rec,
                m50,
                status_labels.get(g["status"], g["status"]),
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, g)
                self.table.setItem(idx, col, item)
            self.combo_a.addItem(g["generation_name"], g["id"])
            self.combo_b.addItem(g["generation_name"], g["id"])

        if len(gens) >= 2:
            self.combo_a.setCurrentIndex(1)
            self.combo_b.setCurrentIndex(0)

    def _selected_generation(self):
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_promote(self) -> None:
        gen = self._selected_generation()
        if not gen:
            QMessageBox.information(self, "Selecione uma geração", "Escolha uma geração na tabela.")
            return
        ok, msg, promoted = self.gen_mgr.promote_to_production(gen["id"])
        self.refresh_generations()
        if ok and promoted:
            self.production_model_changed.emit(promoted["weights_path"])
            QMessageBox.information(self, "Promoção aprovada", msg)
        else:
            QMessageBox.warning(self, "Promoção bloqueada", msg)

    def _on_rollback(self) -> None:
        gen = self._selected_generation()
        if not gen:
            QMessageBox.information(self, "Selecione uma geração", "Escolha a geração para reversão.")
            return
        ok, msg, restored = self.gen_mgr.rollback_to_generation(gen["id"])
        self.refresh_generations()
        if ok and restored:
            self.production_model_changed.emit(restored["weights_path"])
            QMessageBox.information(self, "Reversão concluída", msg)
        else:
            QMessageBox.warning(self, "Falha na reversão", msg)

    def _on_compare(self) -> None:
        id_a = self.combo_a.currentData()
        id_b = self.combo_b.currentData()
        if id_a is None or id_b is None:
            return
        comp = self.gen_mgr.compare_generations(int(id_a), int(id_b))
        a = comp["gen_a"]
        b = comp["gen_b"]
        d = comp["deltas"]
        lines = [
            f"{a['name']}  vs  {b['name']}",
            f"Precision: {a['precision']:.3f} → {b['precision']:.3f} ({d['precision']:+.4f})   |   "
            f"Recall: {a['recall']:.3f} → {b['recall']:.3f} ({d['recall']:+.4f})",
            f"mAP50:     {a['map50']:.3f} → {b['map50']:.3f} ({d['map50']:+.4f})   |   "
            f"mAP50-95: {a['map50_95']:.3f} → {b['map50_95']:.3f} ({d['map50_95']:+.4f})",
            f"Falsos Positivos: {a['false_positives']} → {b['false_positives']}   |   "
            f"Falsos Negativos: {a['false_negatives']} → {b['false_negatives']}",
        ]
        if comp["per_class_comparison"]:
            cls_txt = "  ·  ".join(
                f"{c['category']}: {c['score_a']:.2f}→{c['score_b']:.2f} ({c['delta']:+.2f})"
                for c in comp["per_class_comparison"]
            )
            lines.append("Por categoria: " + cls_txt)
        self.lbl_comparison.setText("\n".join(lines))
