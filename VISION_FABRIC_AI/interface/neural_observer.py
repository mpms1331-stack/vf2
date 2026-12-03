"""
NEURAL OBSERVER (PySide6 — v2.1.0 Visual Upgrade)

Visualização clássica horizontal da rede neural (INPUT → HIDDEN LAYERS → OUTPUT)
conectada às ativações reais extraídas via hooks PyTorch, com neurônios circulares,
conexões finas, sinais luminosos animados, controles de pausa/efeitos visuais,
telemetria industrial completa e modo de treinamento preservado.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.database import DatabaseManager
from core.image_processing import bgr_to_qimage
from core.neural_observer import LayerDescriptor, NeuralObserverSnapshot


OFFICIAL_OUTPUT_CLASSES: List[Tuple[str, str, str, str]] = [
    ("000", "000 — Normal", "Normal", "#10B981"),
    ("001", "001 — Mancha", "Mancha", "#F59E0B"),
    ("002", "002 — Rasgo", "Rasgo", "#EF4444"),
    ("003", "003 — Risco", "Risco", "#38BDF8"),
    ("004", "004 — Furo", "Furo", "#EC4899"),
    ("005", "005 — Deformação", "Deformação", "#A855F7"),
    ("999", "999 — Outros", "Outro defeito", "#FB923C"),
]


class ClassicNeuralNetworkWidget(QWidget):
    """
    Visualização clássica horizontal da rede neural (INPUT → HIDDEN LAYERS → OUTPUT):
    - Neurônios circulares com luminosidade guiada pelas ativações reais de hooks PyTorch.
    - Conexões finas e sinais luminosos suaves percorrendo as camadas durante a inferência.
    - Todas as 7 classes oficiais na camada de saída (000..999) destacando a predição efetiva.
    - Honestidade técnica explícita: canais convolucionais YOLO agrupados em estágios representativos.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(310)
        self._layers: List[LayerDescriptor] = []
        self._selected: str = ""
        self._stage_activations: Dict[str, List[float]] = {}
        self._class_probs: Dict[str, float] = {}
        self._winning_class: str = "Normal"
        self._has_real_snapshot: bool = False

        self._animation_paused: bool = False
        self._visual_effects: bool = True
        self._wave_start: float = time.perf_counter()
        self._wave_progress: float = 0.85

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS suave e leve para CPU
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def set_animation_paused(self, paused: bool) -> None:
        self._animation_paused = bool(paused)
        self.update()

    def set_visual_effects(self, enabled: bool) -> None:
        self._visual_effects = bool(enabled)
        self.update()

    def set_architecture(self, layers: List[LayerDescriptor], selected_layer: str) -> None:
        self._layers = layers
        self._selected = selected_layer
        self.update()

    def update_from_snapshot(self, snap: NeuralObserverSnapshot) -> None:
        self._layers = list(snap.architecture_layers)
        self._selected = snap.selected_layer_name
        self._stage_activations = dict(snap.stage_activations)
        self._class_probs = dict(snap.class_probabilities)
        self._has_real_snapshot = True
        self._wave_start = time.perf_counter()

        if snap.detections:
            best = max(snap.detections, key=lambda d: float(d.get("confidence", 0.0)))
            self._winning_class = str(best.get("category_name", "Normal"))
        elif snap.class_probabilities:
            self._winning_class = max(snap.class_probabilities.items(), key=lambda kv: kv[1])[0]
        else:
            self._winning_class = "Normal"
        self.update()

    def _on_tick(self) -> None:
        if self._animation_paused or not self._visual_effects:
            return
        if not self._has_real_snapshot:
            return
        cycle = 1.65
        elapsed = time.perf_counter() - self._wave_start
        self._wave_progress = (elapsed % cycle) / cycle
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = self.width()
        h = self.height()

        # Fundo obsidian industrial + grade fina
        painter.fillRect(self.rect(), QColor("#05080F"))
        painter.setPen(QPen(QColor(23, 34, 53, 95), 1))
        for gx in range(32, w, 32):
            painter.drawLine(gx, 0, gx, h)
        for gy in range(32, h, 32):
            painter.drawLine(0, gy, w, gy)

        painter.setPen(QPen(QColor("#172235"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        pad_left = max(62.0, w * 0.09)
        pad_right = max(145.0, w * 0.22)
        usable_w = max(180.0, w - pad_left - pad_right)
        col_xs = [
            pad_left,
            pad_left + usable_w * 0.34,
            pad_left + usable_w * 0.68,
            pad_left + usable_w,
        ]
        top_y = 46.0
        bottom_y = h - 34.0
        usable_h = max(120.0, bottom_y - top_y)

        def col_ys(count: int) -> List[float]:
            if count <= 1:
                return [top_y + usable_h / 2.0]
            step = usable_h / (count - 1)
            return [top_y + i * step for i in range(count)]

        in_acts = self._stage_activations.get("Input", [0.18] * 6)
        bb_acts = self._stage_activations.get("Backbone", [0.16] * 8)
        nk_acts = self._stage_activations.get("Neck", [0.16] * 10)

        input_labels = ["R μ", "G μ", "B μ", "R σ", "G σ", "B σ"]
        in_nodes = [
            (col_xs[0], y, max(0.12, min(1.0, in_acts[i] if i < len(in_acts) else 0.16)), input_labels[i], QColor("#38BDF8"), False)
            for i, y in enumerate(col_ys(6))
        ]
        bb_nodes = [
            (col_xs[1], y, max(0.12, min(1.0, bb_acts[i] if i < len(bb_acts) else 0.16)), f"B{i+1:02d}", QColor("#22D3EE"), False)
            for i, y in enumerate(col_ys(8))
        ]
        nk_nodes = [
            (col_xs[2], y, max(0.12, min(1.0, nk_acts[i] if i < len(nk_acts) else 0.16)), f"N{i+1:02d}", QColor("#06B6D4"), False)
            for i, y in enumerate(col_ys(10))
        ]
        out_nodes = []
        for (code, label, sys_name, hex_c), y in zip(OFFICIAL_OUTPUT_CLASSES, col_ys(len(OFFICIAL_OUTPUT_CLASSES))):
            prob = float(self._class_probs.get(sys_name, 0.0))
            is_winner = self._has_real_snapshot and sys_name == self._winning_class
            act = max(0.10, min(1.0, prob)) if self._has_real_snapshot else 0.14
            out_nodes.append((col_xs[3], y, act, label, QColor(hex_c), is_winner))

        columns = [
            ("ENTRADA", "RGB / ROI", in_nodes),
            ("BACKBONE", "Convoluções YOLO", bb_nodes),
            ("NECK / HEAD", "Extração Semântica", nk_nodes),
            ("SAÍDA", "7 Classes Oficiais", out_nodes),
        ]

        active_stage = int(min(3, self._wave_progress * 4)) if (self._visual_effects and self._has_real_snapshot) else -1

        # Cabeçalhos das colunas e destaque do estágio ativo
        font_hdr = QFont("Consolas", 8, QFont.Weight.Bold)
        font_sub = QFont("Segoe UI", 8)
        for idx, (title, sub, _nodes) in enumerate(columns):
            cx = col_xs[idx]
            if active_stage == idx and self._visual_effects:
                rx = int(cx - 28 if idx < 3 else cx - 18)
                rw = 56 if idx < 3 else 148
                painter.fillRect(rx, 10, rw, h - 24, QColor(6, 182, 212, 16))
                painter.setPen(QPen(QColor(34, 211, 238, 90), 1))
                painter.drawRoundedRect(rx, 10, rw, h - 24, 6, 6)

            painter.setFont(font_hdr)
            painter.setPen(QColor("#22D3EE") if active_stage == idx else QColor("#94A3B8"))
            tx = int(cx - 34 if idx < 3 else cx - 10)
            painter.drawText(tx, 22, title)
            painter.setFont(font_sub)
            painter.setPen(QColor("#64748B"))
            painter.drawText(tx, 34, sub)

        # 1. Conexões finas e pulsos luminosos entre estágios adjacentes
        stage_pairs = [(in_nodes, bb_nodes, 0), (bb_nodes, nk_nodes, 1), (nk_nodes, out_nodes, 2)]
        for src_list, dst_list, s_idx in stage_pairs:
            stage_start = s_idx / 3.0
            local_t = (self._wave_progress - stage_start) * 3.0
            for si, (x1, y1, a1, _, _, _) in enumerate(src_list):
                for di, (x2, y2, a2, _, c2, is_w) in enumerate(dst_list):
                    strength = (a1 + a2) * 0.5
                    is_primary = (is_w and strength > 0.35) or (s_idx < 2 and strength > 0.55)
                    line_color = QColor(c2 if is_w else QColor("#38BDF8"))
                    alpha = int(18 + strength * (115 if is_primary else 50))
                    line_color.setAlpha(min(210, alpha))
                    painter.setPen(QPen(line_color, 1.3 if is_primary else 0.7))
                    painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

                    # Pulso luminoso percorrendo conexões ativas
                    if (
                        self._visual_effects
                        and self._has_real_snapshot
                        and 0.0 <= local_t <= 1.0
                        and (is_primary or (si + di) % 5 == 0)
                    ):
                        px = x1 + (x2 - x1) * local_t
                        py = y1 + (y2 - y1) * local_t
                        tail_t = max(0.0, local_t - 0.14)
                        tx = x1 + (x2 - x1) * tail_t
                        ty = y1 + (y2 - y1) * tail_t

                        grad = QLinearGradient(QPointF(tx, ty), QPointF(px, py))
                        c_start = QColor(line_color)
                        c_start.setAlpha(0)
                        c_end = QColor(line_color)
                        c_end.setAlpha(235 if is_primary else 130)
                        grad.setColorAt(0.0, c_start)
                        grad.setColorAt(1.0, c_end)
                        painter.setPen(QPen(QBrush(grad), 2.2 if is_primary else 1.3))
                        painter.drawLine(QPointF(tx, ty), QPointF(px, py))

                        glow_r = 7.5 if is_primary else 4.5
                        rad = QRadialGradient(QPointF(px, py), glow_r)
                        rad.setColorAt(0.0, QColor(255, 255, 255, 240))
                        rad.setColorAt(0.4, c_end)
                        rad.setColorAt(1.0, c_start)
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QBrush(rad))
                        painter.drawEllipse(QPointF(px, py), glow_r, glow_r)

        # 2. Neurônios circulares luminosos
        font_node = QFont("Consolas", 8)
        font_winner = QFont("Consolas", 9, QFont.Weight.Bold)
        for col_idx, (_title, _sub, nodes) in enumerate(columns):
            for x, y, act, label, color, is_winner in nodes:
                r = 10.5 if is_winner else 8.5
                if self._visual_effects and (act > 0.25 or is_winner):
                    halo_r = r * (2.5 if is_winner else 1.8)
                    halo = QRadialGradient(QPointF(x, y), halo_r)
                    hc = QColor(color)
                    hc.setAlpha(135 if is_winner else int(act * 95))
                    hc0 = QColor(color)
                    hc0.setAlpha(0)
                    halo.setColorAt(0.0, hc)
                    halo.setColorAt(1.0, hc0)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QBrush(halo))
                    painter.drawEllipse(QPointF(x, y), halo_r, halo_r)

                # Corpo e preenchimento proporcional à ativação real
                painter.setBrush(QBrush(QColor("#070C16")))
                border_c = QColor("#F8FAFC") if is_winner else QColor(color)
                if not is_winner:
                    border_c.setAlpha(int(95 + act * 160))
                painter.setPen(QPen(border_c, 1.8 if is_winner else 1.2))
                painter.drawEllipse(QPointF(x, y), r, r)

                inner_c = QColor(color)
                inner_c.setAlpha(int(35 + act * 210))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(inner_c))
                painter.drawEllipse(QPointF(x, y), r - 2.0, r - 2.0)

                if col_idx == 0:
                    painter.setFont(font_node)
                    painter.setPen(QColor("#CBD5E1"))
                    painter.drawText(int(x - r - 40), int(y + 4), label)
                elif col_idx == 3:
                    painter.setFont(font_winner if is_winner else font_node)
                    painter.setPen(QColor("#F8FAFC") if is_winner else QColor("#94A3B8"))
                    painter.drawText(int(x + r + 10), int(y + 4), label)

        # Rodapé técnico honesto
        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor("#64748B"))
        if self._has_real_snapshot:
            footer = (
                f"Ativações reais via hooks PyTorch ({len(self._layers)} módulos YOLO) · "
                "Canais agrupados por estágio para leitura visual"
            )
        else:
            footer = "Modo Standby: topologia ilustrativa até iniciar a inspeção com modelo YOLO treinado"
        painter.drawText(14, h - 10, footer)


class MetricEvolutionChart(QWidget):
    """Gráfico vetorial real de evolução de Loss e mAP50 ao longo das épocas de um TrainingRun."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self._metrics: List[Dict] = []

    def set_metrics(self, rows: List[Dict]) -> None:
        self._metrics = rows
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#05080F"))
        painter.setPen(QPen(QColor("#172235"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if len(self._metrics) < 2:
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Execute um treinamento real para visualizar as curvas de Perda e mAP50.",
            )
            return

        pad_l, pad_r, pad_t, pad_b = 44, 20, 24, 26
        w = max(50, self.width() - pad_l - pad_r)
        h = max(50, self.height() - pad_t - pad_b)

        painter.setPen(QPen(QColor("#1E2E46"), 1))
        painter.drawLine(pad_l, pad_t + h, pad_l + w, pad_t + h)
        painter.drawLine(pad_l, pad_t, pad_l, pad_t + h)

        losses = [float(r["train_loss"]) for r in self._metrics if r.get("train_loss") is not None]
        maps = [float(r["map50"]) for r in self._metrics if r.get("map50") is not None]

        if len(losses) >= 2:
            max_l = max(losses) or 1.0
            min_l = min(losses)
            span = max(1e-5, max_l - min_l)
            painter.setPen(QPen(QColor("#22D3EE"), 2))
            for i in range(1, len(losses)):
                x1 = pad_l + int((i - 1) / (len(losses) - 1) * w)
                y1 = pad_t + h - int((losses[i - 1] - min_l) / span * h)
                x2 = pad_l + int(i / (len(losses) - 1) * w)
                y2 = pad_t + h - int((losses[i] - min_l) / span * h)
                painter.drawLine(x1, y1, x2, y2)

        if len(maps) >= 2:
            painter.setPen(QPen(QColor("#10B981"), 2))
            for i in range(1, len(maps)):
                x1 = pad_l + int((i - 1) / (len(maps) - 1) * w)
                y1 = pad_t + h - int(max(0.0, min(1.0, maps[i - 1])) * h)
                x2 = pad_l + int(i / (len(maps) - 1) * w)
                y2 = pad_t + h - int(max(0.0, min(1.0, maps[i])) * h)
                painter.drawLine(x1, y1, x2, y2)

        painter.setPen(QColor("#22D3EE"))
        painter.drawText(pad_l + 6, 16, "— Train Loss")
        painter.setPen(QColor("#10B981"))
        painter.drawText(pad_l + 100, 16, "— mAP50 (0..1)")


class NeuralObserverWidget(QWidget):
    """Tela completa do NEURAL OBSERVER v2.1.0 com rede neural clássica animada, telemetria completa e modo de treinamento."""

    observer_toggled = Signal(bool)
    sampling_changed = Signal(int)
    layer_selected = Signal(str)

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._anim_paused = False
        self._effects_on = True
        self._build_ui()
        self.refresh_training_history()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Cabeçalho + controles de animação, efeitos visuais e hooks
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("NEURAL OBSERVER — Visualização da Rede Neural (v2.1.0)")
        title.setObjectName("SectionTitle")
        sub = QLabel(
            "Fluxo horizontal INPUT → HIDDEN LAYERS → OUTPUT conectado às ativações reais dos hooks PyTorch."
        )
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        header.addLayout(title_box)
        header.addStretch()

        self.btn_pause_anim = QPushButton("Pausar Animação")
        self.btn_pause_anim.clicked.connect(self._toggle_pause_animation)
        header.addWidget(self.btn_pause_anim)

        self.btn_effects = QPushButton("Efeitos Visuais: Ativos")
        self.btn_effects.clicked.connect(self._toggle_visual_effects)
        header.addWidget(self.btn_effects)

        self.cb_enable = QCheckBox("Capturar ativações (Hooks)")
        self.cb_enable.stateChanged.connect(
            lambda _s: self.observer_toggled.emit(self.cb_enable.isChecked())
        )
        header.addWidget(self.cb_enable)

        header.addWidget(QLabel("1/N:"))
        self.spin_sample = QSpinBox()
        self.spin_sample.setRange(1, 30)
        self.spin_sample.setValue(5)
        self.spin_sample.valueChanged.connect(lambda v: self.sampling_changed.emit(int(v)))
        header.addWidget(self.spin_sample)
        layout.addLayout(header)

        # Faixa de Telemetria Industrial Completa (9 indicadores reais)
        telem_row = QHBoxLayout()
        telem_row.setSpacing(8)
        self.lbl_fps = self._metric_box(telem_row, "FPS", "0.0")
        self.lbl_inf_ms = self._metric_box(telem_row, "Inferência", "0.0 ms")
        self.lbl_pre_ms = self._metric_box(telem_row, "Pré-proc.", "0.0 ms")
        self.lbl_tot_ms = self._metric_box(telem_row, "Latência Total", "0.0 ms")
        self.lbl_cpu = self._metric_box(telem_row, "Uso CPU", "-- %")
        self.lbl_mem = self._metric_box(telem_row, "Memória RAM", "-- MB")
        self.lbl_gpu = self._metric_box(telem_row, "GPU", "CPU")
        self.lbl_count = self._metric_box(telem_row, "Processadas", "0")
        self.lbl_state = self._metric_box(telem_row, "Estado da Rede", "EM ESPERA")
        layout.addLayout(telem_row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_live_tab(), "Rede Neural Ao Vivo (Input · Hidden · Output)")
        self.tabs.addTab(self._build_training_mode_tab(), "Modo de Treinamento e Métricas")
        layout.addWidget(self.tabs, 1)

    def _toggle_pause_animation(self) -> None:
        self._anim_paused = not self._anim_paused
        self.net_widget.set_animation_paused(self._anim_paused)
        self.btn_pause_anim.setText("Retomar Animação" if self._anim_paused else "Pausar Animação")

    def _toggle_visual_effects(self) -> None:
        self._effects_on = not self._effects_on
        self.net_widget.set_visual_effects(self._effects_on)
        self.btn_effects.setText(
            "Efeitos Visuais: Ativos" if self._effects_on else "Efeitos Visuais: Ocultos"
        )

    def _metric_box(self, parent_layout: QHBoxLayout, label: str, initial: str) -> QLabel:
        frame = QFrame()
        frame.setObjectName("MetricCard")
        v = QVBoxLayout(frame)
        v.setContentsMargins(10, 6, 10, 6)
        l = QLabel(label)
        l.setObjectName("MutedLabel")
        val = QLabel(initial)
        val.setStyleSheet("font-family: Consolas, monospace; font-size: 13px; font-weight: 700; color: #22D3EE;")
        v.addWidget(l)
        v.addWidget(val)
        parent_layout.addWidget(frame)
        return val

    def _build_live_tab(self) -> QWidget:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        # PALCO PRINCIPAL: Entrada | Rede Neural Clássica | Camada de Saída
        stage_row = QHBoxLayout()
        stage_row.setSpacing(10)

        # Camada de Entrada
        in_panel = QFrame()
        in_panel.setObjectName("Panel")
        in_panel.setFixedWidth(250)
        vi = QVBoxLayout(in_panel)
        vi.setSpacing(6)
        lbl_in = QLabel("Camada de Entrada (INPUT)")
        lbl_in.setObjectName("SectionTitle")
        vi.addWidget(lbl_in)
        self.img_orig = self._image_slot(vi, "Imagem da Câmera")
        self.img_preproc = self._image_slot(vi, "Após Pré-processamento")
        self.lbl_input_meta = QLabel("Resolução: --\nCanais: RGB (3 canais)\nEstado: Em espera")
        self.lbl_input_meta.setObjectName("MutedLabel")
        self.lbl_input_meta.setWordWrap(True)
        vi.addWidget(self.lbl_input_meta)
        stage_row.addWidget(in_panel)

        # Centro: Rede Neural Clássica Horizontal
        self.net_widget = ClassicNeuralNetworkWidget()
        stage_row.addWidget(self.net_widget, 1)

        # Camada de Saída + Confiança separada
        out_panel = QFrame()
        out_panel.setObjectName("Panel")
        out_panel.setFixedWidth(270)
        vo = QVBoxLayout(out_panel)
        vo.setSpacing(6)
        lbl_out = QLabel("Camada de Saída (OUTPUT)")
        lbl_out.setObjectName("SectionTitle")
        vo.addWidget(lbl_out)

        self.lbl_predicted_cls = QLabel("Classificação: Aguardando")
        self.lbl_predicted_cls.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 13px; font-weight: 700; color: #22D3EE;"
        )
        vo.addWidget(self.lbl_predicted_cls)

        self.lbl_det_conf = QLabel("Confiança da detecção: --")
        self.lbl_det_conf.setStyleSheet("font-family: Consolas, monospace; font-size: 12px; color: #E2E8F0;")
        vo.addWidget(self.lbl_det_conf)

        self.probs_table = QTableWidget(len(OFFICIAL_OUTPUT_CLASSES), 2)
        self.probs_table.setHorizontalHeaderLabels(["Classe Oficial", "Prob."])
        self.probs_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.probs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for idx, (_code, label, _sys, _c) in enumerate(OFFICIAL_OUTPUT_CLASSES):
            self.probs_table.setItem(idx, 0, QTableWidgetItem(label))
            self.probs_table.setItem(idx, 1, QTableWidgetItem("--"))
        vo.addWidget(self.probs_table, 1)
        stage_row.addWidget(out_panel)

        v.addLayout(stage_row, 3)

        # PAINEL INFERIOR: Camadas Intermediárias (Feature Maps) + Detecção / Mapa Espacial
        lower = QHBoxLayout()
        lower.setSpacing(10)

        panel_b = QFrame()
        panel_b.setObjectName("Panel")
        vb = QVBoxLayout(panel_b)
        b_hdr = QHBoxLayout()
        b_title = QLabel("Camadas Intermediárias — Operações e Feature Maps Reais")
        b_title.setObjectName("SectionTitle")
        b_hdr.addWidget(b_title)
        b_hdr.addStretch()
        b_hdr.addWidget(QLabel("Camada:"))
        self.layer_combo = QComboBox()
        self.layer_combo.currentTextChanged.connect(
            lambda name: self.layer_selected.emit(name) if name else None
        )
        b_hdr.addWidget(self.layer_combo)
        vb.addLayout(b_hdr)

        self.lbl_fmap_info = QLabel("Nome: --  ·  Operação: --  ·  Intensidade média: --")
        self.lbl_fmap_info.setObjectName("MutedLabel")
        vb.addWidget(self.lbl_fmap_info)

        self.img_fmaps = QLabel("Ative 'Capturar ativações (Hooks)' durante a inspeção para visualizar feature maps reais.")
        self.img_fmaps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_fmaps.setMinimumHeight(150)
        self.img_fmaps.setStyleSheet("background-color: #05080F; border: 1px solid #172235; color: #64748B;")
        vb.addWidget(self.img_fmaps, 1)
        lower.addWidget(panel_b, 3)

        panel_c = QFrame()
        panel_c.setObjectName("Panel")
        vc = QVBoxLayout(panel_c)
        c_title = QLabel("Detecção Espacial e Mapa de Ativação")
        c_title.setObjectName("SectionTitle")
        vc.addWidget(c_title)

        c_imgs = QHBoxLayout()
        self.img_det_overlay = self._image_slot_h(c_imgs, "Detecções e ROI")
        self.img_heatmap = self._image_slot_h(c_imgs, "Mapa de Ativação")
        vc.addLayout(c_imgs, 1)
        lower.addWidget(panel_c, 2)

        v.addLayout(lower, 2)
        return tab

    def _build_training_mode_tab(self) -> QWidget:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        live_bar = QHBoxLayout()
        self.lbl_live_epoch = QLabel("Treinamento em andamento: Inativo")
        self.lbl_live_epoch.setObjectName("SectionTitle")
        live_bar.addWidget(self.lbl_live_epoch)
        live_bar.addStretch()
        btn_refresh = QPushButton("Atualizar Histórico")
        btn_refresh.clicked.connect(self.refresh_training_history)
        live_bar.addWidget(btn_refresh)
        v.addLayout(live_bar)

        self.live_progress = QProgressBar()
        self.live_progress.setValue(0)
        v.addWidget(self.live_progress)

        self.lbl_live_metrics = QLabel(
            "Train Loss: --  |  Val Loss: --  |  Precision: --  |  Recall: --  |  mAP50: --  |  mAP50-95: --"
        )
        self.lbl_live_metrics.setStyleSheet("font-family: Consolas, monospace; color: #22D3EE;")
        v.addWidget(self.lbl_live_metrics)

        self.chart = MetricEvolutionChart()
        v.addWidget(self.chart)

        v.addWidget(QLabel("Histórico de Treinamentos (clique em uma execução para inspecionar as curvas):"))
        self.runs_table = QTableWidget(0, 8)
        self.runs_table.setHorizontalHeaderLabels(
            ["Run", "Geração", "Modelo Base", "Épocas", "Treino/Val/Teste", "Início", "Status", "Resumo"]
        )
        self.runs_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.runs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.runs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.runs_table.currentCellChanged.connect(self._on_run_selected)
        v.addWidget(self.runs_table, 1)
        return tab

    def _image_slot(self, parent_layout: QVBoxLayout, caption: str) -> QLabel:
        lbl_cap = QLabel(caption)
        lbl_cap.setObjectName("MutedLabel")
        img_lbl = QLabel("Sem quadro")
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setMinimumHeight(96)
        img_lbl.setMaximumHeight(118)
        img_lbl.setStyleSheet("background-color: #05080F; border: 1px solid #172235; color: #64748B;")
        parent_layout.addWidget(lbl_cap)
        parent_layout.addWidget(img_lbl)
        return img_lbl

    def _image_slot_h(self, parent_layout: QHBoxLayout, caption: str) -> QLabel:
        box = QVBoxLayout()
        lbl_cap = QLabel(caption)
        lbl_cap.setObjectName("MutedLabel")
        img_lbl = QLabel("Sem quadro")
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setMinimumSize(150, 120)
        img_lbl.setStyleSheet("background-color: #05080F; border: 1px solid #172235; color: #64748B;")
        box.addWidget(lbl_cap)
        box.addWidget(img_lbl, 1)
        parent_layout.addLayout(box)
        return img_lbl

    @staticmethod
    def _set_bgr(label: QLabel, bgr) -> None:
        if bgr is None:
            return
        pm = QPixmap.fromImage(bgr_to_qimage(bgr)).scaled(
            max(150, label.width() - 4),
            max(92, label.height() - 4),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        label.setPixmap(pm)

    def sync_config(self, enabled: bool, sample_every: int, layers: List[LayerDescriptor], selected_layer: str) -> None:
        self.cb_enable.blockSignals(True)
        self.cb_enable.setChecked(enabled)
        self.cb_enable.blockSignals(False)

        self.spin_sample.blockSignals(True)
        self.spin_sample.setValue(max(1, sample_every))
        self.spin_sample.blockSignals(False)

        self.update_layers(layers, selected_layer)

    def update_layers(self, layers: List[LayerDescriptor], selected_layer: str) -> None:
        self.net_widget.set_architecture(layers, selected_layer)
        conv_layers = [l.name for l in layers if l.has_conv]
        current_items = [self.layer_combo.itemText(i) for i in range(self.layer_combo.count())]
        if conv_layers != current_items:
            self.layer_combo.blockSignals(True)
            self.layer_combo.clear()
            for name in conv_layers:
                self.layer_combo.addItem(name)
            if selected_layer in conv_layers:
                self.layer_combo.setCurrentText(selected_layer)
            self.layer_combo.blockSignals(False)

    def update_snapshot(self, snap: NeuralObserverSnapshot) -> None:
        self.lbl_fps.setText(f"{snap.fps:.1f}")
        self.lbl_inf_ms.setText(f"{snap.inference_ms:.1f} ms")
        self.lbl_pre_ms.setText(f"{snap.preprocess_ms:.1f} ms")
        self.lbl_tot_ms.setText(f"{snap.total_ms:.1f} ms")
        self.lbl_cpu.setText(f"{snap.cpu_percent:.1f} %" if snap.cpu_percent is not None else "N/D")
        self.lbl_mem.setText(f"{snap.memory_mb:.1f} MB")
        self.lbl_gpu.setText(
            f"{snap.gpu_memory_mb:.1f} MB" if snap.gpu_memory_mb is not None else "CPU"
        )
        self.lbl_count.setText(str(snap.frames_processed))
        self.lbl_state.setText(snap.neural_state)

        self._set_bgr(self.img_orig, snap.original_bgr)
        self._set_bgr(self.img_preproc, snap.preprocessed_bgr)
        self.lbl_input_meta.setText(
            f"Resolução: {snap.input_resolution}\nCanais: {snap.input_channels}\nEstado: {snap.neural_state}"
        )

        self._set_bgr(self.img_det_overlay, snap.detection_overlay_bgr)
        if snap.activation_heatmap_bgr is not None:
            self._set_bgr(self.img_heatmap, snap.activation_heatmap_bgr)

        self.net_widget.update_from_snapshot(snap)
        self.update_layers(snap.architecture_layers, snap.selected_layer_name)

        sel_desc = next((l for l in snap.architecture_layers if l.name == snap.selected_layer_name), None)
        op_txt = sel_desc.module_type if sel_desc else "--"
        shape_txt = " × ".join(str(x) for x in snap.feature_map_shape) if snap.feature_map_shape else "--"
        self.lbl_fmap_info.setText(
            f"Nome: {snap.selected_layer_name or '--'}  ·  Operação: {op_txt}  ·  "
            f"Tensor: ({shape_txt})  ·  Intensidade média: {snap.layer_mean_activation:.4f}"
        )
        if snap.feature_map_grid_bgr is not None:
            self._set_bgr(self.img_fmaps, snap.feature_map_grid_bgr)

        # Camada de saída e confiança da detecção separada das ativações internas
        if snap.detections:
            best = max(snap.detections, key=lambda d: float(d.get("confidence", 0.0)))
            best_name = str(best.get("category_name", "Outro defeito"))
            best_conf = float(best.get("confidence", 0.0))
            matched_lbl = next(
                (lbl for _c, lbl, sys_n, _col in OFFICIAL_OUTPUT_CLASSES if sys_n == best_name),
                f"999 — {best_name}",
            )
            self.lbl_predicted_cls.setText(f"Classificação: {matched_lbl}")
            self.lbl_det_conf.setText(f"Confiança da detecção: {best_conf * 100:.1f}%")
        else:
            norm_prob = float(snap.class_probabilities.get("Normal", 1.0))
            self.lbl_predicted_cls.setText("Classificação: 000 — Normal")
            self.lbl_det_conf.setText(f"Confiança (Normal): {norm_prob * 100:.1f}%")

        for idx, (_code, label, sys_name, _hex_c) in enumerate(OFFICIAL_OUTPUT_CLASSES):
            prob = snap.class_probabilities.get(sys_name)
            self.probs_table.setItem(idx, 0, QTableWidgetItem(label))
            self.probs_table.setItem(
                idx, 1, QTableWidgetItem(f"{prob * 100:.1f}%" if prob is not None else "--")
            )

    def update_live_training(self, epoch: int, total: int, metrics: Dict) -> None:
        self.lbl_state.setText("TREINANDO")
        self.lbl_live_epoch.setText(f"Treinamento ativo — Época {epoch} / {total}")
        self.live_progress.setValue(int(round((epoch / max(1, total)) * 100)))
        fmt = lambda k, dec=4: f"{metrics[k]:.{dec}f}" if metrics.get(k) is not None else "--"
        self.lbl_live_metrics.setText(
            f"Train Loss: {fmt('loss')}  |  Val Loss: {fmt('val_loss')}  |  "
            f"Precision: {fmt('precision', 3)}  |  Recall: {fmt('recall', 3)}  |  "
            f"mAP50: {fmt('map50', 3)}  |  mAP50-95: {fmt('map50_95', 3)}"
        )
        self.refresh_training_history()

    def refresh_training_history(self) -> None:
        runs = self.db.get_training_runs(limit=30)
        self.runs_table.setRowCount(len(runs))
        for idx, run in enumerate(runs):
            vals = [
                f"#{run['id']}",
                run.get("generation_name") or "--",
                run["base_model"],
                str(run["epochs"]),
                f"{run['train_images']}/{run['val_images']}/{run['test_images']}",
                run["started_at"],
                run["status"],
                run.get("log_summary", "")[:60],
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, run["id"])
                self.runs_table.setItem(idx, col, item)
        if runs:
            self.chart.set_metrics(self.db.get_run_metrics(runs[0]["id"]))

    def _on_run_selected(self, row: int, _c: int, _pr: int, _pc: int) -> None:
        if row < 0:
            return
        item = self.runs_table.item(row, 0)
        if item:
            run_id = int(item.data(Qt.ItemDataRole.UserRole))
            self.chart.set_metrics(self.db.get_run_metrics(run_id))
