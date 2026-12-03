"""
Tema visual industrial escuro (QSS) para o PySide6 — VISION FABRIC AI.
Projetado para clareza operacional contínua em estações de controle de qualidade.
"""

INDUSTRIAL_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #060A12;
    color: #E2E8F0;
    font-family: "Segoe UI", "IBM Plex Sans", sans-serif;
    font-size: 13px;
}

QFrame#TopBar {
    background-color: #0B111E;
    border-bottom: 1px solid #172235;
}

QFrame#SidePanel, QFrame#Panel {
    background-color: #0B111E;
    border: 1px solid #172235;
    border-radius: 6px;
}

QFrame#MetricCard {
    background-color: #0D1526;
    border: 1px solid #172235;
    border-radius: 6px;
}

QLabel#BrandTitle {
    font-size: 17px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 1px;
}

QLabel#SectionTitle {
    font-size: 15px;
    font-weight: 600;
    color: #F8FAFC;
}

QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 12px;
}

QLabel#MetricValue {
    font-family: "Consolas", "JetBrains Mono", monospace;
    font-size: 24px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#MetricValueCyan {
    font-family: "Consolas", "JetBrains Mono", monospace;
    font-size: 24px;
    font-weight: 700;
    color: #22D3EE;
}

QLabel#MetricValueAlert {
    font-family: "Consolas", "JetBrains Mono", monospace;
    font-size: 24px;
    font-weight: 700;
    color: #F87171;
}

QPushButton {
    background-color: #172030;
    color: #E2E8F0;
    border: 1px solid #2A3852;
    border-radius: 5px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #1F2B40;
    border-color: #3B4E70;
}

QPushButton:disabled {
    background-color: #0F1520;
    color: #475569;
    border-color: #1E293B;
}

QPushButton#PrimaryBtn {
    background-color: #0891B2;
    color: #041016;
    border: 1px solid #06B6D4;
}

QPushButton#PrimaryBtn:hover {
    background-color: #06B6D4;
}

QPushButton#DangerBtn {
    background-color: #991B1B;
    color: #FEF2F2;
    border: 1px solid #DC2626;
}

QPushButton#DangerBtn:hover {
    background-color: #B91C1C;
}

QPushButton#NavBtn {
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 10px 16px;
    color: #94A3B8;
    font-weight: 600;
}

QPushButton#NavBtn:hover {
    color: #F8FAFC;
}

QPushButton#NavBtn[active="true"] {
    color: #22D3EE;
    border-bottom: 2px solid #06B6D4;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QDateEdit {
    background-color: #0B1018;
    color: #F8FAFC;
    border: 1px solid #263449;
    border-radius: 4px;
    padding: 5px 8px;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QDateEdit:focus {
    border-color: #06B6D4;
}

QTableWidget, QListWidget, QTextEdit, QPlainTextEdit {
    background-color: #0B1018;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 5px;
    gridline-color: #1E293B;
}

QHeaderView::section {
    background-color: #111827;
    color: #94A3B8;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #1E293B;
    font-weight: 600;
}

QProgressBar {
    background-color: #0B1018;
    border: 1px solid #1E293B;
    border-radius: 4px;
    text-align: center;
    color: #F8FAFC;
    height: 20px;
}

QProgressBar::chunk {
    background-color: #06B6D4;
    border-radius: 3px;
}

QTabWidget::pane {
    border: 1px solid #1E293B;
    background-color: #0D121B;
}

QTabBar::tab {
    background-color: #0B1018;
    color: #94A3B8;
    padding: 8px 16px;
    border: 1px solid #1E293B;
    border-bottom: none;
}

QTabBar::tab:selected {
    background-color: #111827;
    color: #22D3EE;
    font-weight: 600;
}

QCheckBox {
    spacing: 8px;
    color: #E2E8F0;
}
"""
