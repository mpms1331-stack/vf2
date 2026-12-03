"""
Utilitários reais de processamento de imagem com OpenCV e NumPy.

Responsabilidades:
- Cálculo de hash perceptual (dHash 64-bit) para evitar vazamento de quadros
  quase idênticos entre conjuntos de treino, validação e teste.
- Recorte e desenho de Região de Interesse (ROI).
- Desenho de caixas delimitadoras coloridas por categoria com confiança.
- Conversão eficiente de imagens OpenCV (BGR) para QImage (PySide6).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from PySide6.QtGui import QImage

from config.constants import CATEGORY_BY_NAME


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> str:
    """
    Calcula Difference Hash (dHash) perceptual de 64 bits em hexadecimal.
    Usado para agrupar fotografias quase idênticas antes da divisão 70/20/10.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Distância de Hamming entre dois hashes perceptuais hexadecimais."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return 64
    xor_val = int(hash_a, 16) ^ int(hash_b, 16)
    return xor_val.bit_count()


def compute_roi_pixels(
    frame_shape: Tuple[int, ...],
    roi_x: float,
    roi_y: float,
    roi_w: float,
    roi_h: float,
) -> Tuple[int, int, int, int]:
    """Converte ROI normalizada (0..1) em coordenadas de pixel (x1, y1, x2, y2)."""
    h, w = frame_shape[:2]
    x1 = max(0, min(w - 1, int(round(roi_x * w))))
    y1 = max(0, min(h - 1, int(round(roi_y * h))))
    x2 = max(x1 + 1, min(w, int(round((roi_x + roi_w) * w))))
    y2 = max(y1 + 1, min(h, int(round((roi_y + roi_h) * h))))
    return x1, y1, x2, y2


def crop_roi(
    frame_bgr: np.ndarray,
    roi_x: float,
    roi_y: float,
    roi_w: float,
    roi_h: float,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Recorta a região de interesse do quadro BGR retornando o recorte e o retângulo em pixels."""
    x1, y1, x2, y2 = compute_roi_pixels(frame_bgr.shape, roi_x, roi_y, roi_w, roi_h)
    return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def draw_inspection_overlay(
    frame_bgr: np.ndarray,
    detections: List[Dict],
    roi_enabled: bool,
    roi_norm: Tuple[float, float, float, float],
    inspection_active: bool,
    pause_alert_code: str = "000",
    pause_alert_text: str = "",
) -> np.ndarray:
    """
    Desenha ROI, caixas delimitadoras coloridas por categoria e alerta visual
    de pausa sobre uma cópia do quadro capturado.
    """
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Desenho da Região de Interesse (ROI)
    if roi_enabled:
        rx1, ry1, rx2, ry2 = compute_roi_pixels(canvas.shape, *roi_norm)
        roi_color = (212, 182, 6) if inspection_active else (148, 163, 184)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 2)

        # Cantoneiras técnicas para referência visual industrial
        corner = max(12, min(28, (rx2 - rx1) // 10))
        for cx, cy, dx, dy in [
            (rx1, ry1, 1, 1),
            (rx2, ry1, -1, 1),
            (rx1, ry2, 1, -1),
            (rx2, ry2, -1, -1),
        ]:
            cv2.line(canvas, (cx, cy), (cx + dx * corner, cy), roi_color, 3)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner), roi_color, 3)

        cv2.putText(
            canvas,
            "ROI ATIVA" if inspection_active else "ROI CONFIGURADA",
            (rx1 + 8, max(20, ry1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            roi_color,
            1,
            cv2.LINE_AA,
        )

    # Desenho de cada defeito detectado pela rede neural local
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        category = det["category_name"]
        conf = float(det["confidence"])
        cat_meta = CATEGORY_BY_NAME.get(category)
        bgr_color = cat_meta["bgr_color"] if cat_meta else (60, 146, 251)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr_color, 2)
        label = f"{category} {conf * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty1 = max(0, y1 - th - baseline - 8)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 12, ty1 + th + baseline + 8), bgr_color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 6, ty1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (10, 14, 20),
            2,
            cv2.LINE_AA,
        )

    # Faixa superior discreta caso um sinal de pausa tenha sido emitido
    if pause_alert_code != "000":
        banner_h = 44
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (28, 28, 185), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        alert_msg = f"PAUSA SOLICITADA [{pause_alert_code}] - {pause_alert_text.upper()}"
        cv2.putText(
            canvas,
            alert_msg,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def bgr_to_qimage(frame_bgr: np.ndarray) -> QImage:
    """Converte matriz NumPy BGR do OpenCV para QImage RGB888 independente de memória."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
