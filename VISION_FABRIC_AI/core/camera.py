"""
Sistema de captura de vídeo em tempo real com OpenCV em thread dedicada (QThread).

Suporta:
- Webcams USB convencionais.
- Webcams virtuais de smartphones via USB (DroidCam, Camo, Iriun) no Windows 10/11
  utilizando backend DirectShow (CAP_DSHOW) com fallback automático para MSMF.
- Configuração de resolução e taxa de quadros (FPS).
- Detecção de perda de sinal e reconexão automática sem travar a interface.
"""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


@dataclass
class CameraDevice:
    """Representa um dispositivo de captura de vídeo detectado no sistema."""

    index: int
    name: str
    backend: str
    max_width: int = 0
    max_height: int = 0


def _preferred_backends() -> List[Tuple[int, str]]:
    """Retorna os backends OpenCV prioritários para Windows (compatível com DroidCam/Camo)."""
    if platform.system() == "Windows":
        return [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "MediaFoundation"),
            (cv2.CAP_ANY, "Auto"),
        ]
    return [(cv2.CAP_ANY, "Auto")]


def detect_available_cameras(max_indices: int = 8) -> List[CameraDevice]:
    """
    Varre índices de câmera disponíveis no sistema operacional.
    Projetado para detectar tanto webcams físicas quanto drivers virtuais USB
    (DroidCam Source, Camo Virtual Camera, etc.).
    """
    devices: List[CameraDevice] = []
    backends = _preferred_backends()

    for idx in range(max_indices):
        found = False
        for backend_flag, backend_name in backends:
            cap = cv2.VideoCapture(idx, backend_flag)
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    devices.append(
                        CameraDevice(
                            index=idx,
                            name=f"Câmera #{idx} ({w}x{h} — {backend_name})",
                            backend=backend_name,
                            max_width=w,
                            max_height=h,
                        )
                    )
                    found = True
                cap.release()
                if found:
                    break
            elif cap is not None:
                cap.release()

    return devices


class CameraWorker(QThread):
    """
    Thread dedicada à leitura contínua de quadros OpenCV.
    Emite sinais assíncronos para a interface sem bloquear o loop de eventos do Qt.
    """

    frame_ready = Signal(object, float)  # (np.ndarray BGR, fps_real)
    status_changed = Signal(str, str)    # (codigo_estado, mensagem_pt_br)
    error_occurred = Signal(str)

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = fps

        self._running = False
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._actual_fps: float = 0.0
        self._connected: bool = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def actual_fps(self) -> float:
        return self._actual_fps

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Retorna cópia segura do último quadro capturado (para snapshots e Laboratório de IA)."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def configure(self, camera_index: int, width: int, height: int, fps: int) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = fps

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Tenta abrir a câmera usando DirectShow primeiro (estável para DroidCam/Camo no Windows)."""
        for backend_flag, backend_name in _preferred_backends():
            cap = cv2.VideoCapture(self.camera_index, backend_flag)
            if not cap.isOpened():
                cap.release()
                continue

            # Configura codec MJPG quando suportado para reduzir latência USB em 720p/1080p
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, test_frame = cap.read()
            if ret and test_frame is not None and test_frame.size > 0:
                h, w = test_frame.shape[:2]
                self._connected = True
                self.status_changed.emit(
                    "connected",
                    f"Conectada — Câmera #{self.camera_index} ({w}x{h} via {backend_name})",
                )
                return cap

            cap.release()
        return None

    def run(self) -> None:
        self._running = True
        self._connected = False
        self.status_changed.emit("connecting", f"Conectando à Câmera #{self.camera_index}...")

        cap: Optional[cv2.VideoCapture] = None
        consecutive_failures = 0
        reconnect_delay = 1.5
        fps_counter = 0
        fps_timer = time.perf_counter()

        while self._running:
            if cap is None or not cap.isOpened():
                self._connected = False
                cap = self._open_capture()
                if cap is None:
                    self.status_changed.emit(
                        "reconnecting",
                        f"Sinal indisponível na Câmera #{self.camera_index}. Reconectando em {reconnect_delay:.1f}s...",
                    )
                    # Aguarda em pequenos intervalos para responder imediatamente ao stop()
                    slept = 0.0
                    while self._running and slept < reconnect_delay:
                        time.sleep(0.1)
                        slept += 0.1
                    reconnect_delay = min(reconnect_delay * 1.5, 5.0)
                    continue
                reconnect_delay = 1.5
                consecutive_failures = 0

            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    self._connected = False
                    self.error_occurred.emit(
                        f"Perda de comunicação com a Câmera #{self.camera_index}. Tentando reconectar..."
                    )
                    cap.release()
                    cap = None
                    consecutive_failures = 0
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            with self._frame_lock:
                self._latest_frame = frame

            fps_counter += 1
            now = time.perf_counter()
            elapsed = now - fps_timer
            if elapsed >= 0.5:
                self._actual_fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now

            self.frame_ready.emit(frame, self._actual_fps)

            # Controle suave de cadência para evitar sobrecarga desnecessária de CPU
            frame_budget = 1.0 / max(self.target_fps, 1)
            time.sleep(min(0.004, frame_budget * 0.25))

        if cap is not None:
            cap.release()
        self._connected = False
        self._actual_fps = 0.0
        self.status_changed.emit("disconnected", "Captura interrompida")

    def stop(self) -> None:
        """Encerra a captura com segurança e aguarda a finalização limpa da thread."""
        self._running = False
        if self.isRunning():
            self.wait(3000)
