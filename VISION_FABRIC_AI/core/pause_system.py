"""
Sistema de códigos de pausa e arquitetura preparada para integração futura com CLP.

Códigos oficiais:
000 - Operação normal
001 - Mancha identificada
002 - Rasgo identificado
003 - Risco identificado
004 - Furo identificado
005 - Deformação identificada
999 - Defeito não classificado

Na versão 0.1.0, o acionamento de pausa é SIMULADO em software (sem acionamento
elétrico de motores ou relés), mantendo uma interface abstrata `PLCInterface`
pronta para futuras implementações Modbus TCP, OPC-UA ou Siemens S7.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config.constants import (
    CATEGORY_BY_NAME,
    OCCURRENCES_DIR,
    PAUSE_CODES,
    ensure_directories,
)
from core.database import DatabaseManager


class PLCInterface(ABC):
    """Contrato abstrato para futuras integrações industriais (Modbus TCP / OPC-UA / CLP)."""

    @abstractmethod
    def send_pause_signal(self, pause_code: str, reason: str) -> Dict[str, Any]:
        """Envia comando de parada/pausa com código numérico para o controlador industrial."""

    @abstractmethod
    def clear_pause_signal(self) -> Dict[str, Any]:
        """Libera o sinal de pausa retornando para código 000 (Operação normal)."""


class SimulatedPLCInterface(PLCInterface):
    """
    Implementação segura da versão 0.1.0.
    Simula exclusivamente o protocolo de pausa em software, sem acionar hardware elétrico.
    """

    def __init__(self) -> None:
        self.current_code: str = "000"
        self.current_reason: str = PAUSE_CODES["000"]
        self.pause_active: bool = False

    def send_pause_signal(self, pause_code: str, reason: str) -> Dict[str, Any]:
        self.current_code = pause_code
        self.current_reason = reason
        self.pause_active = pause_code != "000"
        return {
            "simulated": True,
            "code": self.current_code,
            "reason": self.current_reason,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

    def clear_pause_signal(self) -> Dict[str, Any]:
        self.current_code = "000"
        self.current_reason = PAUSE_CODES["000"]
        self.pause_active = False
        return {
            "simulated": True,
            "code": "000",
            "reason": PAUSE_CODES["000"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }


class PauseSystem:
    """Coordena geração de código de pausa, captura de evidência e persistência no SQLite."""

    def __init__(
        self,
        db: DatabaseManager,
        plc_interface: Optional[PLCInterface] = None,
    ) -> None:
        ensure_directories()
        self.db = db
        self.plc: PLCInterface = plc_interface or SimulatedPLCInterface()
        self.last_code: str = "000"
        self.last_description: str = PAUSE_CODES["000"]
        self.pause_requested: bool = False

    @staticmethod
    def resolve_pause_code(category_name: str) -> tuple[str, str]:
        cat = CATEGORY_BY_NAME.get(category_name)
        if cat:
            return cat["pause_code"], cat["pause_description"]
        return "999", PAUSE_CODES["999"]

    def register_confirmed_defect(
        self,
        category_name: str,
        confidence: float,
        bbox: List[int],
        annotated_frame_bgr: np.ndarray,
        model_name: str,
    ) -> Dict[str, Any]:
        """
        Processa defeito confirmado:
        1. Mapeia código de pausa.
        2. Salva fotografia da ocorrência em database/occurrences/.
        3. Registra evento no SQLite.
        4. Emite sinal simulado de pausa via PLCInterface.
        """
        code, description = self.resolve_pause_code(category_name)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = OCCURRENCES_DIR / f"occ_{code}_{stamp}.jpg"

        saved_path = ""
        if annotated_frame_bgr is not None and annotated_frame_bgr.size > 0:
            if cv2.imwrite(str(image_path), annotated_frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                saved_path = str(image_path)

        plc_result = self.plc.send_pause_signal(code, description)
        self.last_code = code
        self.last_description = description
        self.pause_requested = code != "000"

        record = self.db.log_occurrence(
            pause_code=code,
            pause_description=description,
            category_name=category_name,
            confidence=confidence,
            image_path=saved_path,
            bbox=bbox,
            model_name=model_name,
            pause_simulated=bool(plc_result.get("simulated", True)),
        )
        return record

    def acknowledge_pause(self) -> None:
        """Reconhece o alerta visual de pausa e retorna o indicador para 000 - Operação normal."""
        self.plc.clear_pause_signal()
        self.last_code = "000"
        self.last_description = PAUSE_CODES["000"]
        self.pause_requested = False
