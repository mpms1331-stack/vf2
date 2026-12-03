"""
CONTINUOUS LEARNING & HUMAN-IN-THE-LOOP SYSTEM.

Gerencia:
- Estrutura física LEARNING_DATABASE/ (NORMAL, MANCHA, RASGO, FURO, RISCO,
  DEFORMACAO, OUTROS, PENDING_REVIEW, REJECTED_PREDICTIONS).
- Criação automática de eventos de detecção pendentes de validação humana
  com fotografia original + recorte do defeito.
- Processamento de feedback humano:
  * confirmed  -> valida rótulo da IA e encaminha à categoria correta.
  * corrected  -> preserva a rejeição da previsão original e encaminha com
                  categoria/caixa corrigidas (ou sem caixa se for NORMAL).
  * unsure     -> mantém em PENDING_REVIEW e NUNCA inclui no treinamento.
- Integração segura das amostras validadas no dataset YOLO sem apagar
  exemplos anteriores e sem vazamento de duplicatas entre treino e teste.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config.constants import (
    CATEGORY_BY_NAME,
    LEARNING_DB_DIR,
    LEARNING_FOLDERS,
    OCCURRENCE_CROPS_DIR,
    ensure_directories,
)
from core.active_learning import ActiveLearningEngine
from core.database import DatabaseManager
from core.image_processing import compute_dhash


class ContinuousLearningManager:
    """Coordena Human Feedback, Active Learning e a biblioteca LEARNING_DATABASE/."""

    def __init__(self, db: DatabaseManager) -> None:
        ensure_directories()
        self.db = db
        self.active_learning = ActiveLearningEngine()

    @staticmethod
    def folder_for_category(category_name: str) -> Path:
        folder_key = LEARNING_FOLDERS.get(category_name, "OUTROS")
        path = LEARNING_DB_DIR / folder_key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create_pending_detection_event(
        self,
        original_frame_bgr: np.ndarray,
        bbox_xyxy: List[int],
        predicted_category: str,
        confidence: float,
        model_version: str,
        pause_code: str,
        occurrence_id: Optional[int] = None,
        inspection_id: Optional[int] = None,
        second_best_confidence: Optional[float] = None,
        high_conf_audit_rate: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Registra uma nova ocorrência pendente de validação humana:
        1. Salva fotografia original em LEARNING_DATABASE/PENDING_REVIEW/.
        2. Salva recorte (crop) da região do defeito.
        3. Calcula LEARNING PRIORITY via Active Learning.
        4. Insere em detection_events no SQLite (NUNCA entra automaticamente no treino).
        """
        ensure_directories()
        h, w = original_frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        pending_dir = LEARNING_DB_DIR / LEARNING_FOLDERS["PENDING_REVIEW"]
        orig_path = pending_dir / f"evt_{pause_code}_{stamp}_orig.jpg"
        crop_path = OCCURRENCE_CROPS_DIR / f"evt_{pause_code}_{stamp}_crop.jpg"

        cv2.imwrite(str(orig_path), original_frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        # Recorte com pequena margem contextual (12%) para facilitar inspeção humana
        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.12)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop_img = original_frame_bgr[cy1:cy2, cx1:cx2]
        if crop_img.size > 0:
            cv2.imwrite(str(crop_path), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            crop_path = orig_path

        dhash = compute_dhash(original_frame_bgr)

        # Caixa normalizada no padrão YOLO (0..1)
        norm_bbox = {
            "x_center": round(((x1 + x2) / 2.0) / max(1, w), 6),
            "y_center": round(((y1 + y2) / 2.0) / max(1, h), 6),
            "width": round((x2 - x1) / max(1, w), 6),
            "height": round((y2 - y1) / max(1, h), 6),
            "xyxy": [x1, y1, x2, y2],
        }

        # Avalia LEARNING PRIORITY real usando estatísticas existentes do banco
        known_hashes = self.db.get_validated_learning_hashes()
        cat_counts = self.db.get_learning_category_counts()
        err_rates = self.db.get_category_error_rates()

        assessment = self.active_learning.compute_priority(
            confidence=confidence,
            predicted_category=predicted_category,
            dhash=dhash,
            known_hashes=known_hashes,
            category_sample_counts=cat_counts,
            category_error_rates=err_rates,
            second_best_confidence=second_best_confidence,
            high_conf_audit_rate=high_conf_audit_rate,
        )

        event = self.db.create_detection_event(
            inspection_id=inspection_id,
            occurrence_id=occurrence_id,
            pause_code=pause_code,
            predicted_category=predicted_category,
            confidence=confidence,
            bbox_norm=norm_bbox,
            original_image_path=str(orig_path),
            crop_image_path=str(crop_path),
            model_version=model_version,
            dhash=dhash,
            learning_priority=assessment.score,
            priority_level=assessment.level,
            priority_reasons=assessment.reasons,
            is_audit_sample=assessment.is_audit_sample,
        )
        return event

    def submit_human_feedback(
        self,
        event_id: int,
        decision: str,  # "confirmed" | "corrected" | "unsure"
        corrected_category: Optional[str] = None,
        corrected_bbox_norm: Optional[Dict[str, Any]] = None,
        operator_notes: str = "",
    ) -> Dict[str, Any]:
        """
        Processa decisão do operador e organiza automaticamente a LEARNING_DATABASE/.
        - confirmed: copia imagem para pasta da categoria prevista e cria learning_sample confiável.
        - corrected: registra rejeição em REJECTED_PREDICTIONS/ (metadado + cópia) E cria
                     learning_sample na categoria corrigida (sem caixas se NORMAL).
        - unsure: mantém em PENDING_REVIEW sem incluir no treinamento.
        """
        event = self.db.get_detection_event(event_id)
        if not event:
            raise ValueError(f"Evento de detecção #{event_id} não encontrado.")

        orig_path = Path(event["original_image_path"])
        crop_path = Path(event["crop_image_path"])
        predicted_cat = event["predicted_category"]
        original_bbox = json.loads(event["bbox_json"]) if event.get("bbox_json") else {}

        if decision == "unsure":
            self.db.record_human_feedback(
                event_id=event_id,
                decision="unsure",
                validated_category=None,
                corrected_bbox=None,
                operator_notes=operator_notes,
            )
            return {
                "event_id": event_id,
                "status": "pending",
                "message": "Ocorrência mantida em revisão (PENDING_REVIEW) e excluída do treinamento automático.",
            }

        if decision == "confirmed":
            final_category = predicted_cat
            final_bbox = corrected_bbox_norm or original_bbox
            validation_status = "approved"
            source_type = "feedback_confirmed"
        elif decision == "corrected":
            if not corrected_category or corrected_category not in CATEGORY_BY_NAME:
                raise ValueError("Selecione uma categoria válida para a correção.")
            final_category = corrected_category
            validation_status = "corrected" if corrected_category != "Normal" else "rejected"
            source_type = "feedback_rejected" if corrected_category == "Normal" else "feedback_corrected"
            # Regra obrigatória: imagens corrigidas para Normal NÃO recebem caixas de defeito
            final_bbox = {} if final_category == "Normal" else (corrected_bbox_norm or original_bbox)

            # Preserva evidência da previsão incorreta em REJECTED_PREDICTIONS/
            rej_dir = LEARNING_DB_DIR / LEARNING_FOLDERS["REJECTED_PREDICTIONS"]
            rej_dir.mkdir(parents=True, exist_ok=True)
            if orig_path.exists():
                rej_img = rej_dir / f"rej_evt{event_id}_{orig_path.name}"
                shutil.copy2(str(orig_path), str(rej_img))
                meta_path = rej_dir / f"rej_evt{event_id}_meta.json"
                meta_path.write_text(
                    json.dumps(
                        {
                            "event_id": event_id,
                            "predicted_category": predicted_cat,
                            "validated_category": final_category,
                            "original_confidence": event["confidence"],
                            "model_version": event["model_version"],
                            "timestamp": event["timestamp"],
                            "notes": operator_notes,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        else:
            raise ValueError(f"Decisão de feedback desconhecida: {decision}")

        # Copia imagem original para a pasta da categoria validada em LEARNING_DATABASE/
        target_folder = self.folder_for_category(final_category)
        dest_img_path = target_folder / f"val_evt{event_id}_{orig_path.name}"
        if orig_path.exists():
            shutil.copy2(str(orig_path), str(dest_img_path))
        else:
            dest_img_path = orig_path

        # Persiste feedback humano no SQLite
        self.db.record_human_feedback(
            event_id=event_id,
            decision=validation_status,
            validated_category=final_category,
            corrected_bbox=final_bbox,
            operator_notes=operator_notes,
        )

        # Cria/atualiza amostra confiável na tabela learning_samples
        sample_id = self.db.upsert_learning_sample(
            event_id=event_id,
            source_type=source_type,
            original_image_path=str(dest_img_path),
            crop_image_path=str(crop_path),
            predicted_category=predicted_cat,
            validated_category=final_category,
            is_normal=(final_category == "Normal"),
            bbox_norm=final_bbox,
            original_confidence=float(event["confidence"]),
            validation_result=validation_status,
            model_version=event["model_version"],
            dhash=event.get("dhash", ""),
            learning_folder=target_folder.name,
        )

        return {
            "event_id": event_id,
            "sample_id": sample_id,
            "status": validation_status,
            "validated_category": final_category,
            "learning_folder": target_folder.name,
        }
