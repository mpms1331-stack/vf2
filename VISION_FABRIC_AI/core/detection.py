"""
Módulo de inferência local em tempo real e controle de inspeção automática.

Regras rigorosas de integridade:
- Executa inferência 100% local utilizando pesos YOLO (.pt) armazenados no computador.
- NÃO utiliza APIs externas nem gera detecções simuladas/falsas.
- Impede iniciar inspeção inteligente real quando nenhum modelo treinado estiver carregado.
- Aplica Região de Interesse (ROI), confiança mínima, confirmação por quadros consecutivos
  e filtro temporal/espacial para evitar registros duplicados do mesmo defeito.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.constants import CATEGORY_BY_NAME, CATEGORY_BY_YOLO_ID
from core.image_processing import crop_roi
from core.neural_observer import NeuralObserverHookManager, NeuralObserverSnapshot


def _compute_bbox_iou(box_a: List[int], box_b: List[int]) -> float:
    """Calcula Interseção sobre União (IoU) entre duas caixas [x1, y1, x2, y2] para rastreamento."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class DefectDetector:
    """Wrapper de inferência local para modelos treinados em Ultralytics YOLO."""

    def __init__(self) -> None:
        self._model = None
        self._weights_path: Optional[Path] = None
        self._model_name: str = ""
        self._device: str = "cpu"
        self.observer = NeuralObserverHookManager()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def weights_path(self) -> str:
        return str(self._weights_path) if self._weights_path else ""

    def load_model(self, weights_path: str) -> Tuple[bool, str]:
        """Carrega pesos .pt treinados localmente para execução offline."""
        path = Path(weights_path)
        if not weights_path or not path.exists() or not path.is_file():
            self._model = None
            self._weights_path = None
            self._model_name = ""
            return False, "Arquivo de pesos (.pt) não encontrado no computador."

        try:
            import torch
            from ultralytics import YOLO

            self._device = "0" if torch.cuda.is_available() else "cpu"
            self._model = YOLO(str(path))
            self._weights_path = path
            self._model_name = path.stem
            # Anexa hooks reais do Neural Observer (inativos até habilitação explícita)
            self.observer.attach_yolo_model(self._model)
            return True, f"Modelo carregado localmente: {path.name} ({self._device.upper()})"
        except Exception as exc:
            self._model = None
            self._weights_path = None
            self._model_name = ""
            self.observer.detach_all()
            return False, f"Falha ao carregar modelo YOLO: {exc}"

    def unload(self) -> None:
        self.observer.detach_all()
        self._model = None
        self._weights_path = None
        self._model_name = ""

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
        roi_enabled: bool,
        roi_norm: Tuple[float, float, float, float],
        capture_activations: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executa inferência local no quadro (ou na ROI) e retorna:
        (lista_deteccoes, metadados_reais_de_telemetria_e_probabilidades).
        """
        t_start = time.perf_counter()
        if self._model is None:
            return [], {"preprocess_ms": 0.0, "inference_ms": 0.0, "total_ms": 0.0, "roi_bgr": frame_bgr, "class_probabilities": {}}

        if roi_enabled:
            target_img, (offset_x, offset_y, _, _) = crop_roi(frame_bgr, *roi_norm)
        else:
            target_img = frame_bgr
            offset_x, offset_y = 0, 0

        t_pre = time.perf_counter()
        preprocess_ms = (t_pre - t_start) * 1000.0

        if target_img.size == 0:
            return [], {"preprocess_ms": preprocess_ms, "inference_ms": 0.0, "total_ms": preprocess_ms, "roi_bgr": frame_bgr, "class_probabilities": {}}

        # Ativa coleta de ativações SOMENTE no quadro amostrado pelo Neural Observer
        self.observer.set_enabled(capture_activations)
        self.observer.clear_step()

        t_inf_start = time.perf_counter()
        results = self._model.predict(
            source=target_img,
            conf=float(confidence_threshold),
            device=self._device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0
        self.observer.set_enabled(False)

        detections: List[Dict[str, Any]] = []
        class_probs: Dict[str, float] = {}
        if results:
            res = results[0]
            boxes = getattr(res, "boxes", None)
            if boxes is not None:
                names_map = getattr(res, "names", {}) or {}
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]

                    # v2.2.0: resolve estritamente para Rasgo ou Deformação, ignorando classes legadas
                    raw_name = str(names_map.get(cls_id, "")).strip()
                    if raw_name in CATEGORY_BY_NAME and CATEGORY_BY_NAME[raw_name]["is_defect"]:
                        cat_name = raw_name
                    elif len(names_map) <= 2 and cls_id in CATEGORY_BY_YOLO_ID:
                        cat_name = CATEGORY_BY_YOLO_ID[cls_id]["name"]
                    else:
                        # Ignora classes antigas (Mancha, Risco, Furo, Outro defeito) se um modelo histórico for carregado
                        continue

                    if conf > class_probs.get(cat_name, 0.0):
                        class_probs[cat_name] = conf

                    detections.append(
                        {
                            "class_id": CATEGORY_BY_NAME[cat_name]["yolo_class_id"],
                            "category_name": cat_name,
                            "confidence": conf,
                            "bbox": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
                        }
                    )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        meta = {
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "total_ms": round(total_ms, 2),
            "roi_bgr": target_img,
            "class_probabilities": class_probs,
        }
        return detections, meta


class InspectionController:
    """
    Orquestra a inspeção contínua quadro a quadro:
    - Contagem de quadros analisados e defeitos encontrados.
    - Confirmação apenas após N detecções consecutivas da mesma categoria.
    - Deduplicação por janela temporal (cooldown) para não repetir o mesmo defeito
      em quadros adjacentes.
    """

    def __init__(self, detector: DefectDetector) -> None:
        self.detector = detector
        self.active: bool = False
        self.frames_analyzed: int = 0
        self.defects_found: int = 0
        self.occurrences_count: int = 0

        # Estado de confirmação por quadros consecutivos e deduplicação espaço-temporal
        self._consecutive_streak: Dict[str, int] = {}
        self._last_confirmed_ts: Dict[str, float] = {}
        self._last_confirmed_bbox: Dict[str, List[int]] = {}
        self.last_telemetry: Dict[str, Any] = {
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": 0.0,
            "class_probabilities": {},
        }

    def start(self) -> Tuple[bool, str]:
        if not self.detector.is_loaded:
            return (
                False,
                "Nenhum modelo treinado carregado. Treine ou carregue um modelo no Laboratório de IA antes de iniciar a inspeção automática.",
            )
        self.active = True
        self._consecutive_streak.clear()
        return True, f"Inspeção automática ativa com o modelo {self.detector.model_name}."

    def stop(self) -> None:
        self.active = False
        self._consecutive_streak.clear()

    def reset_counters(self) -> None:
        self.frames_analyzed = 0
        self.defects_found = 0
        self.occurrences_count = 0
        self._consecutive_streak.clear()
        self._last_confirmed_ts.clear()
        self._last_confirmed_bbox.clear()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        settings: Dict[str, Any],
        capture_observer_snapshot: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """
        Retorna (todas_deteccoes_do_quadro, ocorrencias_confirmadas_neste_quadro, telemetria_real).
        """
        if not self.active or not self.detector.is_loaded:
            return [], [], self.last_telemetry

        self.frames_analyzed += 1
        conf_threshold = float(settings.get("confidence_threshold", 0.45))
        required_consecutive = max(1, int(settings.get("consecutive_frames", 3)))
        cooldown_sec = float(settings.get("dedup_cooldown_sec", 4.0))
        roi_enabled = bool(settings.get("roi_enabled", True))
        roi_norm = (
            float(settings.get("roi_x", 0.1)),
            float(settings.get("roi_y", 0.1)),
            float(settings.get("roi_w", 0.8)),
            float(settings.get("roi_h", 0.8)),
        )

        detections, meta = self.detector.predict(
            frame_bgr=frame_bgr,
            confidence_threshold=conf_threshold,
            roi_enabled=roi_enabled,
            roi_norm=roi_norm,
            capture_activations=capture_observer_snapshot,
        )
        self.last_telemetry = meta

        if detections:
            self.defects_found += len(detections)

        best_by_category: Dict[str, Dict[str, Any]] = {}
        second_best_by_cat: Dict[str, float] = {}
        sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        for det in sorted_dets:
            cat = det["category_name"]
            if cat not in best_by_category:
                best_by_category[cat] = det
            else:
                if det["confidence"] > second_best_by_cat.get(cat, 0.0):
                    second_best_by_cat[cat] = det["confidence"]

        # Calcula segunda maior confiança global para detecção de conflito entre classes
        global_second = sorted_dets[1]["confidence"] if len(sorted_dets) > 1 else None

        now = time.monotonic()
        frame_w = int(frame_bgr.shape[1]) if frame_bgr is not None and frame_bgr.ndim >= 2 else 640

        for cat in list(self._consecutive_streak.keys()):
            if cat not in best_by_category:
                self._consecutive_streak[cat] = 0
                # Libera bloqueio espacial após o defeito sair de cena
                last_ts = self._last_confirmed_ts.get(cat, 0.0)
                if (now - last_ts) >= cooldown_sec * 0.5:
                    self._last_confirmed_bbox.pop(cat, None)

        confirmed_events: List[Dict[str, Any]] = []

        for cat, det in best_by_category.items():
            streak = self._consecutive_streak.get(cat, 0) + 1
            self._consecutive_streak[cat] = streak

            if streak >= required_consecutive:
                last_ts = self._last_confirmed_ts.get(cat, 0.0)
                last_box = self._last_confirmed_bbox.get(cat)
                same_physical_region = False
                if last_box is not None:
                    iou = _compute_bbox_iou(det["bbox"], last_box)
                    cx1 = (last_box[0] + last_box[2]) * 0.5
                    cy1 = (last_box[1] + last_box[3]) * 0.5
                    cx2 = (det["bbox"][0] + det["bbox"][2]) * 0.5
                    cy2 = (det["bbox"][1] + det["bbox"][3]) * 0.5
                    dist = float(np.hypot(cx1 - cx2, cy1 - cy2))
                    same_physical_region = iou >= 0.35 or dist < max(40.0, frame_w * 0.15)

                # Enquanto o mesmo defeito permanecer visível na mesma região, renova o bloqueio sem duplicar
                if same_physical_region:
                    self._last_confirmed_ts[cat] = now
                    self._last_confirmed_bbox[cat] = list(det["bbox"])
                    self._consecutive_streak[cat] = 0
                    continue

                if (now - last_ts) >= cooldown_sec:
                    self._last_confirmed_ts[cat] = now
                    self._last_confirmed_bbox[cat] = list(det["bbox"])
                    self._consecutive_streak[cat] = 0
                    self.occurrences_count += 1
                    evt = dict(det)
                    evt["second_best_confidence"] = global_second
                    confirmed_events.append(evt)

        return detections, confirmed_events, meta
