"""
Gerenciador de dataset e preparação no padrão Ultralytics YOLO.

Funcionalidades:
- Importação de imagens do computador para o Laboratório de IA.
- Salvamento de capturas diretas da câmera.
- Agrupamento de fotografias quase idênticas por hash perceptual (dHash)
  para evitar vazamento de dados (data leakage) entre treino, validação e teste.
- Divisão estratificada 70% treino / 20% validação / 10% teste.
- Geração dos diretórios dataset/images/{train,val,test},
  dataset/labels/{train,val,test} e dataset/data.yaml.
- Imagens da categoria Normal recebem arquivos de anotação vazios (background samples).
"""

from __future__ import annotations

import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from config.constants import (
    ACTIVE_CATEGORY_IDS,
    ACTIVE_CATEGORY_NAMES,
    CAPTURED_DIR,
    CATEGORY_BY_ID,
    CATEGORY_BY_NAME,
    DATASET_DIR,
    DATASET_SPLIT_RATIOS,
    MIN_DEFECT_IMAGES_FOR_TRAINING,
    MIN_TOTAL_ANNOTATIONS_FOR_TRAINING,
    YOLO_DEFECT_CLASSES,
    ensure_directories,
)
from core.database import DatabaseManager
from core.image_processing import compute_dhash, hamming_distance_hex
import json


class DatasetManager:
    """Organiza, valida e exporta imagens anotadas no padrão YOLO."""

    def __init__(self, db: DatabaseManager) -> None:
        ensure_directories()
        self.db = db

    def import_image_file(self, source_path: Path, category_id: int) -> int:
        """Copia uma imagem do disco para o repositório interno e registra no SQLite."""
        cat = CATEGORY_BY_ID[category_id]
        img = cv2.imread(str(source_path))
        if img is None or img.size == 0:
            raise ValueError(f"Não foi possível ler a imagem: {source_path.name}")

        h, w = img.shape[:2]
        dhash = compute_dhash(img)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_ext = source_path.suffix.lower() if source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} else ".jpg"
        dest_name = f"imp_{timestamp}{safe_ext}"
        dest_path = CAPTURED_DIR / dest_name
        shutil.copy2(str(source_path), str(dest_path))

        return self.db.add_image(
            filename=dest_name,
            filepath=str(dest_path),
            category_id=category_id,
            is_normal=not cat["is_defect"],
            source="import",
            width=w,
            height=h,
            dhash=dhash,
        )

    def save_camera_capture(self, frame_bgr: np.ndarray, category_id: int) -> int:
        """Salva um quadro capturado diretamente da câmera no Laboratório de IA."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Quadro da câmera vazio ou indisponível.")

        cat = CATEGORY_BY_ID[category_id]
        h, w = frame_bgr.shape[:2]
        dhash = compute_dhash(frame_bgr)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"cam_{timestamp}.jpg"
        dest_path = CAPTURED_DIR / filename

        ok = cv2.imwrite(str(dest_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise IOError(f"Falha ao gravar imagem capturada em {dest_path}")

        return self.db.add_image(
            filename=filename,
            filepath=str(dest_path),
            category_id=category_id,
            is_normal=not cat["is_defect"],
            source="camera",
            width=w,
            height=h,
            dhash=dhash,
        )

    def _collect_unified_eligible_records(self, include_learning_samples: bool = True) -> List[Dict]:
        """
        Combina imagens do Laboratório de IA + amostras VALIDADAS pelo operador
        em LEARNING_DATABASE (nunca inclui previsões pendentes ou 'não sei').
        Registra explicitamente a origem de cada exemplo.
        """
        records: List[Dict] = []

        # 1. Imagens do Laboratório de IA (filtra estritamente para classes ativas v2.2.0: Normal, Rasgo, Deformação)
        for img in self.db.get_images():
            if img["category_id"] not in ACTIVE_CATEGORY_IDS:
                continue
            if not Path(img["filepath"]).exists():
                continue
            if img["is_normal"] == 1 or img["annotation_count"] > 0:
                raw_boxes = [] if img["is_normal"] == 1 else self.db.get_annotations(img["id"])
                valid_boxes = [
                    {
                        "yolo_class_id": b["yolo_class_id"],
                        "x_center": b["x_center"],
                        "y_center": b["y_center"],
                        "width": b["width"],
                        "height": b["height"],
                    }
                    for b in raw_boxes
                    if b.get("category_id") in ACTIVE_CATEGORY_IDS
                    and b.get("yolo_class_id") in YOLO_DEFECT_CLASSES
                ]
                if img["is_normal"] == 0 and not valid_boxes:
                    continue
                records.append(
                    {
                        "uid": f"lab_{img['id']}",
                        "origin": "ai_laboratory",
                        "db_id": img["id"],
                        "filepath": img["filepath"],
                        "category_id": img["category_id"],
                        "category_name": CATEGORY_BY_ID[img["category_id"]]["name"],
                        "is_normal": bool(img["is_normal"]),
                        "dhash": img.get("dhash", ""),
                        "boxes": valid_boxes,
                    }
                )

        # 2. Amostras validadas/corrigidas pelo operador (Human-in-the-Loop, somente classes oficiais v2.2.0)
        if include_learning_samples:
            for sample in self.db.get_learning_samples():
                if sample["validation_result"] not in ("approved", "corrected", "rejected"):
                    continue
                if sample["validated_category"] not in ACTIVE_CATEGORY_NAMES:
                    continue
                img_path = Path(sample["original_image_path"])
                if not img_path.exists():
                    continue
                cat = CATEGORY_BY_NAME.get(sample["validated_category"])
                if not cat:
                    continue
                is_normal = bool(sample["is_normal"]) or not cat["is_defect"]
                boxes: List[Dict] = []
                if not is_normal and cat["yolo_class_id"] is not None:
                    try:
                        raw_bbox = json.loads(sample.get("bbox_json") or "{}")
                    except json.JSONDecodeError:
                        raw_bbox = {}
                    if {"x_center", "y_center", "width", "height"}.issubset(raw_bbox.keys()):
                        boxes.append(
                            {
                                "yolo_class_id": cat["yolo_class_id"],
                                "x_center": float(raw_bbox["x_center"]),
                                "y_center": float(raw_bbox["y_center"]),
                                "width": float(raw_bbox["width"]),
                                "height": float(raw_bbox["height"]),
                            }
                        )
                if is_normal or boxes:
                    records.append(
                        {
                            "uid": f"learn_{sample['id']}",
                            "origin": sample["source_type"],
                            "db_id": sample["id"],
                            "filepath": str(img_path),
                            "category_id": cat["id"],
                            "category_name": cat["name"],
                            "is_normal": is_normal,
                            "dhash": sample.get("dhash", ""),
                            "boxes": boxes,
                        }
                    )
        return records

    def validate_for_training(self, include_learning_samples: bool = True) -> Tuple[bool, str, Dict[str, int]]:
        """
        Verifica honestamente se existem imagens e anotações suficientes (Laboratório +
        amostras validadas da Central de Validação) para treinar a rede neural YOLO.
        """
        unified = self._collect_unified_eligible_records(include_learning_samples=include_learning_samples)
        total_images = len(unified)
        normal_images = sum(1 for r in unified if r["is_normal"])
        annotated_defect_images = sum(1 for r in unified if not r["is_normal"] and len(r["boxes"]) > 0)
        total_annotations = sum(len(r["boxes"]) for r in unified)
        learning_count = sum(1 for r in unified if r["origin"] != "ai_laboratory")

        stats = {
            "total_images": total_images,
            "normal_images": normal_images,
            "defect_images": annotated_defect_images,
            "annotated_defect_images": annotated_defect_images,
            "total_annotations": total_annotations,
            "validated_learning_samples": learning_count,
        }

        if total_images == 0:
            return (
                False,
                "Nenhuma imagem elegível cadastrada no Laboratório de IA ou validada na Central de Validação.",
                stats,
            )

        if annotated_defect_images < MIN_DEFECT_IMAGES_FOR_TRAINING:
            return (
                False,
                (
                    f"Imagens defeituosas anotadas insuficientes: {annotated_defect_images} "
                    f"de no mínimo {MIN_DEFECT_IMAGES_FOR_TRAINING}. "
                    "Anote defeitos no Laboratório de IA ou valide ocorrências na Central de Validação."
                ),
                stats,
            )

        if total_annotations < MIN_TOTAL_ANNOTATIONS_FOR_TRAINING:
            return (
                False,
                (
                    f"Total de anotações insuficiente ({total_annotations}). "
                    f"Cadastre ou valide pelo menos {MIN_TOTAL_ANNOTATIONS_FOR_TRAINING} caixas delimitadoras."
                ),
                stats,
            )

        return True, "Conjunto de dados validado (Laboratório + Aprendizado Contínuo) e pronto para YOLO.", stats

    def _cluster_near_duplicates(
        self, images: List[Dict], max_hamming_distance: int = 6
    ) -> List[List[Dict]]:
        """
        Agrupa fotografias visualmente quase idênticas (distância de Hamming <= 6 no dHash)
        para garantir que todas as variações do mesmo quadro permaneçam no mesmo conjunto
        (train, val ou test), evitando vazamento estatístico na validação.
        """
        clusters: List[List[Dict]] = []
        cluster_hashes: List[str] = []

        for img in images:
            img_hash = img.get("dhash", "")
            placed = False
            if img_hash:
                for idx, ref_hash in enumerate(cluster_hashes):
                    if hamming_distance_hex(img_hash, ref_hash) <= max_hamming_distance:
                        clusters[idx].append(img)
                        placed = True
                        break
            if not placed:
                clusters.append([img])
                cluster_hashes.append(img_hash)

        return clusters

    def prepare_yolo_dataset(
        self, seed: int = 42, include_learning_samples: bool = True
    ) -> Dict[str, object]:
        """
        Limpa os diretórios de exportação YOLO e exporta imagens do Laboratório +
        amostras validadas da Central de Validação no padrão 70% / 20% / 10%,
        preservando todos os originais, sem vazamento de duplicatas (dHash) e
        mantendo conjuntos de validação/teste independentes.
        """
        ensure_directories()
        valid, message, stats = self.validate_for_training(
            include_learning_samples=include_learning_samples
        )
        if not valid:
            raise ValueError(message)

        eligible_records = self._collect_unified_eligible_records(
            include_learning_samples=include_learning_samples
        )
        if len(eligible_records) < MIN_DEFECT_IMAGES_FOR_TRAINING:
            raise ValueError(
                "Arquivos de imagem válidos em disco insuficientes para preparar o dataset YOLO."
            )

        for split in ("train", "val", "test"):
            for sub in ("images", "labels"):
                folder = DATASET_DIR / sub / split
                for existing in folder.glob("*"):
                    if existing.is_file() and existing.name != ".gitkeep":
                        existing.unlink()

        rng = random.Random(seed)
        train_ratio, val_ratio, _ = DATASET_SPLIT_RATIOS

        by_category: Dict[int, List[Dict]] = {}
        class_distribution: Dict[str, int] = {}
        for rec in eligible_records:
            by_category.setdefault(rec["category_id"], []).append(rec)
            cname = rec["category_name"]
            class_distribution[cname] = class_distribution.get(cname, 0) + 1

        split_buckets: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}

        for _cat_id, cat_records in by_category.items():
            clusters = self._cluster_near_duplicates(cat_records)
            rng.shuffle(clusters)

            total_cat = len(cat_records)
            target_train = max(1, int(round(total_cat * train_ratio)))
            target_val = max(1, int(round(total_cat * val_ratio))) if total_cat >= 3 else 0

            train_count = 0
            val_count = 0
            for cluster in clusters:
                if train_count < target_train:
                    split_buckets["train"].extend(cluster)
                    train_count += len(cluster)
                elif val_count < target_val:
                    split_buckets["val"].extend(cluster)
                    val_count += len(cluster)
                else:
                    split_buckets["test"].extend(cluster)

        if not split_buckets["val"] and len(split_buckets["train"]) > 1:
            split_buckets["val"].append(split_buckets["train"].pop())
        if not split_buckets["test"] and len(split_buckets["train"]) > 2:
            split_buckets["test"].append(split_buckets["train"].pop())

        for split_name, bucket in split_buckets.items():
            for rec in bucket:
                src = Path(rec["filepath"])
                stem = rec["uid"]
                dst_img = DATASET_DIR / "images" / split_name / f"{stem}{src.suffix.lower()}"
                dst_lbl = DATASET_DIR / "labels" / split_name / f"{stem}.txt"

                shutil.copy2(str(src), str(dst_img))
                if rec["origin"] == "ai_laboratory":
                    self.db.update_image_split(rec["db_id"], split_name)
                else:
                    self.db.update_learning_sample_split(rec["db_id"], split_name)

                lines: List[str] = []
                if not rec["is_normal"]:
                    for box in rec["boxes"]:
                        lines.append(
                            f"{box['yolo_class_id']} {box['x_center']:.6f} {box['y_center']:.6f} "
                            f"{box['width']:.6f} {box['height']:.6f}"
                        )
                dst_lbl.write_text("\n".join(lines), encoding="utf-8")

        yaml_path = self._write_data_yaml()
        return {
            "yaml_path": str(yaml_path),
            "train_count": len(split_buckets["train"]),
            "val_count": len(split_buckets["val"]),
            "test_count": len(split_buckets["test"]),
            "class_distribution": class_distribution,
            "stats": stats,
        }

    def _write_data_yaml(self) -> Path:
        """Gera arquivo dataset/data.yaml no padrão v2.2.0 (nc=2: 0=Rasgo, 1=Deformação)."""
        yaml_path = DATASET_DIR / "data.yaml"
        lines = [
            "# Configuração oficial do dataset YOLO — VISION FABRIC AI v2.2.0 (Two-Class Inspection)",
            f"path: {DATASET_DIR.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            f"nc: {len(YOLO_DEFECT_CLASSES)}",
            "names:",
        ]
        for class_id in sorted(YOLO_DEFECT_CLASSES.keys()):
            lines.append(f"  {class_id}: {YOLO_DEFECT_CLASSES[class_id]}")

        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return yaml_path
