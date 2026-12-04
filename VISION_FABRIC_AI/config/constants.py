"""
Constantes oficiais, categorias de defeito, códigos de pausa e caminhos
do sistema VISION FABRIC AI.
"""

from pathlib import Path
from typing import Dict, List, Tuple

APP_NAME = "VISION FABRIC AI"
APP_VERSION = "2.2.0"
APP_RELEASE_NAME = "TWO-CLASS INSPECTION"
APP_SUBTITLE = "Inspeção Visual Industrial de Duas Classes (Normal, Rasgo e Deformação)"

# Diretórios raiz do projeto (compatível com execução direta e PyInstaller)
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
ASSETS_DIR = BASE_DIR / "assets"
OCCURRENCES_DIR = DATABASE_DIR / "occurrences"
OCCURRENCE_CROPS_DIR = DATABASE_DIR / "occurrence_crops"
CAPTURED_DIR = DATASET_DIR / "raw_captures"
LEARNING_DB_DIR = BASE_DIR / "LEARNING_DATABASE"

LEARNING_FOLDERS: Dict[str, str] = {
    "Normal": "NORMAL",
    "Rasgo": "RASGO",
    "Deformação": "DEFORMACAO",
    "PENDING_REVIEW": "PENDING_REVIEW",
    "REJECTED_PREDICTIONS": "REJECTED_PREDICTIONS",
}

SETTINGS_FILE = CONFIG_DIR / "settings.json"
DB_FILE = DATABASE_DIR / "vision_fabric.db"

# v2.2.0 — Inspeção exclusiva de duas classes de defeito + estado Normal de referência
# IDs internos preservados para compatibilidade não-destrutiva com bancos históricos:
#   id=1 -> 000 Normal (yolo_class_id=None)
#   id=3 -> 001 Rasgo (yolo_class_id=0)
#   id=6 -> 002 Deformação (yolo_class_id=1)
CATEGORIES: List[Dict] = [
    {
        "id": 1,
        "name": "Normal",
        "is_defect": False,
        "yolo_class_id": None,
        "pause_code": "000",
        "pause_description": "Operação normal",
        "hex_color": "#10B981",
        "bgr_color": (129, 185, 16),
    },
    {
        "id": 3,
        "name": "Rasgo",
        "is_defect": True,
        "yolo_class_id": 0,
        "pause_code": "001",
        "pause_description": "Rasgo identificado",
        "hex_color": "#EF4444",
        "bgr_color": (68, 68, 239),
    },
    {
        "id": 6,
        "name": "Deformação",
        "is_defect": True,
        "yolo_class_id": 1,
        "pause_code": "002",
        "pause_description": "Deformação identificada",
        "hex_color": "#A855F7",
        "bgr_color": (247, 85, 168),
    },
]

ACTIVE_CATEGORY_IDS = {c["id"] for c in CATEGORIES}
ACTIVE_CATEGORY_NAMES = {c["name"] for c in CATEGORIES}

# Códigos de pausa oficiais (v2.2.0 — Two-Class Inspection)
PAUSE_CODES: Dict[str, str] = {
    "000": "Operação normal",
    "001": "Rasgo identificado",
    "002": "Deformação identificada",
}

YOLO_DEFECT_CLASSES: Dict[int, str] = {
    c["yolo_class_id"]: c["name"]
    for c in CATEGORIES
    if c["yolo_class_id"] is not None
}

CATEGORY_BY_NAME: Dict[str, Dict] = {c["name"]: c for c in CATEGORIES}
CATEGORY_BY_ID: Dict[int, Dict] = {c["id"]: c for c in CATEGORIES}
CATEGORY_BY_YOLO_ID: Dict[int, Dict] = {
    c["yolo_class_id"]: c for c in CATEGORIES if c["yolo_class_id"] is not None
}

# Resoluções padrão suportadas em câmeras USB e webcams virtuais (DroidCam / Camo)
CAMERA_RESOLUTIONS: List[Tuple[int, int]] = [
    (640, 480),
    (1280, 720),
    (1920, 1080),
]

CAMERA_FPS_OPTIONS: List[int] = [15, 24, 30, 60]

# Modelos pré-treinados compatíveis com Ultralytics YOLO para transferência de aprendizado
PRETRAINED_YOLO_MODELS: List[str] = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolo11n.pt",
    "yolo11s.pt",
]

# Limites mínimos honestos para evitar treinamentos vazios ou estatisticamente inválidos
MIN_DEFECT_IMAGES_FOR_TRAINING = 10
MIN_TOTAL_ANNOTATIONS_FOR_TRAINING = 10
DATASET_SPLIT_RATIOS = (0.70, 0.20, 0.10)  # Treino 70%, Validação 20%, Teste 10%


def ensure_directories() -> None:
    """Garante que toda a estrutura de diretórios do sistema exista em disco sem apagar dados existentes."""
    dirs = [
        CONFIG_DIR,
        DATABASE_DIR,
        MODELS_DIR,
        ASSETS_DIR,
        OCCURRENCES_DIR,
        OCCURRENCE_CROPS_DIR,
        CAPTURED_DIR,
        LEARNING_DB_DIR,
        DATASET_DIR / "images" / "train",
        DATASET_DIR / "images" / "val",
        DATASET_DIR / "images" / "test",
        DATASET_DIR / "labels" / "train",
        DATASET_DIR / "labels" / "val",
        DATASET_DIR / "labels" / "test",
    ]
    for folder_name in LEARNING_FOLDERS.values():
        dirs.append(LEARNING_DB_DIR / folder_name)
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
