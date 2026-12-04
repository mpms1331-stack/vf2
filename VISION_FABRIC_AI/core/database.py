"""
Gerenciamento do banco de dados SQLite local do VISION FABRIC AI.

Armazena:
- Categorias de defeito e códigos de pausa.
- Imagens cadastradas no Laboratório de IA (normais e defeituosas).
- Anotações manuais (caixas delimitadoras normalizadas no padrão YOLO).
- Modelos treinados e métricas reais de validação.
- Configurações de inspeção (persistência automática).
- Histórico completo de ocorrências com filtros e exportação CSV.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.constants import (
    ACTIVE_CATEGORY_IDS,
    CATEGORIES,
    DB_FILE,
    SETTINGS_FILE,
    ensure_directories,
)


DEFAULT_SETTINGS: Dict[str, Any] = {
    "camera_index": 0,
    "camera_width": 1280,
    "camera_height": 720,
    "camera_fps": 30,
    "confidence_threshold": 0.45,
    "consecutive_frames": 3,
    "dedup_cooldown_sec": 4.0,
    "roi_enabled": True,
    "roi_x": 0.10,
    "roi_y": 0.10,
    "roi_w": 0.80,
    "roi_h": 0.80,
    "active_model_path": "",
    "simulate_pause_signal": True,
    "plc_protocol": "SIMULATED",
    "plc_host": "192.168.0.10",
    "plc_port": 502,
    "validation_mode": "notification",
    "observer_enabled": False,
    "observer_sample_every_n": 5,
    "high_conf_audit_rate": 0.05,
}


class DatabaseManager:
    """Camada de acesso segura (thread-safe) ao banco de dados SQLite."""

    def __init__(self, db_path: Path = DB_FILE) -> None:
        ensure_directories()
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_schema()
        self._run_migrations()
        self._seed_categories()
        self._sync_initial_settings()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    is_defect INTEGER NOT NULL,
                    yolo_class_id INTEGER,
                    pause_code TEXT NOT NULL,
                    pause_description TEXT NOT NULL,
                    hex_color TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    filepath TEXT NOT NULL UNIQUE,
                    category_id INTEGER NOT NULL,
                    is_normal INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'import',
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    dhash TEXT NOT NULL DEFAULT '',
                    split TEXT NOT NULL DEFAULT 'unassigned',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (category_id) REFERENCES categories(id)
                );

                CREATE TABLE IF NOT EXISTS annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id INTEGER NOT NULL,
                    category_id INTEGER NOT NULL,
                    x_center REAL NOT NULL,
                    y_center REAL NOT NULL,
                    width REAL NOT NULL,
                    height REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE,
                    FOREIGN KEY (category_id) REFERENCES categories(id)
                );

                CREATE TABLE IF NOT EXISTS trained_models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    weights_path TEXT NOT NULL UNIQUE,
                    epochs INTEGER NOT NULL,
                    imgsz INTEGER NOT NULL,
                    batch_size INTEGER NOT NULL,
                    train_images INTEGER NOT NULL,
                    val_images INTEGER NOT NULL,
                    final_loss REAL,
                    map50 REAL,
                    map50_95 REAL,
                    precision_val REAL,
                    recall_val REAL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS inspection_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS occurrences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    pause_code TEXT NOT NULL,
                    pause_description TEXT NOT NULL,
                    category_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    image_path TEXT NOT NULL DEFAULT '',
                    bbox_json TEXT NOT NULL DEFAULT '[]',
                    model_name TEXT NOT NULL DEFAULT '',
                    pause_simulated INTEGER NOT NULL DEFAULT 1
                );

                CREATE INDEX IF NOT EXISTS idx_occurrences_timestamp ON occurrences(timestamp);
                CREATE INDEX IF NOT EXISTS idx_occurrences_code ON occurrences(pause_code);
                CREATE INDEX IF NOT EXISTS idx_occurrences_category ON occurrences(category_name);
                CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotations(image_id);
                """
            )

    def _run_migrations(self) -> None:
        """
        Executa migrações incrementais e não destrutivas da versão 0.2.0.
        Preserva 100% dos registros criados na versão 0.1.0.
        """
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                r["version"]
                for r in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }

            if "0.2.0_continuous_learning" not in applied:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        started_at TEXT NOT NULL,
                        ended_at TEXT,
                        model_generation TEXT NOT NULL DEFAULT '',
                        frames_analyzed INTEGER NOT NULL DEFAULT 0,
                        defects_found INTEGER NOT NULL DEFAULT 0,
                        occurrences_count INTEGER NOT NULL DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS detection_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        inspection_id INTEGER,
                        occurrence_id INTEGER,
                        timestamp TEXT NOT NULL,
                        pause_code TEXT NOT NULL,
                        predicted_category TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        bbox_json TEXT NOT NULL DEFAULT '{}',
                        original_image_path TEXT NOT NULL,
                        crop_image_path TEXT NOT NULL DEFAULT '',
                        model_version TEXT NOT NULL DEFAULT '',
                        dhash TEXT NOT NULL DEFAULT '',
                        validation_status TEXT NOT NULL DEFAULT 'pending',
                        validated_category TEXT,
                        learning_priority REAL NOT NULL DEFAULT 50.0,
                        priority_level TEXT NOT NULL DEFAULT 'MÉDIA',
                        priority_reasons_json TEXT NOT NULL DEFAULT '[]',
                        is_audit_sample INTEGER NOT NULL DEFAULT 0,
                        FOREIGN KEY (inspection_id) REFERENCES inspections(id),
                        FOREIGN KEY (occurrence_id) REFERENCES occurrences(id)
                    );

                    CREATE TABLE IF NOT EXISTS human_feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id INTEGER NOT NULL,
                        decision TEXT NOT NULL,
                        validated_category TEXT,
                        corrected_bbox_json TEXT,
                        operator_notes TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (event_id) REFERENCES detection_events(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS learning_samples (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id INTEGER UNIQUE,
                        source_type TEXT NOT NULL,
                        original_image_path TEXT NOT NULL,
                        crop_image_path TEXT NOT NULL DEFAULT '',
                        predicted_category TEXT NOT NULL,
                        validated_category TEXT NOT NULL,
                        is_normal INTEGER NOT NULL DEFAULT 0,
                        bbox_json TEXT NOT NULL DEFAULT '{}',
                        original_confidence REAL NOT NULL DEFAULT 0.0,
                        validation_result TEXT NOT NULL,
                        model_version TEXT NOT NULL DEFAULT '',
                        dhash TEXT NOT NULL DEFAULT '',
                        learning_folder TEXT NOT NULL,
                        split TEXT NOT NULL DEFAULT 'unassigned',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (event_id) REFERENCES detection_events(id)
                    );

                    CREATE TABLE IF NOT EXISTS model_generations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        generation_name TEXT NOT NULL UNIQUE,
                        parent_model TEXT NOT NULL,
                        training_date TEXT NOT NULL,
                        total_images INTEGER NOT NULL DEFAULT 0,
                        class_distribution_json TEXT NOT NULL DEFAULT '{}',
                        epochs INTEGER NOT NULL DEFAULT 0,
                        train_metrics_json TEXT NOT NULL DEFAULT '{}',
                        val_metrics_json TEXT NOT NULL DEFAULT '{}',
                        test_metrics_json TEXT NOT NULL DEFAULT '{}',
                        per_class_metrics_json TEXT NOT NULL DEFAULT '{}',
                        weights_path TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'candidate',
                        notes TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS training_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        generation_id INTEGER,
                        base_model TEXT NOT NULL,
                        epochs INTEGER NOT NULL,
                        imgsz INTEGER NOT NULL,
                        batch_size INTEGER NOT NULL,
                        train_images INTEGER NOT NULL DEFAULT 0,
                        val_images INTEGER NOT NULL DEFAULT 0,
                        test_images INTEGER NOT NULL DEFAULT 0,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        status TEXT NOT NULL DEFAULT 'running',
                        log_summary TEXT NOT NULL DEFAULT '',
                        FOREIGN KEY (generation_id) REFERENCES model_generations(id)
                    );

                    CREATE TABLE IF NOT EXISTS model_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        training_run_id INTEGER NOT NULL,
                        epoch INTEGER NOT NULL,
                        train_loss REAL,
                        val_loss REAL,
                        precision_val REAL,
                        recall_val REAL,
                        map50 REAL,
                        map50_95 REAL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (training_run_id) REFERENCES training_runs(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS model_versions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        generation_id INTEGER NOT NULL,
                        version_tag TEXT NOT NULL,
                        action TEXT NOT NULL,
                        operator_name TEXT NOT NULL DEFAULT 'Operador',
                        notes TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (generation_id) REFERENCES model_generations(id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_events_status ON detection_events(validation_status);
                    CREATE INDEX IF NOT EXISTS idx_events_priority ON detection_events(learning_priority DESC);
                    CREATE INDEX IF NOT EXISTS idx_events_code ON detection_events(pause_code);
                    CREATE INDEX IF NOT EXISTS idx_learning_cat ON learning_samples(validated_category);
                    CREATE INDEX IF NOT EXISTS idx_metrics_run ON model_metrics(training_run_id, epoch);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    ("0.2.0_continuous_learning", datetime.now().isoformat(timespec="seconds")),
                )

            if "2.2.0_two_class_inspection" not in applied:
                # Migração não-destrutiva: preserva categorias legadas para integridade de FKs históricas,
                # mas desativa seus yolo_class_id e atualiza 000 Normal, 001 Rasgo (yolo=0) e 002 Deformação (yolo=1).
                active_ids_sql = ",".join(str(cid) for cid in sorted(ACTIVE_CATEGORY_IDS))
                conn.execute(
                    f"UPDATE categories SET yolo_class_id = NULL WHERE id NOT IN ({active_ids_sql})"
                )
                for cat in CATEGORIES:
                    conn.execute(
                        """
                        INSERT INTO categories
                            (id, name, is_defect, yolo_class_id, pause_code, pause_description, hex_color)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            name = excluded.name,
                            is_defect = excluded.is_defect,
                            yolo_class_id = excluded.yolo_class_id,
                            pause_code = excluded.pause_code,
                            pause_description = excluded.pause_description,
                            hex_color = excluded.hex_color
                        """,
                        (
                            cat["id"],
                            cat["name"],
                            1 if cat["is_defect"] else 0,
                            cat["yolo_class_id"],
                            cat["pause_code"],
                            cat["pause_description"],
                            cat["hex_color"],
                        ),
                    )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    ("2.2.0_two_class_inspection", datetime.now().isoformat(timespec="seconds")),
                )

    def _seed_categories(self) -> None:
        with self._lock, self._connect() as conn:
            for cat in CATEGORIES:
                conn.execute(
                    """
                    INSERT INTO categories
                        (id, name, is_defect, yolo_class_id, pause_code, pause_description, hex_color)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name = excluded.name,
                        is_defect = excluded.is_defect,
                        yolo_class_id = excluded.yolo_class_id,
                        pause_code = excluded.pause_code,
                        pause_description = excluded.pause_description,
                        hex_color = excluded.hex_color
                    """,
                    (
                        cat["id"],
                        cat["name"],
                        1 if cat["is_defect"] else 0,
                        cat["yolo_class_id"],
                        cat["pause_code"],
                        cat["pause_description"],
                        cat["hex_color"],
                    ),
                )

    def _sync_initial_settings(self) -> None:
        """Carrega configurações de settings.json caso o banco ainda esteja vazio."""
        file_settings: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        if SETTINGS_FILE.exists():
            try:
                loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    file_settings.update(loaded)
            except Exception:
                pass

        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            for key, value in file_settings.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO inspection_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, json.dumps(value), now),
                )

    # ------------------------------------------------------------------
    # Configurações de Inspeção
    # ------------------------------------------------------------------
    def get_settings(self) -> Dict[str, Any]:
        settings = dict(DEFAULT_SETTINGS)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM inspection_settings").fetchall()
            for row in rows:
                try:
                    settings[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    settings[row["key"]] = row["value"]
        return settings

    def save_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Persiste configurações tanto no SQLite quanto em config/settings.json."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO inspection_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), now),
                )
        full_settings = self.get_settings()
        try:
            SETTINGS_FILE.write_text(
                json.dumps(full_settings, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
        return full_settings

    # ------------------------------------------------------------------
    # Categorias
    # ------------------------------------------------------------------
    def get_categories(self, active_only: bool = True) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if active_only:
                placeholders = ",".join("?" for _ in ACTIVE_CATEGORY_IDS)
                rows = conn.execute(
                    f"SELECT * FROM categories WHERE id IN ({placeholders}) ORDER BY id ASC",
                    tuple(sorted(ACTIVE_CATEGORY_IDS)),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM categories ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Imagens do Laboratório de IA
    # ------------------------------------------------------------------
    def add_image(
        self,
        filename: str,
        filepath: str,
        category_id: int,
        is_normal: bool,
        source: str,
        width: int,
        height: int,
        dhash: str,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO images
                    (filename, filepath, category_id, is_normal, source, width, height, dhash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    filepath,
                    category_id,
                    1 if is_normal else 0,
                    source,
                    width,
                    height,
                    dhash,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_images(
        self,
        category_id: Optional[int] = None,
        normal_filter: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT
                i.*,
                c.name AS category_name,
                c.hex_color AS category_color,
                (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id) AS annotation_count
            FROM images i
            JOIN categories c ON c.id = i.category_id
            WHERE 1=1
        """
        params: List[Any] = []
        if category_id is not None:
            query += " AND i.category_id = ?"
            params.append(category_id)
        if normal_filter is not None:
            query += " AND i.is_normal = ?"
            params.append(1 if normal_filter else 0)
        query += " ORDER BY i.id DESC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_image_category(self, image_id: int, category_id: int, is_normal: bool) -> None:
        """Atualiza categoria da imagem. Se marcada como Normal, remove caixas de defeito."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE images SET category_id = ?, is_normal = ? WHERE id = ?",
                (category_id, 1 if is_normal else 0, image_id),
            )
            if is_normal:
                conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))

    def update_image_split(self, image_id: int, split: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE images SET split = ? WHERE id = ?", (split, image_id))

    def delete_image(self, image_id: int) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT filepath FROM images WHERE id = ?", (image_id,)).fetchone()
            if not row:
                return None
            filepath = row["filepath"]
            conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            return filepath

    def get_category_counts(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            placeholders = ",".join("?" for _ in ACTIVE_CATEGORY_IDS)
            rows = conn.execute(
                f"""
                SELECT
                    c.id,
                    c.name,
                    c.is_defect,
                    c.hex_color,
                    COUNT(i.id) AS total_images
                FROM categories c
                LEFT JOIN images i ON i.category_id = c.id
                WHERE c.id IN ({placeholders})
                GROUP BY c.id
                ORDER BY c.id ASC
                """,
                tuple(sorted(ACTIVE_CATEGORY_IDS)),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Anotações Manuais (Padrão YOLO normalizado 0..1)
    # ------------------------------------------------------------------
    def get_annotations(self, image_id: int) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, c.name AS category_name, c.yolo_class_id, c.hex_color
                FROM annotations a
                JOIN categories c ON c.id = a.category_id
                WHERE a.image_id = ?
                ORDER BY a.id ASC
                """,
                (image_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def replace_annotations(self, image_id: int, boxes: List[Dict[str, Any]]) -> None:
        """Substitui todas as caixas delimitadoras de uma imagem defeituosa."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            img = conn.execute("SELECT is_normal FROM images WHERE id = ?", (image_id,)).fetchone()
            if img and img["is_normal"] == 1:
                # Regra de negócio: imagens normais nunca recebem caixas de defeito
                conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
                return

            conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            for box in boxes:
                conn.execute(
                    """
                    INSERT INTO annotations
                        (image_id, category_id, x_center, y_center, width, height, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        int(box["category_id"]),
                        float(box["x_center"]),
                        float(box["y_center"]),
                        float(box["width"]),
                        float(box["height"]),
                        now,
                    ),
                )

    def count_total_annotations(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM annotations").fetchone()
            return int(row["total"]) if row else 0

    # ------------------------------------------------------------------
    # Modelos Treinados
    # ------------------------------------------------------------------
    def register_model(
        self,
        name: str,
        base_model: str,
        weights_path: str,
        epochs: int,
        imgsz: int,
        batch_size: int,
        train_images: int,
        val_images: int,
        final_loss: Optional[float],
        map50: Optional[float],
        map50_95: Optional[float],
        precision_val: Optional[float],
        recall_val: Optional[float],
        set_active: bool = True,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            if set_active:
                conn.execute("UPDATE trained_models SET is_active = 0")
            cursor = conn.execute(
                """
                INSERT INTO trained_models
                    (name, base_model, weights_path, epochs, imgsz, batch_size,
                     train_images, val_images, final_loss, map50, map50_95,
                     precision_val, recall_val, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    base_model,
                    weights_path,
                    epochs,
                    imgsz,
                    batch_size,
                    train_images,
                    val_images,
                    final_loss,
                    map50,
                    map50_95,
                    precision_val,
                    recall_val,
                    now,
                    1 if set_active else 0,
                ),
            )
            model_id = int(cursor.lastrowid)
        if set_active:
            self.save_settings({"active_model_path": weights_path})
        return model_id

    def get_trained_models(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trained_models ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def set_active_model(self, model_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trained_models WHERE id = ?", (model_id,)
            ).fetchone()
            if not row:
                return None
            conn.execute("UPDATE trained_models SET is_active = 0")
            conn.execute("UPDATE trained_models SET is_active = 1 WHERE id = ?", (model_id,))
            model = dict(row)
        self.save_settings({"active_model_path": model["weights_path"]})
        return model

    # ------------------------------------------------------------------
    # Histórico de Ocorrências e Exportação CSV
    # ------------------------------------------------------------------
    def log_occurrence(
        self,
        pause_code: str,
        pause_description: str,
        category_name: str,
        confidence: float,
        image_path: str,
        bbox: List[int],
        model_name: str,
        pause_simulated: bool = True,
    ) -> Dict[str, Any]:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO occurrences
                    (timestamp, pause_code, pause_description, category_name,
                     confidence, image_path, bbox_json, model_name, pause_simulated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    pause_code,
                    pause_description,
                    category_name,
                    float(confidence),
                    image_path,
                    json.dumps(bbox),
                    model_name,
                    1 if pause_simulated else 0,
                ),
            )
            occ_id = int(cursor.lastrowid)
        return {
            "id": occ_id,
            "timestamp": timestamp,
            "pause_code": pause_code,
            "pause_description": pause_description,
            "category_name": category_name,
            "confidence": float(confidence),
            "image_path": image_path,
            "bbox": bbox,
            "model_name": model_name,
            "pause_simulated": pause_simulated,
        }

    def get_occurrences(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        category_name: Optional[str] = None,
        pause_code: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM occurrences WHERE 1=1"
        params: List[Any] = []

        if date_from:
            query += " AND substr(timestamp, 1, 10) >= ?"
            params.append(date_from)
        if date_to:
            query += " AND substr(timestamp, 1, 10) <= ?"
            params.append(date_to)
        if category_name and category_name != "Todas":
            query += " AND category_name = ?"
            params.append(category_name)
        if pause_code and pause_code != "Todos":
            query += " AND pause_code = ?"
            params.append(pause_code)

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def export_occurrences_csv(
        self,
        destination_path: Path,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        category_name: Optional[str] = None,
        pause_code: Optional[str] = None,
    ) -> int:
        rows = self.get_occurrences(
            date_from=date_from,
            date_to=date_to,
            category_name=category_name,
            pause_code=pause_code,
            limit=50000,
        )
        headers = [
            "ID",
            "Data_Horario",
            "Codigo_Pausa",
            "Descricao_Pausa",
            "Categoria",
            "Confianca",
            "Modelo",
            "Sinal_Simulado",
            "Imagem_Ocorrencia",
        ]
        with open(destination_path, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile, delimiter=";")
            writer.writerow(headers)
            for row in rows:
                writer.writerow(
                    [
                        row["id"],
                        row["timestamp"],
                        row["pause_code"],
                        row["pause_description"],
                        row["category_name"],
                        f"{row['confidence']:.4f}",
                        row["model_name"],
                        "SIM" if row["pause_simulated"] else "NAO",
                        row["image_path"],
                    ]
                )
        return len(rows)

    # ------------------------------------------------------------------
    # v0.2.0 — Sessões de Inspeção (Inspections)
    # ------------------------------------------------------------------
    def start_inspection_session(
        self,
        model_generation: str = "",
        model_name: str = "",
        camera_index: int = 0,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        gen_label = model_generation or model_name or f"cam_{camera_index}"
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO inspections (started_at, model_generation) VALUES (?, ?)",
                (now, gen_label),
            )
            return int(cur.lastrowid)

    def end_inspection_session(
        self,
        inspection_id: int,
        frames_analyzed: int,
        defects_found: int,
        occurrences_count: int,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE inspections
                SET ended_at = ?, frames_analyzed = ?, defects_found = ?, occurrences_count = ?
                WHERE id = ?
                """,
                (now, frames_analyzed, defects_found, occurrences_count, inspection_id),
            )

    # ------------------------------------------------------------------
    # v0.2.0 — Eventos de Detecção e Feedback Humano (Validation Center)
    # ------------------------------------------------------------------
    def create_detection_event(
        self,
        inspection_id: Optional[int],
        occurrence_id: Optional[int],
        pause_code: str,
        predicted_category: str,
        confidence: float,
        bbox_norm: Dict[str, Any],
        original_image_path: str,
        crop_image_path: str,
        model_version: str,
        dhash: str,
        learning_priority: float,
        priority_level: str,
        priority_reasons: List[str],
        is_audit_sample: bool = False,
    ) -> Dict[str, Any]:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detection_events (
                    inspection_id, occurrence_id, timestamp, pause_code,
                    predicted_category, confidence, bbox_json,
                    original_image_path, crop_image_path, model_version, dhash,
                    validation_status, learning_priority, priority_level,
                    priority_reasons_json, is_audit_sample
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    occurrence_id,
                    timestamp,
                    pause_code,
                    predicted_category,
                    float(confidence),
                    json.dumps(bbox_norm),
                    original_image_path,
                    crop_image_path,
                    model_version,
                    dhash,
                    float(learning_priority),
                    priority_level,
                    json.dumps(priority_reasons, ensure_ascii=False),
                    1 if is_audit_sample else 0,
                ),
            )
            event_id = int(cur.lastrowid)
        return self.get_detection_event(event_id) or {"id": event_id}

    def get_detection_event(self, event_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_events WHERE id = ?", (event_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_detection_event_by_occurrence(self, occurrence_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_events WHERE occurrence_id = ? ORDER BY id DESC LIMIT 1",
                (occurrence_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_detection_events(
        self,
        status: Optional[str] = None,
        category: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None,
        order_by_priority: bool = True,
        limit: int = 300,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM detection_events WHERE 1=1"
        params: List[Any] = []
        if status and status != "Todos":
            query += " AND validation_status = ?"
            params.append(status)
        if category and category != "Todas":
            query += " AND (predicted_category = ? OR validated_category = ?)"
            params.extend([category, category])
        if date_from:
            query += " AND substr(timestamp, 1, 10) >= ?"
            params.append(date_from)
        if date_to:
            query += " AND substr(timestamp, 1, 10) <= ?"
            params.append(date_to)
        if min_confidence is not None:
            query += " AND confidence >= ?"
            params.append(float(min_confidence))
        if max_confidence is not None:
            query += " AND confidence <= ?"
            params.append(float(max_confidence))

        if order_by_priority:
            query += " ORDER BY CASE WHEN validation_status = 'pending' THEN 0 ELSE 1 END, learning_priority DESC, id DESC"
        else:
            query += " ORDER BY id DESC"
        query += " LIMIT ?"
        params.append(int(limit))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def record_human_feedback(
        self,
        event_id: int,
        decision: str,
        validated_category: Optional[str],
        corrected_bbox: Optional[Dict[str, Any]],
        operator_notes: str = "",
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO human_feedback
                    (event_id, decision, validated_category, corrected_bbox_json, operator_notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    decision,
                    validated_category,
                    json.dumps(corrected_bbox) if corrected_bbox is not None else None,
                    operator_notes,
                    now,
                ),
            )
            new_status = "pending" if decision == "unsure" else decision
            conn.execute(
                """
                UPDATE detection_events
                SET validation_status = ?,
                    validated_category = ?,
                    bbox_json = COALESCE(?, bbox_json)
                WHERE id = ?
                """,
                (
                    new_status,
                    validated_category,
                    json.dumps(corrected_bbox) if corrected_bbox else None,
                    event_id,
                ),
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # v0.2.0 — Base de Aprendizagem Contínua (LearningSamples & Estatísticas)
    # ------------------------------------------------------------------
    def upsert_learning_sample(
        self,
        event_id: int,
        source_type: str,
        original_image_path: str,
        crop_image_path: str,
        predicted_category: str,
        validated_category: str,
        is_normal: bool,
        bbox_norm: Dict[str, Any],
        original_confidence: float,
        validation_result: str,
        model_version: str,
        dhash: str,
        learning_folder: str,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_samples (
                    event_id, source_type, original_image_path, crop_image_path,
                    predicted_category, validated_category, is_normal, bbox_json,
                    original_confidence, validation_result, model_version, dhash,
                    learning_folder, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    source_type = excluded.source_type,
                    original_image_path = excluded.original_image_path,
                    validated_category = excluded.validated_category,
                    is_normal = excluded.is_normal,
                    bbox_json = excluded.bbox_json,
                    validation_result = excluded.validation_result,
                    learning_folder = excluded.learning_folder
                """,
                (
                    event_id,
                    source_type,
                    original_image_path,
                    crop_image_path,
                    predicted_category,
                    validated_category,
                    1 if is_normal else 0,
                    json.dumps(bbox_norm),
                    float(original_confidence),
                    validation_result,
                    model_version,
                    dhash,
                    learning_folder,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM learning_samples WHERE event_id = ?", (event_id,)
            ).fetchone()
            return int(row["id"])

    def get_learning_samples(
        self,
        validated_category: Optional[str] = None,
        validation_result: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM learning_samples WHERE 1=1"
        params: List[Any] = []
        if validated_category and validated_category != "Todas":
            query += " AND validated_category = ?"
            params.append(validated_category)
        if validation_result and validation_result != "Todos":
            query += " AND validation_result = ?"
            params.append(validation_result)
        query += " ORDER BY id DESC"
        with self._lock, self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def update_learning_sample_split(self, sample_id: int, split: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE learning_samples SET split = ? WHERE id = ?", (split, sample_id)
            )

    def get_validated_learning_hashes(self) -> List[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT dhash FROM learning_samples WHERE dhash != ''"
            ).fetchall()
            return [r["dhash"] for r in rows]

    def get_learning_category_counts(self) -> Dict[str, int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT validated_category, COUNT(*) AS cnt FROM learning_samples GROUP BY validated_category"
            ).fetchall()
            return {r["validated_category"]: int(r["cnt"]) for r in rows}

    def get_category_error_rates(self) -> Dict[str, float]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    predicted_category,
                    COUNT(*) AS total,
                    SUM(CASE WHEN validation_result != 'approved' THEN 1 ELSE 0 END) AS errors
                FROM learning_samples
                GROUP BY predicted_category
                """
            ).fetchall()
            return {
                r["predicted_category"]: (r["errors"] / r["total"]) if r["total"] else 0.0
                for r in rows
            }

    def get_learning_statistics(self) -> Dict[str, Any]:
        """Calcula estatísticas reais do sistema de aprendizado contínuo (zero dados fictícios)."""
        with self._lock, self._connect() as conn:
            samples = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM learning_samples ORDER BY id ASC"
                ).fetchall()
            ]
            pending_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM detection_events WHERE validation_status = 'pending'"
                ).fetchone()["c"]
            )

        total_validated = len(samples)
        ai_hits = sum(1 for s in samples if s["validation_result"] == "approved")
        false_positives = sum(1 for s in samples if s["validated_category"] == "Normal" and s["predicted_category"] != "Normal")
        reclassified_defects = sum(
            1
            for s in samples
            if s["validation_result"] == "corrected" and s["validated_category"] != "Normal"
        )
        # Falsos negativos identificados (quando previsto Normal mas corrigido para defeito)
        false_negatives = sum(
            1
            for s in samples
            if s["predicted_category"] == "Normal" and s["validated_category"] != "Normal"
        )

        corrections_by_class: Dict[str, int] = {}
        examples_by_category: Dict[str, int] = {}
        predicted_totals: Dict[str, int] = {}
        predicted_errors: Dict[str, int] = {}

        accuracy_evolution: List[Dict[str, Any]] = []
        running_hits = 0

        for idx, s in enumerate(samples, start=1):
            val_cat = s["validated_category"]
            pred_cat = s["predicted_category"]
            examples_by_category[val_cat] = examples_by_category.get(val_cat, 0) + 1
            predicted_totals[pred_cat] = predicted_totals.get(pred_cat, 0) + 1

            is_hit = s["validation_result"] == "approved"
            if is_hit:
                running_hits += 1
            else:
                corrections_by_class[pred_cat] = corrections_by_class.get(pred_cat, 0) + 1
                predicted_errors[pred_cat] = predicted_errors.get(pred_cat, 0) + 1

            # Registra pontos de evolução real da taxa de acerto
            if idx == len(samples) or idx % max(1, len(samples) // 15) == 0:
                accuracy_evolution.append(
                    {
                        "sample_index": idx,
                        "accuracy": round(running_hits / idx, 4),
                        "date": s["created_at"][:10],
                    }
                )

        hardest_categories = sorted(
            [
                {
                    "category": cat,
                    "total": total,
                    "errors": predicted_errors.get(cat, 0),
                    "error_rate": round(predicted_errors.get(cat, 0) / total, 4) if total else 0.0,
                }
                for cat, total in predicted_totals.items()
            ],
            key=lambda x: (-x["error_rate"], -x["errors"]),
        )

        return {
            "total_validated": total_validated,
            "pending_review": pending_count,
            "ai_hits": ai_hits,
            "false_positives": false_positives,
            "reclassified_defects": reclassified_defects,
            "false_negatives": false_negatives,
            "hit_rate": round(ai_hits / total_validated, 4) if total_validated > 0 else 0.0,
            "corrections_by_class": corrections_by_class,
            "examples_by_category": examples_by_category,
            "accuracy_evolution": accuracy_evolution,
            "hardest_categories": hardest_categories,
        }

    # ------------------------------------------------------------------
    # v0.2.0 — Gerações de Modelos, TrainingRuns e Métricas por Época
    # ------------------------------------------------------------------
    def create_training_run(
        self,
        base_model: str,
        epochs: int,
        imgsz: int,
        batch_size: int,
        train_images: int,
        val_images: int,
        test_images: int,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO training_runs
                    (base_model, epochs, imgsz, batch_size, train_images, val_images, test_images, started_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running')
                """,
                (base_model, epochs, imgsz, batch_size, train_images, val_images, test_images, now),
            )
            return int(cur.lastrowid)

    def add_epoch_metric(
        self,
        training_run_id: int,
        epoch: int,
        train_loss: Optional[float],
        val_loss: Optional[float],
        precision_val: Optional[float],
        recall_val: Optional[float],
        map50: Optional[float],
        map50_95: Optional[float],
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_metrics
                    (training_run_id, epoch, train_loss, val_loss, precision_val, recall_val, map50, map50_95, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    training_run_id,
                    epoch,
                    train_loss,
                    val_loss,
                    precision_val,
                    recall_val,
                    map50,
                    map50_95,
                    now,
                ),
            )

    def finish_training_run(
        self,
        training_run_id: int,
        status: str,
        generation_id: Optional[int] = None,
        log_summary: str = "",
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE training_runs
                SET finished_at = ?, status = ?, generation_id = COALESCE(?, generation_id), log_summary = ?
                WHERE id = ?
                """,
                (now, status, generation_id, log_summary, training_run_id),
            )

    def get_training_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tr.*, mg.generation_name
                FROM training_runs tr
                LEFT JOIN model_generations mg ON mg.id = tr.generation_id
                ORDER BY tr.id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run_metrics(self, training_run_id: int) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_metrics WHERE training_run_id = ? ORDER BY epoch ASC",
                (training_run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_model_generation(
        self,
        generation_name: str,
        parent_model: str,
        total_images: int,
        class_distribution: Dict[str, int],
        epochs: int,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
        test_metrics: Dict[str, Any],
        per_class_metrics: Dict[str, float],
        weights_path: str,
        status: str = "candidate",
        notes: str = "",
    ) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_generations (
                    generation_name, parent_model, training_date, total_images,
                    class_distribution_json, epochs, train_metrics_json, val_metrics_json,
                    test_metrics_json, per_class_metrics_json, weights_path, status, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    generation_name,
                    parent_model,
                    now,
                    int(total_images),
                    json.dumps(class_distribution, ensure_ascii=False),
                    int(epochs),
                    json.dumps(train_metrics),
                    json.dumps(val_metrics),
                    json.dumps(test_metrics),
                    json.dumps(per_class_metrics, ensure_ascii=False),
                    weights_path,
                    status,
                    notes,
                ),
            )
            gen_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO model_versions (generation_id, version_tag, action, operator_name, notes, created_at)
                VALUES (?, ?, 'created', 'Sistema', ?, ?)
                """,
                (gen_id, generation_name, notes or "Geração treinada (aguardando aprovação)", now),
            )
            return gen_id

    @staticmethod
    def _hydrate_generation(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for field_name, target in [
            ("class_distribution_json", "class_distribution"),
            ("train_metrics_json", "train_metrics"),
            ("val_metrics_json", "val_metrics"),
            ("test_metrics_json", "test_metrics"),
            ("per_class_metrics_json", "per_class_metrics"),
        ]:
            try:
                d[target] = json.loads(d.get(field_name) or "{}")
            except json.JSONDecodeError:
                d[target] = {}
        return d

    def get_model_generations(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_generations ORDER BY id DESC"
            ).fetchall()
            return [self._hydrate_generation(r) for r in rows]

    def get_model_generation(self, generation_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_generations WHERE id = ?", (generation_id,)
            ).fetchone()
            return self._hydrate_generation(row) if row else None

    def get_production_generation(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_generations WHERE status = 'production' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return self._hydrate_generation(row) if row else None

    def update_generation_status(self, generation_id: int, status: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE model_generations SET status = ? WHERE id = ?",
                (status, generation_id),
            )

    def promote_generation(
        self,
        generation_id: int,
        promoted_by: str = "Operador",
        notes: str = "",
    ) -> Dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE model_generations SET status = 'archived' WHERE status = 'production'"
            )
            conn.execute(
                "UPDATE model_generations SET status = 'production' WHERE id = ?",
                (generation_id,),
            )
            gen = self._hydrate_generation(
                conn.execute("SELECT * FROM model_generations WHERE id = ?", (generation_id,)).fetchone()
            )
            conn.execute(
                """
                INSERT INTO model_versions (generation_id, version_tag, action, operator_name, notes, created_at)
                VALUES (?, ?, 'promoted', ?, ?, ?)
                """,
                (generation_id, gen["generation_name"], promoted_by, notes, now),
            )
        self.save_settings({"active_model_path": gen["weights_path"]})
        return gen

    def rollback_generation(
        self,
        generation_id: int,
        operator_name: str = "Operador",
        reason: str = "",
    ) -> Dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE model_generations SET status = 'archived' WHERE status = 'production'"
            )
            conn.execute(
                "UPDATE model_generations SET status = 'production' WHERE id = ?",
                (generation_id,),
            )
            gen = self._hydrate_generation(
                conn.execute("SELECT * FROM model_generations WHERE id = ?", (generation_id,)).fetchone()
            )
            conn.execute(
                """
                INSERT INTO model_versions (generation_id, version_tag, action, operator_name, notes, created_at)
                VALUES (?, ?, 'rollback', ?, ?, ?)
                """,
                (generation_id, gen["generation_name"], operator_name, reason, now),
            )
        self.save_settings({"active_model_path": gen["weights_path"]})
        return gen

    def get_model_version_audit(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_versions ORDER BY id DESC LIMIT 100"
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # v2.2.0 — Limpeza Completa e Segura da Base de Dados da IA
    # ------------------------------------------------------------------
    def clear_ai_database(self) -> Dict[str, int]:
        """
        Remove todos os registros de treinamento, imagens, anotações, fotos de validação,
        base de aprendizagem, gerações de modelo, métricas e ocorrências do banco SQLite.
        Preserva a tabela `categories`, `schema_migrations` e as configurações operacionais
        de câmera/ROI/CLP (apenas redefinindo `active_model_path` para vazio).
        """
        tables_to_clear = [
            "annotations",
            "images",
            "human_feedback",
            "learning_samples",
            "detection_events",
            "occurrences",
            "inspections",
            "model_metrics",
            "training_runs",
            "model_versions",
            "model_generations",
            "trained_models",
        ]
        deleted_counts: Dict[str, int] = {}
        with self._lock, self._connect() as conn:
            for table in tables_to_clear:
                cur = conn.execute(f"DELETE FROM {table}")
                deleted_counts[table] = int(cur.rowcount if cur.rowcount is not None else 0)
        self.save_settings({"active_model_path": ""})
        return deleted_counts


