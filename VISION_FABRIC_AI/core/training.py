"""
Módulo real de treinamento de rede neural com Ultralytics YOLO e PyTorch.

Características:
- Execução assíncrona em QThread dedicada para não congelar a interface gráfica.
- Transferência de aprendizado a partir de pesos pré-treinados (yolov8n.pt, yolo11n.pt, etc.).
- Callbacks reais por época para reportar progresso, perda (loss) e métricas de validação
  (mAP50, mAP50-95, Precisão e Revocação) sem inventar nenhum valor.
- Suporte a interrupção segura durante o treinamento.
- Armazenamento versionado dos pesos finais (.pt) na pasta models/ e registro no SQLite.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QThread, Signal

from config.constants import MODELS_DIR, YOLO_DEFECT_CLASSES, ensure_directories
from core.database import DatabaseManager
from core.dataset_manager import DatasetManager
from core.model_generations import ModelGenerationsManager


class TrainingWorker(QThread):
    """Thread de treinamento real da rede neural YOLO."""

    progress_updated = Signal(int, int, dict)  # (epoca_atual, total_epocas, metricas_dict)
    log_message = Signal(str)
    training_finished = Signal(dict)           # metadados reais do modelo salvo
    training_failed = Signal(str)

    def __init__(
        self,
        db: DatabaseManager,
        base_model: str = "yolov8n.pt",
        epochs: int = 30,
        imgsz: int = 640,
        batch_size: int = 8,
        model_label: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.base_model = base_model
        self.epochs = max(1, int(epochs))
        self.imgsz = int(imgsz)
        self.batch_size = max(1, int(batch_size))
        self.model_label = model_label.strip()
        self._stop_requested = False

    def request_stop(self) -> None:
        """Solicita interrupção controlada ao final do passo/época atual."""
        self._stop_requested = True
        self.log_message.emit("Solicitação de interrupção recebida. Finalizando época atual com segurança...")

    def run(self) -> None:
        ensure_directories()
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            self.training_failed.emit(
                f"Dependências de IA não instaladas (PyTorch/Ultralytics): {exc}. "
                "Execute scripts\\install.bat para instalar o ambiente."
            )
            return

        dataset_manager = DatasetManager(self.db)
        try:
            self.log_message.emit("Validando dataset e organizando divisão 70% treino / 20% validação / 10% teste...")
            prep = dataset_manager.prepare_yolo_dataset()
        except Exception as exc:
            self.training_failed.emit(str(exc))
            return

        yaml_path = str(prep["yaml_path"])
        train_count = int(prep["train_count"])
        val_count = int(prep["val_count"])
        test_count = int(prep["test_count"])
        class_distribution = dict(prep.get("class_distribution") or {})

        gen_manager = ModelGenerationsManager(self.db)
        generation_name = gen_manager.next_generation_name()
        run_id = self.db.create_training_run(
            base_model=self.base_model,
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch_size=self.batch_size,
            train_images=train_count,
            val_images=val_count,
            test_images=test_count,
        )

        device = "0" if torch.cuda.is_available() else "cpu"
        device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU local"
        self.log_message.emit(
            f"Nova geração preparada: {generation_name} | Dataset: {train_count} treino, {val_count} validação, {test_count} teste."
        )
        self.log_message.emit(
            f"Iniciando transferência de aprendizado ({self.base_model}) em {device_label}..."
        )

        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_gen_slug = generation_name.lower().replace(" ", "_")
        run_name = self.model_label or f"{safe_gen_slug}_{run_stamp}"
        runs_dir = MODELS_DIR / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)

        last_metrics: Dict[str, Optional[float]] = {
            "loss": None,
            "val_loss": None,
            "map50": None,
            "map50_95": None,
            "precision": None,
            "recall": None,
        }

        try:
            model = YOLO(self.base_model)

            def on_fit_epoch_end(trainer) -> None:
                epoch_idx = int(getattr(trainer, "epoch", 0)) + 1

                # Extrai perda real do treinador
                loss_val = None
                loss_items = getattr(trainer, "tloss", None)
                if loss_items is not None:
                    try:
                        loss_val = float(loss_items.sum().item())
                    except Exception:
                        try:
                            loss_val = float(loss_items)
                        except Exception:
                            loss_val = None

                # Extrai métricas reais de validação e val_loss quando disponíveis
                metrics_dict = getattr(trainer, "metrics", {}) or {}
                val_box = metrics_dict.get("val/box_loss")
                val_cls = metrics_dict.get("val/cls_loss")
                val_dfl = metrics_dict.get("val/dfl_loss")
                val_loss_parts = [float(v) for v in (val_box, val_cls, val_dfl) if v is not None]
                val_loss = sum(val_loss_parts) if val_loss_parts else None

                map50 = metrics_dict.get("metrics/mAP50(B)")
                map50_95 = metrics_dict.get("metrics/mAP50-95(B)")
                precision = metrics_dict.get("metrics/precision(B)")
                recall = metrics_dict.get("metrics/recall(B)")

                last_metrics["loss"] = float(loss_val) if loss_val is not None else last_metrics["loss"]
                last_metrics["val_loss"] = float(val_loss) if val_loss is not None else last_metrics["val_loss"]
                last_metrics["map50"] = float(map50) if map50 is not None else last_metrics["map50"]
                last_metrics["map50_95"] = float(map50_95) if map50_95 is not None else last_metrics["map50_95"]
                last_metrics["precision"] = float(precision) if precision is not None else last_metrics["precision"]
                last_metrics["recall"] = float(recall) if recall is not None else last_metrics["recall"]

                self.db.add_epoch_metric(
                    training_run_id=run_id,
                    epoch=epoch_idx,
                    train_loss=last_metrics["loss"],
                    val_loss=last_metrics["val_loss"],
                    precision_val=last_metrics["precision"],
                    recall_val=last_metrics["recall"],
                    map50=last_metrics["map50"],
                    map50_95=last_metrics["map50_95"],
                )

                self.progress_updated.emit(epoch_idx, self.epochs, dict(last_metrics))
                self.log_message.emit(
                    f"Época {epoch_idx}/{self.epochs} | Perda: {last_metrics['loss']:.4f}"
                    if last_metrics["loss"] is not None
                    else f"Época {epoch_idx}/{self.epochs}"
                )

                if self._stop_requested:
                    trainer.stop = True

            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

            model.train(
                data=yaml_path,
                epochs=self.epochs,
                imgsz=self.imgsz,
                batch=self.batch_size,
                device=device,
                project=str(runs_dir),
                name=run_name,
                exist_ok=True,
                workers=0,
                verbose=False,
            )

            weights_dir = runs_dir / run_name / "weights"
            best_weights = weights_dir / "best.pt"
            last_weights = weights_dir / "last.pt"
            source_weights = best_weights if best_weights.exists() else last_weights

            if not source_weights.exists():
                raise FileNotFoundError(
                    "Treinamento encerrado sem geração de arquivo de pesos (.pt)."
                )

            final_weights_path = MODELS_DIR / f"{run_name}.pt"
            shutil.copy2(str(source_weights), str(final_weights_path))

            # Avaliação independente no conjunto de teste (se existir) ou validação
            self.log_message.emit("Executando avaliação independente da nova geração...")
            test_metrics: Dict[str, Optional[float]] = {
                "precision": last_metrics["precision"],
                "recall": last_metrics["recall"],
                "map50": last_metrics["map50"],
                "map50_95": last_metrics["map50_95"],
            }
            per_class_metrics: Dict[str, float] = {}
            try:
                eval_model = YOLO(str(final_weights_path))
                eval_split = "test" if test_count > 0 else "val"
                eval_res = eval_model.val(data=yaml_path, split=eval_split, device=device, verbose=False)
                box_metrics = getattr(eval_res, "box", None)
                if box_metrics is not None:
                    test_metrics["precision"] = float(getattr(box_metrics, "mp", last_metrics["precision"] or 0.0))
                    test_metrics["recall"] = float(getattr(box_metrics, "mr", last_metrics["recall"] or 0.0))
                    test_metrics["map50"] = float(getattr(box_metrics, "map50", last_metrics["map50"] or 0.0))
                    test_metrics["map50_95"] = float(getattr(box_metrics, "map", last_metrics["map50_95"] or 0.0))
                    ap50_per_cls = getattr(box_metrics, "ap50", None)
                    ap_cls_idx = getattr(box_metrics, "ap_class_index", None)
                    if ap50_per_cls is not None and ap_cls_idx is not None:
                        for c_idx, score in zip(ap_cls_idx, ap50_per_cls):
                            cname = YOLO_DEFECT_CLASSES.get(int(c_idx), f"Classe {int(c_idx)}")
                            per_class_metrics[cname] = round(float(score), 4)
            except Exception as eval_exc:
                self.log_message.emit(f"Aviso na avaliação independente: {eval_exc}")

            # Registra na tabela legada trained_models SEM substituir produção automaticamente
            has_existing_prod = self.db.get_production_generation() is not None
            model_id = self.db.register_model(
                name=generation_name,
                base_model=self.base_model,
                weights_path=str(final_weights_path),
                epochs=self.epochs,
                imgsz=self.imgsz,
                batch_size=self.batch_size,
                train_images=train_count,
                val_images=val_count,
                final_loss=last_metrics["loss"],
                map50=test_metrics["map50"],
                map50_95=test_metrics["map50_95"],
                precision_val=test_metrics["precision"],
                recall_val=test_metrics["recall"],
                set_active=False,
            )

            gen_id = self.db.create_model_generation(
                generation_name=generation_name,
                parent_model=self.base_model,
                total_images=train_count + val_count + test_count,
                class_distribution=class_distribution,
                epochs=self.epochs,
                train_metrics={"loss": last_metrics["loss"]},
                val_metrics={
                    "val_loss": last_metrics["val_loss"],
                    "precision": last_metrics["precision"],
                    "recall": last_metrics["recall"],
                    "map50": last_metrics["map50"],
                    "map50_95": last_metrics["map50_95"],
                },
                test_metrics=test_metrics,
                per_class_metrics=per_class_metrics,
                weights_path=str(final_weights_path),
                status="candidate",
                notes="Geração candidata — aguardando avaliação e aprovação do operador em MODEL GENERATIONS.",
            )

            eval_report = gen_manager.evaluate_candidate_against_production(gen_id)
            self.db.finish_training_run(
                training_run_id=run_id,
                status="interrupted" if self._stop_requested else "completed",
                generation_id=gen_id,
                log_summary=eval_report["verdict"],
            )

            self.log_message.emit(
                f"{generation_name} salva em {final_weights_path}. {eval_report['verdict']}"
            )
            if has_existing_prod:
                self.log_message.emit(
                    "O modelo em produção NÃO foi substituído automaticamente. Acesse MODEL GENERATIONS para comparar e aprovar."
                )

            self.training_finished.emit(
                {
                    "id": model_id,
                    "generation_id": gen_id,
                    "name": generation_name,
                    "weights_path": str(final_weights_path),
                    "metrics": test_metrics,
                    "eval_report": eval_report,
                    "interrupted": self._stop_requested,
                }
            )
        except Exception as exc:
            self.db.finish_training_run(
                training_run_id=run_id,
                status="failed",
                log_summary=str(exc),
            )
            self.training_failed.emit(f"Erro durante o treinamento da rede neural: {exc}")
