"""
MODEL GENERATIONS MANAGER — Versionamento, avaliação independente, proteção contra
regressões, promoção controlada para produção e reversão (rollback).

Regras de segurança:
- Cada treinamento gera uma geração sequencial identificável (VISION AI GEN 001, GEN 002...).
- NUNCA substitui automaticamente o modelo em operação.
- Avalia a geração em conjunto independente de validação/teste.
- Bloqueia promoção automática quando detecta regressão relevante frente à geração
  em produção ou queda crítica em alguma categoria existente.
- Permite reversão imediata para qualquer geração anterior preservada em disco.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.database import DatabaseManager


class ModelGenerationsManager:
    """Gerencia o ciclo de vida completo das gerações do VISION FABRIC AI."""

    # Tolerância máxima de queda antes de sinalizar regressão (2 pontos percentuais)
    MAX_MAP_REGRESSION = 0.02
    MAX_CLASS_REGRESSION = 0.05

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def next_generation_name(self) -> str:
        existing = self.db.get_model_generations()
        next_num = len(existing) + 1
        return f"VISION AI GEN {next_num:03d}"

    def evaluate_candidate_against_production(
        self,
        candidate_id: int,
    ) -> Dict[str, Any]:
        """
        Compara métricas independentes de teste/validação da geração candidata
        contra a geração atualmente em produção.
        """
        candidate = self.db.get_model_generation(candidate_id)
        if not candidate:
            raise ValueError(f"Geração #{candidate_id} não encontrada.")

        prod = self.db.get_production_generation()
        cand_test = candidate.get("test_metrics") or candidate.get("val_metrics") or {}
        cand_map50 = float(cand_test.get("map50") or 0.0)
        cand_prec = float(cand_test.get("precision") or 0.0)
        cand_rec = float(cand_test.get("recall") or 0.0)
        cand_per_class = candidate.get("per_class_metrics") or {}

        regressions: List[str] = []
        improvements: List[str] = []

        if prod and prod["id"] != candidate["id"]:
            prod_test = prod.get("test_metrics") or prod.get("val_metrics") or {}
            prod_map50 = float(prod_test.get("map50") or 0.0)
            prod_prec = float(prod_test.get("precision") or 0.0)
            prod_rec = float(prod_test.get("recall") or 0.0)
            prod_per_class = prod.get("per_class_metrics") or {}

            delta_map = cand_map50 - prod_map50
            delta_prec = cand_prec - prod_prec
            delta_rec = cand_rec - prod_rec

            if delta_map < -self.MAX_MAP_REGRESSION:
                regressions.append(
                    f"Queda de mAP50: {prod_map50:.3f} → {cand_map50:.3f} ({delta_map:+.3f})"
                )
            elif delta_map > 0.005:
                improvements.append(
                    f"Ganho de mAP50: {prod_map50:.3f} → {cand_map50:.3f} ({delta_map:+.3f})"
                )

            if delta_prec < -self.MAX_MAP_REGRESSION:
                regressions.append(
                    f"Queda de Precisão: {prod_prec:.3f} → {cand_prec:.3f} ({delta_prec:+.3f})"
                )
            if delta_rec < -self.MAX_MAP_REGRESSION:
                regressions.append(
                    f"Queda de Recall: {prod_rec:.3f} → {cand_rec:.3f} ({delta_rec:+.3f})"
                )

            # Verifica regressão por categoria existente
            for cls_name, prod_score in prod_per_class.items():
                if cls_name in cand_per_class:
                    diff = float(cand_per_class[cls_name]) - float(prod_score)
                    if diff < -self.MAX_CLASS_REGRESSION:
                        regressions.append(
                            f"Regressão na classe {cls_name}: {float(prod_score):.3f} → {float(cand_per_class[cls_name]):.3f}"
                        )

            improvement_proven = len(regressions) == 0 and (delta_map >= 0 or delta_prec > 0 or delta_rec > 0)
        else:
            improvement_proven = cand_map50 > 0 or cand_prec > 0 or cand_rec > 0
            if improvement_proven:
                improvements.append("Primeira geração avaliada pronta para aprovação humana.")

        has_regression = len(regressions) > 0
        new_status = "regression_blocked" if has_regression else "evaluated"
        self.db.update_generation_status(candidate_id, new_status)

        if has_regression:
            verdict = "Regressão detectada — melhoria NÃO comprovada nos testes. Promoção bloqueada."
        elif improvement_proven:
            verdict = "Avaliação aprovada sem regressões relevantes. Aguardando promoção manual pelo operador."
        else:
            verdict = "Sem ganho estatístico comprovado frente à geração atual. Revise os testes antes de promover."

        return {
            "candidate_id": candidate_id,
            "candidate_name": candidate["generation_name"],
            "production_name": prod["generation_name"] if prod else "Nenhuma",
            "has_regression": has_regression,
            "improvement_proven": improvement_proven,
            "regressions": regressions,
            "improvements": improvements,
            "verdict": verdict,
            "status": new_status,
        }

    def promote_to_production(
        self,
        generation_id: int,
        operator_name: str = "Operador",
        notes: str = "",
        force_override: bool = False,
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Promove uma geração avaliada para produção somente após aprovação explícita
        e verificação de regressões (salvo override documentado, desabilitado por padrão).
        """
        gen = self.db.get_model_generation(generation_id)
        if not gen:
            return False, "Geração não encontrada.", None

        weights_path = gen.get("weights_path", "")
        if not weights_path or not Path(weights_path).exists():
            return False, "Arquivo de pesos (.pt) desta geração não foi encontrado em disco.", None

        eval_report = self.evaluate_candidate_against_production(generation_id)
        if eval_report["has_regression"] and not force_override:
            return (
                False,
                "Promoção bloqueada por segurança: " + "; ".join(eval_report["regressions"]),
                None,
            )

        promoted = self.db.promote_generation(
            generation_id=generation_id,
            promoted_by=operator_name,
            notes=notes or eval_report["verdict"],
        )
        return (
            True,
            f"{promoted['generation_name']} promovida para produção com sucesso.",
            promoted,
        )

    def rollback_to_generation(
        self,
        generation_id: int,
        operator_name: str = "Operador",
        reason: str = "Reversão solicitada pelo operador",
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Reverte a operação para uma geração anterior preservada."""
        gen = self.db.get_model_generation(generation_id)
        if not gen:
            return False, "Geração alvo não encontrada.", None

        weights_path = gen.get("weights_path", "")
        if not weights_path or not Path(weights_path).exists():
            return False, "Pesos (.pt) da geração anterior não estão presentes em disco.", None

        restored = self.db.rollback_generation(
            generation_id=generation_id,
            operator_name=operator_name,
            reason=reason,
        )
        return (
            True,
            f"Reversão concluída: {restored['generation_name']} reativada em produção.",
            restored,
        )

    def compare_generations(self, gen_a_id: int, gen_b_id: int) -> Dict[str, Any]:
        """Retorna comparação estruturada completa entre duas gerações."""
        gen_a = self.db.get_model_generation(gen_a_id)
        gen_b = self.db.get_model_generation(gen_b_id)
        if not gen_a or not gen_b:
            raise ValueError("Selecione duas gerações válidas para comparar.")

        def _extract(g: Dict[str, Any]) -> Dict[str, Any]:
            m = g.get("test_metrics") or g.get("val_metrics") or {}
            return {
                "id": g["id"],
                "name": g["generation_name"],
                "status": g["status"],
                "precision": float(m.get("precision") or 0.0),
                "recall": float(m.get("recall") or 0.0),
                "map50": float(m.get("map50") or 0.0),
                "map50_95": float(m.get("map50_95") or 0.0),
                "false_positives": int(m.get("false_positives") or 0),
                "false_negatives": int(m.get("false_negatives") or 0),
                "per_class": g.get("per_class_metrics") or {},
                "total_images": int(g.get("total_images") or 0),
                "epochs": int(g.get("epochs") or 0),
            }

        a = _extract(gen_a)
        b = _extract(gen_b)
        all_classes = sorted(set(a["per_class"].keys()) | set(b["per_class"].keys()))

        return {
            "gen_a": a,
            "gen_b": b,
            "deltas": {
                "precision": round(b["precision"] - a["precision"], 4),
                "recall": round(b["recall"] - a["recall"], 4),
                "map50": round(b["map50"] - a["map50"], 4),
                "map50_95": round(b["map50_95"] - a["map50_95"], 4),
                "false_positives": b["false_positives"] - a["false_positives"],
                "false_negatives": b["false_negatives"] - a["false_negatives"],
            },
            "per_class_comparison": [
                {
                    "category": cls,
                    "score_a": float(a["per_class"].get(cls, 0.0)),
                    "score_b": float(b["per_class"].get(cls, 0.0)),
                    "delta": round(
                        float(b["per_class"].get(cls, 0.0)) - float(a["per_class"].get(cls, 0.0)),
                        4,
                    ),
                }
                for cls in all_classes
            ],
        }
