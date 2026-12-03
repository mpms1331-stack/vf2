"""
ACTIVE LEARNING ENGINE — Priorização inteligente de amostras (LEARNING PRIORITY).

Calcula um índice real (0 a 100) para direcionar a atenção humana aos casos mais
informativos para a evolução da rede neural:
1. Baixa confiança / incerteza próxima ao limiar.
2. Classificações conflitantes (margem pequena entre 1ª e 2ª classe).
3. Novidade visual (alta distância de Hamming no dHash frente às amostras já validadas).
4. Escassez da categoria no banco de aprendizagem.
5. Histórico elevado de erros/correções anteriores naquela categoria.
6. Amostragem configurável de alta confiança para auditoria de erros silenciosos.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Distância de Hamming entre dois dHashes hexadecimais (0 = idênticos, 64 = opostos)."""
    if not hash_a or not hash_b:
        return 64
    try:
        return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
    except ValueError:
        return 64


@dataclass
class PriorityAssessment:
    score: float            # 0.0 .. 100.0
    level: str              # "ALTA" | "MÉDIA" | "BAIXA" | "AUDITORIA"
    reasons: List[str]
    is_audit_sample: bool = False


class ActiveLearningEngine:
    """Motor real de seleção ativa (Active Learning) para o Human-in-the-Loop."""

    def compute_priority(
        self,
        confidence: float,
        predicted_category: str,
        dhash: str,
        known_hashes: List[str],
        category_sample_counts: Dict[str, int],
        category_error_rates: Dict[str, float],
        second_best_confidence: Optional[float] = None,
        high_conf_audit_rate: float = 0.05,
    ) -> PriorityAssessment:
        score = 0.0
        reasons: List[str] = []

        # 1. Incerteza (baixa confiança) — até 35 pontos
        uncertainty = max(0.0, min(1.0, 1.0 - float(confidence)))
        score += uncertainty * 35.0
        if confidence < 0.65:
            reasons.append(f"Baixa confiança ({confidence * 100:.1f}%)")

        # 2. Conflito entre classes (margem estreita) — até 20 pontos
        if second_best_confidence is not None and second_best_confidence > 0.0:
            margin = max(0.0, confidence - second_best_confidence)
            if margin < 0.25:
                conflict_pts = (1.0 - margin / 0.25) * 20.0
                score += conflict_pts
                reasons.append(f"Conflito entre classes (margem {margin * 100:.1f}%)")

        # 3. Novidade visual via dHash — até 20 pontos
        if dhash and known_hashes:
            min_dist = min(hamming_distance_hex(dhash, h) for h in known_hashes if h)
            novelty_ratio = min(1.0, min_dist / 24.0)
            score += novelty_ratio * 20.0
            if min_dist >= 14:
                reasons.append(f"Padrão visual inédito (dHash dist={min_dist})")
        elif dhash:
            score += 12.0
            reasons.append("Primeiras amostras desta condição visual")

        # 4. Escassez de exemplos validados na categoria — até 15 pontos
        cat_count = int(category_sample_counts.get(predicted_category, 0))
        if cat_count < 25:
            scarcity_pts = ((25 - cat_count) / 25.0) * 15.0
            score += scarcity_pts
            reasons.append(f"Categoria com poucos exemplos ({cat_count})")

        # 5. Taxa histórica de erro/correção na categoria — até 10 pontos
        err_rate = float(category_error_rates.get(predicted_category, 0.0))
        if err_rate > 0.15:
            score += min(10.0, err_rate * 15.0)
            reasons.append(f"Categoria com taxa de erro elevada ({err_rate * 100:.0f}%)")

        # 6. Auditoria aleatória controlada em previsões de alta confiança (detecta erros silenciosos)
        is_audit = False
        if confidence >= 0.85 and high_conf_audit_rate > 0.0:
            if random.random() < high_conf_audit_rate:
                is_audit = True
                score = max(score, 62.0)
                reasons.append("Amostragem de auditoria (alta confiança)")

        final_score = round(max(0.0, min(100.0, score)), 1)
        if is_audit:
            level = "AUDITORIA"
        elif final_score >= 60.0:
            level = "ALTA"
        elif final_score >= 35.0:
            level = "MÉDIA"
        else:
            level = "BAIXA"

        if not reasons:
            reasons.append("Confiança estável em padrão conhecido")

        return PriorityAssessment(
            score=final_score,
            level=level,
            reasons=reasons,
            is_audit_sample=is_audit,
        )
