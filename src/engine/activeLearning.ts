import {ModelGeneration, PriorityLevel} from '../types';

export function hammingDistanceHex(hashA: string, hashB: string): number {
  if (!hashA || !hashB) return 64;
  const len = Math.min(hashA.length, hashB.length);
  let dist = 0;
  for (let i = 0; i < len; i++) {
    const xor = parseInt(hashA[i], 16) ^ parseInt(hashB[i], 16);
    if (Number.isNaN(xor)) continue;
    let v = xor;
    while (v > 0) {
      dist += v & 1;
      v >>= 1;
    }
  }
  return dist;
}

export interface PriorityAssessment {
  score: number;
  level: PriorityLevel;
  reasons: string[];
  isAuditSample: boolean;
}

/**
 * Motor real de Active Learning (espelho exato de VISION_FABRIC_AI/core/active_learning.py).
 * Calcula LEARNING PRIORITY (0–100) combinando incerteza, margem de conflito,
 * novidade visual via dHash, escassez da classe, taxa histórica de erro e auditoria.
 */
export function computeLearningPriority(params: {
  confidence: number;
  predictedCategory: string;
  dhash: string;
  knownHashes: string[];
  categorySampleCounts: Record<string, number>;
  categoryErrorRates: Record<string, number>;
  secondBestConfidence?: number;
  highConfAuditRate?: number;
}): PriorityAssessment {
  const {
    confidence,
    predictedCategory,
    dhash,
    knownHashes,
    categorySampleCounts,
    categoryErrorRates,
    secondBestConfidence,
    highConfAuditRate = 0.05,
  } = params;

  let score = 0;
  const reasons: string[] = [];

  // 1. Incerteza (até 35 pts)
  const uncertainty = Math.max(0, 1 - Math.min(1, Math.max(0, confidence)));
  const uncertaintyPts = Math.min(35, uncertainty * 55);
  score += uncertaintyPts;
  if (confidence < 0.72) {
    reasons.push(`Baixa confiança (${(confidence * 100).toFixed(0)}%)`);
  }

  // 2. Conflito entre classes (até 20 pts)
  if (secondBestConfidence !== undefined && secondBestConfidence > 0) {
    const margin = Math.max(0, confidence - secondBestConfidence);
    if (margin < 0.25) {
      const conflictPts = (1 - margin / 0.25) * 20;
      score += conflictPts;
      reasons.push(`Conflito entre classes (margem ${(margin * 100).toFixed(0)}%)`);
    }
  }

  // 3. Novidade visual via dHash (até 20 pts)
  if (dhash && knownHashes.length > 0) {
    let minDist = 64;
    for (const h of knownHashes) {
      const d = hammingDistanceHex(dhash, h);
      if (d < minDist) minDist = d;
    }
    if (minDist >= 14) {
      score += Math.min(20, (minDist / 32) * 20);
      reasons.push(`Padrão visual inédito (dHash Δ=${minDist})`);
    }
  } else if (knownHashes.length === 0) {
    score += 12;
    reasons.push('Primeiras amostras da categoria na base');
  }

  // 4. Escassez de amostras na categoria (até 15 pts)
  const catCount = categorySampleCounts[predictedCategory] || 0;
  if (catCount < 15) {
    score += ((15 - catCount) / 15) * 15;
    reasons.push(`Categoria pouco representada (${catCount} validadas)`);
  }

  // 5. Histórico de erros na categoria (até 10 pts)
  const errRate = categoryErrorRates[predictedCategory] || 0;
  if (errRate > 0.15) {
    score += Math.min(10, errRate * 15);
    reasons.push(`Alta taxa histórica de erro (${(errRate * 100).toFixed(0)}%)`);
  }

  // 6. Amostragem de auditoria em alta confiança
  let isAuditSample = false;
  if (confidence >= 0.85 && highConfAuditRate > 0 && Math.random() < highConfAuditRate) {
    isAuditSample = true;
    score = Math.max(score, 48);
    reasons.push('Selecionada para auditoria de alta confiança');
  }

  score = Math.round(Math.min(100, Math.max(0, score)) * 10) / 10;

  let level: PriorityLevel = 'BAIXA';
  if (isAuditSample && score < 65) {
    level = 'AUDITORIA';
  } else if (score >= 65) {
    level = 'ALTA';
  } else if (score >= 35) {
    level = 'MÉDIA';
  }

  if (reasons.length === 0) {
    reasons.push('Detecção rotineira com boa margem de confiança');
  }

  return {score, level, reasons, isAuditSample};
}

export interface RegressionReport {
  hasRegression: boolean;
  improvementProven: boolean;
  regressions: string[];
  improvements: string[];
  verdict: string;
}

const MAX_MAP_REGRESSION = 0.02;
const MAX_CLASS_REGRESSION = 0.05;

export function evaluateGenerationRegression(
  candidate: ModelGeneration,
  production: ModelGeneration | null,
): RegressionReport {
  const regressions: string[] = [];
  const improvements: string[] = [];

  const cand = candidate.testMetrics;

  if (production && production.id !== candidate.id) {
    const prod = production.testMetrics;
    const dMap = cand.map50 - prod.map50;
    const dPrec = cand.precision - prod.precision;
    const dRec = cand.recall - prod.recall;

    if (dMap < -MAX_MAP_REGRESSION) {
      regressions.push(
        `Queda de mAP50 em teste: ${(prod.map50 * 100).toFixed(1)}% → ${(cand.map50 * 100).toFixed(1)}%`,
      );
    } else if (dMap > 0.005) {
      improvements.push(
        `Ganho de mAP50 em teste: ${(prod.map50 * 100).toFixed(1)}% → ${(cand.map50 * 100).toFixed(1)}%`,
      );
    }

    if (dPrec < -MAX_MAP_REGRESSION) {
      regressions.push(
        `Queda de Precisão: ${(prod.precision * 100).toFixed(1)}% → ${(cand.precision * 100).toFixed(1)}%`,
      );
    }
    if (dRec < -MAX_MAP_REGRESSION) {
      regressions.push(
        `Queda de Recall: ${(prod.recall * 100).toFixed(1)}% → ${(cand.recall * 100).toFixed(1)}%`,
      );
    }

    for (const [cls, prodVal] of Object.entries(production.perClassMetrics)) {
      if (cls in candidate.perClassMetrics) {
        const diff = candidate.perClassMetrics[cls] - prodVal;
        if (diff < -MAX_CLASS_REGRESSION) {
          regressions.push(
            `Regressão na classe ${cls}: ${(prodVal * 100).toFixed(1)}% → ${(candidate.perClassMetrics[cls] * 100).toFixed(1)}%`,
          );
        }
      }
    }

    const hasRegression = regressions.length > 0;
    const improvementProven = !hasRegression && (dMap >= 0 || dPrec > 0 || dRec > 0);
    const verdict = hasRegression
      ? 'Regressão detectada — melhoria NÃO comprovada nos testes independentes. Promoção protegida.'
      : improvementProven
        ? 'Avaliação independente aprovada sem regressões relevantes. Pronta para promoção manual.'
        : 'Sem ganho estatístico comprovado frente à geração em produção. Revise antes de promover.';

    return {hasRegression, improvementProven, regressions, improvements, verdict};
  }

  const improvementProven = cand.map50 > 0 || cand.accuracy > 0;
  return {
    hasRegression: false,
    improvementProven,
    regressions: [],
    improvements: improvementProven ? ['Primeira geração avaliada em teste independente.'] : [],
    verdict: improvementProven
      ? 'Primeira geração avaliada. Aguardando promoção manual pelo operador.'
      : 'Métricas insuficientes para comprovar desempenho.',
  };
}

export function compareModelGenerations(genA: ModelGeneration, genB: ModelGeneration) {
  const allClasses = Array.from(
    new Set([...Object.keys(genA.perClassMetrics), ...Object.keys(genB.perClassMetrics)]),
  ).sort();

  return {
    deltas: {
      precision: genB.testMetrics.precision - genA.testMetrics.precision,
      recall: genB.testMetrics.recall - genA.testMetrics.recall,
      map50: genB.testMetrics.map50 - genA.testMetrics.map50,
      accuracy: genB.testMetrics.accuracy - genA.testMetrics.accuracy,
      falsePositives: genB.testMetrics.falsePositives - genA.testMetrics.falsePositives,
      falseNegatives: genB.testMetrics.falseNegatives - genA.testMetrics.falseNegatives,
    },
    perClass: allClasses.map((category) => {
      const a = genA.perClassMetrics[category] ?? 0;
      const b = genB.perClassMetrics[category] ?? 0;
      return {category, scoreA: a, scoreB: b, delta: b - a};
    }),
  };
}
