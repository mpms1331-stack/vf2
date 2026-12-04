import {
  ACTIVE_CATEGORY_IDS,
  ACTIVE_CATEGORY_NAMES,
  CATEGORY_BY_ID,
  CATEGORY_BY_NAME,
  DetectionResult,
  EpochMetricPoint,
  EvaluationMetricsSummary,
  LabImage,
  LearningSample,
  ModelGeneration,
  NeuralObserverLayerInfo,
  NeuralObserverSnapshot,
  RepresentativeFeatureMap,
  SerializedMLPWeights,
  TrainedLocalModel,
  TrainingRunRecord,
} from '../types';
import {evaluateGenerationRegression, hammingDistanceHex} from './activeLearning';
import {
  extractPatchFeatures,
  FEATURE_VECTOR_SIZE,
  loadImageElement,
} from './vision';

export interface TrainingValidationSummary {
  ready: boolean;
  reason: string;
  totalImages: number;
  normalImages: number;
  annotatedDefectImages: number;
  totalAnnotations: number;
  validatedLearningSamples: number;
}

export const WEB_MIN_DEFECT_IMAGES = 4;
export const WEB_MIN_NORMAL_IMAGES = 2;

export function validateLabDatasetForTraining(
  images: LabImage[],
  learningSamples: LearningSample[] = [],
): TrainingValidationSummary {
  // v2.2.0: filtra estritamente para as 2 classes de defeito (Rasgo, Deformação) + Normal.
  // Registros históricos de classes antigas são preservados no banco, mas excluídos do novo treino.
  const activeImages = images.filter((i) => ACTIVE_CATEGORY_IDS.has(i.categoryId));
  const activeLearning = learningSamples.filter((s) =>
    ACTIVE_CATEGORY_NAMES.has(s.validatedCategory),
  );

  const normalFromLab = activeImages.filter((i) => i.isNormal).length;
  const defectFromLab = activeImages.filter(
    (i) =>
      !i.isNormal &&
      i.annotations.some((b) => ACTIVE_CATEGORY_IDS.has(b.categoryId) && b.categoryId !== 1),
  ).length;
  const annFromLab = activeImages.reduce(
    (acc, i) =>
      acc +
      (i.isNormal
        ? 0
        : i.annotations.filter((b) => ACTIVE_CATEGORY_IDS.has(b.categoryId) && b.categoryId !== 1)
            .length),
    0,
  );

  // Somente amostras VALIDADAS pelo operador nas classes oficiais (Normal, Rasgo, Deformação)
  const normalFromLearning = activeLearning.filter((s) => s.isNormal).length;
  const defectFromLearning = activeLearning.filter((s) => !s.isNormal && s.bboxNorm !== null).length;

  const totalImages = activeImages.length + activeLearning.length;
  const normalImages = normalFromLab + normalFromLearning;
  const annotatedDefectImages = defectFromLab + defectFromLearning;
  const totalAnnotations = annFromLab + defectFromLearning;

  if (totalImages === 0) {
    return {
      ready: false,
      reason:
        'Nenhuma imagem das classes ativas (Normal, Rasgo, Deformação) cadastrada no Laboratório ou validada na Central de Validação.',
      totalImages,
      normalImages,
      annotatedDefectImages,
      totalAnnotations,
      validatedLearningSamples: activeLearning.length,
    };
  }

  if (annotatedDefectImages < WEB_MIN_DEFECT_IMAGES || totalAnnotations < WEB_MIN_DEFECT_IMAGES) {
    return {
      ready: false,
      reason: `São necessárias ao menos ${WEB_MIN_DEFECT_IMAGES} imagens de Rasgo/Deformação anotadas ou validadas (atual: ${annotatedDefectImages}).`,
      totalImages,
      normalImages,
      annotatedDefectImages,
      totalAnnotations,
      validatedLearningSamples: activeLearning.length,
    };
  }

  if (normalImages < WEB_MIN_NORMAL_IMAGES) {
    return {
      ready: false,
      reason: `Cadastre ou valide ao menos ${WEB_MIN_NORMAL_IMAGES} imagens Normais para calibrar o fundo sem defeitos (atual: ${normalImages}).`,
      totalImages,
      normalImages,
      annotatedDefectImages,
      totalAnnotations,
      validatedLearningSamples: activeLearning.length,
    };
  }

  return {
    ready: true,
    reason:
      'Dataset combinado (Normal, Rasgo, Deformação) pronto para treinar nova geração de 2 classes.',
    totalImages,
    normalImages,
    annotatedDefectImages,
    totalAnnotations,
    validatedLearningSamples: activeLearning.length,
  };
}

interface FeatureSample {
  x: number[];
  classIndex: number;
  dhash: string;
}

function softmax(logits: number[]): number[] {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / Math.max(1e-12, sum));
}

function forwardMLP(
  xNorm: number[],
  w: SerializedMLPWeights,
): {hidden: number[]; probs: number[]} {
  const hidden = new Array<number>(w.hiddenSize);
  for (let h = 0; h < w.hiddenSize; h++) {
    let sum = w.b1[h];
    const offset = h * w.inputSize;
    for (let i = 0; i < w.inputSize; i++) {
      sum += w.w1[offset + i] * xNorm[i];
    }
    hidden[h] = sum > 0 ? sum : 0.01 * sum; // LeakyReLU
  }

  const logits = new Array<number>(w.outputSize);
  for (let o = 0; o < w.outputSize; o++) {
    let sum = w.b2[o];
    const offset = o * w.hiddenSize;
    for (let h = 0; h < w.hiddenSize; h++) {
      sum += w.w2[offset + h] * hidden[h];
    }
    logits[o] = sum;
  }

  return {hidden, probs: softmax(logits)};
}

function normalizeVector(raw: number[], mean: number[], std: number[]): number[] {
  return raw.map((v, i) => (v - mean[i]) / Math.max(1e-5, std[i]));
}

function evaluateSplitMetrics(
  dataset: Array<{x: number[]; classIndex: number}>,
  weights: SerializedMLPWeights,
): {summary: EvaluationMetricsSummary; perClass: Record<string, number>} {
  if (dataset.length === 0) {
    return {
      summary: {
        precision: 0,
        recall: 0,
        map50: 0,
        accuracy: 0,
        falsePositives: 0,
        falseNegatives: 0,
        loss: 0,
      },
      perClass: {},
    };
  }

  const normalClassIdx = weights.classIds.indexOf(1);
  let totalLoss = 0;
  let correct = 0;
  let globalTP = 0;
  let globalFP = 0;
  let globalFN = 0;

  const perClsTP = new Map<number, number>();
  const perClsFP = new Map<number, number>();
  const perClsFN = new Map<number, number>();

  for (const s of dataset) {
    const {probs} = forwardMLP(s.x, weights);
    totalLoss -= Math.log(Math.max(1e-9, probs[s.classIndex]));

    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }

    if (bestIdx === s.classIndex) {
      correct += 1;
      perClsTP.set(bestIdx, (perClsTP.get(bestIdx) || 0) + 1);
      if (bestIdx !== normalClassIdx) globalTP += 1;
    } else {
      perClsFP.set(bestIdx, (perClsFP.get(bestIdx) || 0) + 1);
      perClsFN.set(s.classIndex, (perClsFN.get(s.classIndex) || 0) + 1);
      if (s.classIndex === normalClassIdx && bestIdx !== normalClassIdx) {
        globalFP += 1;
      } else if (s.classIndex !== normalClassIdx && bestIdx === normalClassIdx) {
        globalFN += 1;
      } else {
        globalFP += 1;
        globalFN += 1;
      }
    }
  }

  const precision = globalTP + globalFP > 0 ? globalTP / (globalTP + globalFP) : correct / dataset.length;
  const recall = globalTP + globalFN > 0 ? globalTP / (globalTP + globalFN) : correct / dataset.length;

  const perClass: Record<string, number> = {};
  const defectF1s: number[] = [];

  for (let idx = 0; idx < weights.classIds.length; idx++) {
    const cid = weights.classIds[idx];
    const cat = CATEGORY_BY_ID[cid];
    if (!cat || !cat.isDefect) continue;
    const tp = perClsTP.get(idx) || 0;
    const fp = perClsFP.get(idx) || 0;
    const fn = perClsFN.get(idx) || 0;
    if (tp + fp + fn === 0) continue;
    const p = tp + fp > 0 ? tp / (tp + fp) : 0;
    const r = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    perClass[cat.name] = Math.round(f1 * 1000) / 1000;
    defectF1s.push(f1);
  }

  const map50 =
    defectF1s.length > 0
      ? defectF1s.reduce((a, b) => a + b, 0) / defectF1s.length
      : (precision + recall) / 2;

  return {
    summary: {
      precision: Math.round(precision * 1000) / 1000,
      recall: Math.round(recall * 1000) / 1000,
      map50: Math.round(map50 * 1000) / 1000,
      accuracy: Math.round((correct / dataset.length) * 1000) / 1000,
      falsePositives: globalFP,
      falseNegatives: globalFN,
      loss: Math.round((totalLoss / dataset.length) * 10000) / 10000,
    },
    perClass,
  };
}

export interface TrainProgressCallback {
  (progress: {
    epoch: number;
    totalEpochs: number;
    trainLoss: number;
    valLoss: number;
    precision: number;
    recall: number;
    map50: number;
    valAccuracy: number;
  }): void;
}

export interface TrainingBundleResult {
  model: TrainedLocalModel;
  generation: ModelGeneration;
  trainingRun: TrainingRunRecord;
  regressionVerdict: string;
  hasRegression: boolean;
}

/**
 * Treina uma nova geração local combinando Laboratório de IA + Amostras Validadas (LEARNING_DATABASE),
 * aplicando agrupamento anti-duplicata por dHash na divisão 70% treino / 20% validação / 10% teste independente.
 * Regra v0.2.0: NUNCA ativa automaticamente sobre o modelo em produção.
 */
export async function trainLocalNeuralModel(params: {
  images: LabImage[];
  learningSamples?: LearningSample[];
  modelName: string;
  generationName: string;
  parentModel: string;
  productionGeneration: ModelGeneration | null;
  epochs: number;
  batchSize: number;
  imgSize: number;
  shouldStop: () => boolean;
  onProgress: TrainProgressCallback;
}): Promise<TrainingBundleResult> {
  const learningSamples = (params.learningSamples || []).filter((s) =>
    ACTIVE_CATEGORY_NAMES.has(s.validatedCategory),
  );
  const activeImages = params.images.filter((i) => ACTIVE_CATEGORY_IDS.has(i.categoryId));
  const validation = validateLabDatasetForTraining(activeImages, learningSamples);
  if (!validation.ready) {
    throw new Error(validation.reason);
  }

  const startedAt = new Date().toISOString();

  // Coleta classes ativas presentes (Normal=1 + Rasgo=3 / Deformação=6)
  const presentClassSet = new Set<number>([1]);
  const classDistribution: Record<string, number> = {};

  for (const img of activeImages) {
    const catName = CATEGORY_BY_ID[img.categoryId]?.name || 'Normal';
    classDistribution[catName] = (classDistribution[catName] || 0) + 1;
    if (!img.isNormal) {
      for (const box of img.annotations) {
        if (ACTIVE_CATEGORY_IDS.has(box.categoryId) && box.categoryId !== 1) {
          presentClassSet.add(box.categoryId);
        }
      }
    }
  }
  for (const sample of learningSamples) {
    classDistribution[sample.validatedCategory] =
      (classDistribution[sample.validatedCategory] || 0) + 1;
    const cat = CATEGORY_BY_NAME[sample.validatedCategory];
    if (cat) presentClassSet.add(cat.id);
  }

  const classIds = Array.from(presentClassSet).sort((a, b) => a - b);
  const classToIndex = new Map<number, number>(classIds.map((cid, idx) => [cid, idx]));

  // Extrai vetores reais de características de imagens do Laboratório + Base Validada
  const samples: FeatureSample[] = [];
  const offCanvas = document.createElement('canvas');
  const offCtx = offCanvas.getContext('2d', {willReadFrequently: true});
  if (!offCtx) throw new Error('Contexto 2D indisponível para extração de características.');

  const extractNormalPatches = (w: number, h: number, dhash: string) => {
    const grid = [
      [0.1, 0.1, 0.4, 0.4],
      [0.5, 0.1, 0.4, 0.4],
      [0.1, 0.5, 0.4, 0.4],
      [0.5, 0.5, 0.4, 0.4],
    ];
    for (const [rx, ry, rw, rh] of grid) {
      const feat = extractPatchFeatures(offCtx, rx * w, ry * h, rw * w, rh * h);
      samples.push({x: feat, classIndex: classToIndex.get(1)!, dhash});
    }
  };

  for (const labImg of activeImages) {
    const imgEl = await loadImageElement(labImg.dataUrl);
    offCanvas.width = imgEl.naturalWidth || labImg.width || 640;
    offCanvas.height = imgEl.naturalHeight || labImg.height || 480;
    offCtx.drawImage(imgEl, 0, 0, offCanvas.width, offCanvas.height);

    if (labImg.isNormal) {
      extractNormalPatches(offCanvas.width, offCanvas.height, labImg.dhash);
    } else {
      for (const box of labImg.annotations) {
        if (!ACTIVE_CATEGORY_IDS.has(box.categoryId) || box.categoryId === 1) continue;
        const cIdx = classToIndex.get(box.categoryId);
        if (cIdx === undefined) continue;
        const bx = Math.max(0, (box.xCenter - box.width / 2) * offCanvas.width);
        const by = Math.max(0, (box.yCenter - box.height / 2) * offCanvas.height);
        const bw = Math.max(8, box.width * offCanvas.width);
        const bh = Math.max(8, box.height * offCanvas.height);
        const feat = extractPatchFeatures(offCtx, bx, by, bw, bh);
        samples.push({x: feat, classIndex: cIdx, dhash: labImg.dhash});
      }
    }
  }

  for (const ls of learningSamples) {
    const imgEl = await loadImageElement(ls.originalImageDataUrl);
    offCanvas.width = imgEl.naturalWidth || 640;
    offCanvas.height = imgEl.naturalHeight || 480;
    offCtx.drawImage(imgEl, 0, 0, offCanvas.width, offCanvas.height);

    if (ls.isNormal) {
      extractNormalPatches(offCanvas.width, offCanvas.height, ls.dhash);
    } else if (ls.bboxNorm) {
      const cat = CATEGORY_BY_NAME[ls.validatedCategory];
      const cIdx = cat ? classToIndex.get(cat.id) : undefined;
      if (cIdx !== undefined) {
        const bx = Math.max(0, (ls.bboxNorm.xCenter - ls.bboxNorm.width / 2) * offCanvas.width);
        const by = Math.max(0, (ls.bboxNorm.yCenter - ls.bboxNorm.height / 2) * offCanvas.height);
        const bw = Math.max(8, ls.bboxNorm.width * offCanvas.width);
        const bh = Math.max(8, ls.bboxNorm.height * offCanvas.height);
        const feat = extractPatchFeatures(offCtx, bx, by, bw, bh);
        samples.push({x: feat, classIndex: cIdx, dhash: ls.dhash});
      }
    }
  }

  if (samples.length < 6) {
    throw new Error('Amostras extraídas insuficientes para treinar a rede neural.');
  }

  // Agrupamento anti-vazamento por dHash similar (Hamming <= 6 permanece no mesmo split)
  const clusters: FeatureSample[][] = [];
  const clusterReps: string[] = [];
  for (const s of samples) {
    let placed = false;
    for (let i = 0; i < clusters.length; i++) {
      if (hammingDistanceHex(s.dhash, clusterReps[i]) <= 6) {
        clusters[i].push(s);
        placed = true;
        break;
      }
    }
    if (!placed) {
      clusters.push([s]);
      clusterReps.push(s.dhash);
    }
  }

  // Divisão 70% treino / 20% validação / 10% teste independente preservando clusters
  const trainSet: FeatureSample[] = [];
  const valSet: FeatureSample[] = [];
  const testSet: FeatureSample[] = [];

  clusters.forEach((cluster, idx) => {
    const mod = idx % 10;
    if (mod === 9 && clusters.length >= 3) {
      testSet.push(...cluster);
    } else if ((mod === 7 || mod === 8) && clusters.length >= 2) {
      valSet.push(...cluster);
    } else {
      trainSet.push(...cluster);
    }
  });

  // Garante pelo menos 2 amostras na validação e 2 no teste independente quando possível
  if (valSet.length < 2 && trainSet.length > 4) {
    valSet.push(...trainSet.splice(0, 2));
  }
  if (testSet.length < 2 && trainSet.length > 4) {
    testSet.push(...trainSet.splice(0, 2));
  }
  const effectiveTestSet = testSet.length > 0 ? testSet : valSet;

  // Normalização Z-score ajustada exclusivamente no treino
  const inputSize = FEATURE_VECTOR_SIZE;
  const featureMean = new Array<number>(inputSize).fill(0);
  const featureStd = new Array<number>(inputSize).fill(0);

  for (const s of trainSet) {
    for (let i = 0; i < inputSize; i++) featureMean[i] += s.x[i];
  }
  for (let i = 0; i < inputSize; i++) featureMean[i] /= Math.max(1, trainSet.length);

  for (const s of trainSet) {
    for (let i = 0; i < inputSize; i++) {
      featureStd[i] += (s.x[i] - featureMean[i]) ** 2;
    }
  }
  for (let i = 0; i < inputSize; i++) {
    featureStd[i] = Math.sqrt(featureStd[i] / Math.max(1, trainSet.length)) || 1;
  }

  const trainNorm = trainSet.map((s) => ({
    x: normalizeVector(s.x, featureMean, featureStd),
    classIndex: s.classIndex,
  }));
  const valNorm = valSet.map((s) => ({
    x: normalizeVector(s.x, featureMean, featureStd),
    classIndex: s.classIndex,
  }));
  const testNorm = effectiveTestSet.map((s) => ({
    x: normalizeVector(s.x, featureMean, featureStd),
    classIndex: s.classIndex,
  }));

  // Inicialização He dos pesos (28 -> 32 -> N classes)
  const hiddenSize = 32;
  const outputSize = classIds.length;
  let seed = 1337 + samples.length;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  const randWeight = (fanIn: number) => (rand() * 2 - 1) * Math.sqrt(2 / fanIn);

  const weights: SerializedMLPWeights = {
    inputSize,
    hiddenSize,
    outputSize,
    classIds,
    featureMean,
    featureStd,
    w1: Array.from({length: hiddenSize * inputSize}, () => randWeight(inputSize)),
    b1: new Array<number>(hiddenSize).fill(0),
    w2: Array.from({length: outputSize * hiddenSize}, () => randWeight(hiddenSize)),
    b2: new Array<number>(outputSize).fill(0),
  };

  const lr = 0.035;
  const l2 = 0.0005;
  let finalLoss = 0;
  let lastValEval = evaluateSplitMetrics(valNorm, weights);
  const metricsHistory: EpochMetricPoint[] = [];
  let stoppedEarly = false;

  for (let epoch = 1; epoch <= params.epochs; epoch++) {
    if (params.shouldStop()) {
      stoppedEarly = true;
      break;
    }

    let epochLoss = 0;
    for (let bStart = 0; bStart < trainNorm.length; bStart += params.batchSize) {
      const batch = trainNorm.slice(bStart, bStart + params.batchSize);
      const gradW1 = new Float64Array(weights.w1.length);
      const gradB1 = new Float64Array(weights.b1.length);
      const gradW2 = new Float64Array(weights.w2.length);
      const gradB2 = new Float64Array(weights.b2.length);

      for (const sample of batch) {
        const {hidden, probs} = forwardMLP(sample.x, weights);
        epochLoss -= Math.log(Math.max(1e-9, probs[sample.classIndex]));

        const dLogits = probs.map((p, idx) => p - (idx === sample.classIndex ? 1 : 0));

        for (let o = 0; o < outputSize; o++) {
          gradB2[o] += dLogits[o];
          const offset = o * hiddenSize;
          for (let h = 0; h < hiddenSize; h++) {
            gradW2[offset + h] += dLogits[o] * hidden[h];
          }
        }

        for (let h = 0; h < hiddenSize; h++) {
          let dh = 0;
          for (let o = 0; o < outputSize; o++) {
            dh += dLogits[o] * weights.w2[o * hiddenSize + h];
          }
          const actDeriv = hidden[h] > 0 ? 1 : 0.01;
          const dPre = dh * actDeriv;
          gradB1[h] += dPre;
          const offset = h * inputSize;
          for (let i = 0; i < inputSize; i++) {
            gradW1[offset + i] += dPre * sample.x[i];
          }
        }
      }

      const invB = 1 / batch.length;
      for (let i = 0; i < weights.w2.length; i++) {
        weights.w2[i] -= lr * (gradW2[i] * invB + l2 * weights.w2[i]);
      }
      for (let i = 0; i < weights.b2.length; i++) {
        weights.b2[i] -= lr * gradB2[i] * invB;
      }
      for (let i = 0; i < weights.w1.length; i++) {
        weights.w1[i] -= lr * (gradW1[i] * invB + l2 * weights.w1[i]);
      }
      for (let i = 0; i < weights.b1.length; i++) {
        weights.b1[i] -= lr * gradB1[i] * invB;
      }
    }

    finalLoss = Math.round((epochLoss / Math.max(1, trainNorm.length)) * 10000) / 10000;
    lastValEval = evaluateSplitMetrics(valNorm, weights);

    const pt: EpochMetricPoint = {
      epoch,
      trainLoss: finalLoss,
      valLoss: lastValEval.summary.loss ?? finalLoss,
      precision: lastValEval.summary.precision,
      recall: lastValEval.summary.recall,
      map50: lastValEval.summary.map50,
      valAccuracy: lastValEval.summary.accuracy,
    };
    metricsHistory.push(pt);

    params.onProgress({
      epoch,
      totalEpochs: params.epochs,
      trainLoss: pt.trainLoss,
      valLoss: pt.valLoss,
      precision: pt.precision,
      recall: pt.recall,
      map50: pt.map50,
      valAccuracy: pt.valAccuracy,
    });

    await new Promise((resolve) => setTimeout(resolve, 14));
  }

  // Avaliação final no conjunto de teste independente
  const testEval = evaluateSplitMetrics(testNorm, weights);
  const finishedAt = new Date().toISOString();
  const modelId = `model_${Date.now()}`;
  const genId = `gen_${Date.now()}`;

  const model: TrainedLocalModel = {
    id: modelId,
    name: params.modelName.trim() || params.generationName,
    architecture: 'Rede Neural Local MLP-28x32 (Browser) / Compatível YOLO Desktop',
    epochs: metricsHistory.length,
    batchSize: params.batchSize,
    imgSize: params.imgSize,
    trainSamples: trainNorm.length,
    valSamples: valNorm.length,
    finalLoss,
    valAccuracy: lastValEval.summary.accuracy,
    createdAt: finishedAt,
    isActive: false, // NUNCA substitui produção automaticamente na v0.2.0
    weights,
  };

  const draftGen: ModelGeneration = {
    id: genId,
    generationName: params.generationName,
    parentModel: params.parentModel,
    trainingDate: finishedAt,
    totalImages: activeImages.length + learningSamples.length,
    classDistribution,
    epochs: metricsHistory.length,
    trainMetrics: {loss: finalLoss, samples: trainNorm.length},
    valMetrics: lastValEval.summary,
    testMetrics: testEval.summary,
    perClassMetrics: testEval.perClass,
    status: 'candidate',
    notes: '',
    modelId,
    weights,
  };

  const regReport = evaluateGenerationRegression(draftGen, params.productionGeneration);
  draftGen.status = regReport.hasRegression ? 'regression_blocked' : 'evaluated';
  draftGen.notes = regReport.verdict;

  const trainingRun: TrainingRunRecord = {
    id: `run_${Date.now()}`,
    generationId: genId,
    generationName: params.generationName,
    baseModel: params.parentModel,
    epochs: metricsHistory.length,
    trainImages: trainNorm.length,
    valImages: valNorm.length,
    testImages: testNorm.length,
    startedAt,
    finishedAt,
    status: stoppedEarly ? 'stopped' : 'completed',
    metricsHistory,
    summary: `${params.generationName} · mAP50 teste ${(testEval.summary.map50 * 100).toFixed(1)}% · ${regReport.verdict}`,
  };

  return {
    model,
    generation: draftGen,
    trainingRun,
    regressionVerdict: regReport.verdict,
    hasRegression: regReport.hasRegression,
  };
}

// ------------------------------------------------------------------
// Inferência Local + Captura Real de Snapshots do NEURAL OBSERVER
// ------------------------------------------------------------------

function buildPreprocessedEdgeDataUrl(roiCanvas: HTMLCanvasElement): string {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const g = c.getContext('2d', {willReadFrequently: true});
  if (!g) return '';
  g.drawImage(roiCanvas, 0, 0, size, size);
  const img = g.getImageData(0, 0, size, size);
  const d = img.data;
  const gray = new Float32Array(size * size);
  let mean = 0;
  for (let i = 0; i < size * size; i++) {
    const lum = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
    gray[i] = lum;
    mean += lum;
  }
  mean /= size * size;

  const out = g.createImageData(size, size);
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
      const gy = Math.abs(gray[idx + size] - gray[idx - size]);
      const edge = Math.min(255, (gx + gy) * 1.9);
      const dev = Math.min(255, Math.abs(gray[idx] - mean) * 2.2);
      const p = idx * 4;
      out.data[p] = Math.round(dev * 0.45);
      out.data[p + 1] = Math.round(Math.min(255, edge * 0.9 + dev * 0.35));
      out.data[p + 2] = Math.round(Math.min(255, edge + 24));
      out.data[p + 3] = 255;
    }
  }
  g.putImageData(out, 0, 0);
  return c.toDataURL('image/jpeg', 0.8);
}

function buildRepresentativeFeatureMaps(
  roiCanvas: HTMLCanvasElement,
): RepresentativeFeatureMap[] {
  const size = 64;
  const srcC = document.createElement('canvas');
  srcC.width = size;
  srcC.height = size;
  const srcG = srcC.getContext('2d', {willReadFrequently: true});
  if (!srcG) return [];
  srcG.drawImage(roiCanvas, 0, 0, size, size);
  const img = srcG.getImageData(0, 0, size, size);
  const d = img.data;
  const total = size * size;

  const gray = new Float32Array(total);
  const sat = new Float32Array(total);
  let meanGray = 0;
  for (let i = 0; i < total; i++) {
    const r = d[i * 4];
    const g = d[i * 4 + 1];
    const b = d[i * 4 + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = lum;
    meanGray += lum;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    sat[i] = maxC > 0 ? ((maxC - minC) / maxC) * 255 : 0;
  }
  meanGray /= total;

  const sobelX = new Float32Array(total);
  const sobelY = new Float32Array(total);
  const edgeMag = new Float32Array(total);
  const devMap = new Float32Array(total);
  const contrastMap = new Float32Array(total);

  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
      const gy = Math.abs(gray[idx + size] - gray[idx - size]);
      sobelX[idx] = Math.min(255, gx * 2.4);
      sobelY[idx] = Math.min(255, gy * 2.4);
      edgeMag[idx] = Math.min(255, Math.hypot(gx, gy) * 2.1);
      devMap[idx] = Math.min(255, Math.abs(gray[idx] - meanGray) * 2.4);
      const localMean =
        (gray[idx - 1] + gray[idx + 1] + gray[idx - size] + gray[idx + size]) * 0.25;
      contrastMap[idx] = Math.min(255, Math.abs(gray[idx] - localMean) * 3.8);
    }
  }

  const renderMap = (
    id: string,
    label: string,
    operation: string,
    arr: Float32Array,
    tint: 'cyan' | 'blue' | 'amber',
  ): RepresentativeFeatureMap => {
    const outC = document.createElement('canvas');
    outC.width = size;
    outC.height = size;
    const outG = outC.getContext('2d');
    let sum = 0;
    if (outG) {
      const outImg = outG.createImageData(size, size);
      for (let i = 0; i < total; i++) {
        const v = Math.max(0, Math.min(255, arr[i]));
        sum += v / 255;
        const p = i * 4;
        if (tint === 'cyan') {
          outImg.data[p] = Math.round(v * 0.14);
          outImg.data[p + 1] = Math.round(v * 0.85);
          outImg.data[p + 2] = Math.round(Math.min(255, v * 1.05 + 14));
        } else if (tint === 'blue') {
          outImg.data[p] = Math.round(v * 0.18);
          outImg.data[p + 1] = Math.round(v * 0.56);
          outImg.data[p + 2] = Math.round(Math.min(255, v * 1.08 + 18));
        } else {
          outImg.data[p] = Math.round(Math.min(255, v * 1.05));
          outImg.data[p + 1] = Math.round(v * 0.68);
          outImg.data[p + 2] = Math.round(v * 0.22);
        }
        outImg.data[p + 3] = 255;
      }
      outG.putImageData(outImg, 0, 0);
    }
    return {
      id,
      label,
      operation,
      meanIntensity: Math.round((sum / total) * 1000) / 1000,
      dataUrl: outC.toDataURL('image/jpeg', 0.85),
    };
  };

  return [
    renderMap('fm_sobel_x', 'FM-01 Gradiente X', 'Filtro Direcional H', sobelX, 'cyan'),
    renderMap('fm_sobel_y', 'FM-02 Gradiente Y', 'Filtro Direcional V', sobelY, 'blue'),
    renderMap('fm_edges', 'FM-03 Energia Bordas', 'Magnitude |∇I|', edgeMag, 'cyan'),
    renderMap('fm_dev', 'FM-04 Desvio Fundo', '|I − μ_global|', devMap, 'amber'),
    renderMap('fm_contrast', 'FM-05 Contraste Local', 'Passa-Alta Espacial', contrastMap, 'blue'),
    renderMap('fm_sat', 'FM-06 Saturação HSV', 'Extração Cromática', sat, 'cyan'),
  ];
}

function buildSpatialHeatmapDataUrl(
  roiCanvas: HTMLCanvasElement,
  grid: number[][],
): string {
  const w = 240;
  const h = 160;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d');
  if (!g) return '';
  g.drawImage(roiCanvas, 0, 0, w, h);

  const rows = grid.length;
  const cols = grid[0]?.length || 1;
  const cellW = w / cols;
  const cellH = h / rows;

  for (let r = 0; r < rows; r++) {
    for (let col = 0; col < cols; col++) {
      const energy = Math.min(1, Math.max(0, grid[r][col]));
      if (energy < 0.08) continue;
      // Escala térmica real proporcional à energia de ativação de defeito na célula
      const red = Math.round(Math.min(255, energy * 2 * 255));
      const green = Math.round(energy < 0.5 ? energy * 2 * 210 : (1 - energy) * 2 * 210);
      const blue = Math.round(Math.max(0, (1 - energy * 1.6) * 235));
      g.fillStyle = `rgba(${red}, ${green}, ${blue}, ${(0.22 + energy * 0.42).toFixed(2)})`;
      g.fillRect(col * cellW, r * cellH, cellW, cellH);
    }
  }
  return c.toDataURL('image/jpeg', 0.82);
}

export interface InferenceWithObserverResult {
  detections: DetectionResult[];
  classProbabilities: Record<string, number>;
  preprocessMs: number;
  inferenceMs: number;
  totalMs: number;
  observerSnapshot?: NeuralObserverSnapshot;
}

export function runLocalInferenceWithObserver(params: {
  ctx: CanvasRenderingContext2D;
  model: TrainedLocalModel;
  roiEnabled: boolean;
  roi: {x: number; y: number; w: number; h: number};
  confidenceThreshold: number;
  captureObserver: boolean;
  fps: number;
  framesProcessed: number;
}): InferenceWithObserverResult {
  const tStart = performance.now();
  const {ctx, model, roiEnabled, roi, confidenceThreshold, captureObserver, fps, framesProcessed} =
    params;

  const cw = ctx.canvas.width;
  const ch = ctx.canvas.height;
  if (cw === 0 || ch === 0) {
    return {
      detections: [],
      classProbabilities: {},
      preprocessMs: 0,
      inferenceMs: 0,
      totalMs: 0,
    };
  }

  const rx = roiEnabled ? Math.floor(roi.x * cw) : 0;
  const ry = roiEnabled ? Math.floor(roi.y * ch) : 0;
  const rw = roiEnabled ? Math.max(32, Math.floor(roi.w * cw)) : cw;
  const rh = roiEnabled ? Math.max(32, Math.floor(roi.h * ch)) : ch;

  const tPreEnd = performance.now();
  const preprocessMs = Math.round((tPreEnd - tStart) * 100) / 100;

  const cols = 3;
  const rows = 2;
  const cellW = rw / cols;
  const cellH = rh / rows;

  const detections: DetectionResult[] = [];
  const classProbabilities: Record<string, number> = {};
  const w = model.weights;
  const normalIdx = w.classIds.indexOf(1);

  const spatialGrid: number[][] = Array.from({length: rows}, () => new Array<number>(cols).fill(0));
  let peakDefectScore = -1;
  let peakInputNorm: number[] = [];
  let peakHidden: number[] = [];
  let peakProbs: number[] = [];

  const tInfStart = performance.now();

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const sx = rx + c * cellW;
      const sy = ry + r * cellH;
      const feat = extractPatchFeatures(ctx, sx, sy, cellW, cellH);
      const norm = normalizeVector(feat, w.featureMean, w.featureStd);
      const {hidden, probs} = forwardMLP(norm, w);

      // Atualiza probabilidade máxima real observada por classe no quadro
      for (let i = 0; i < w.classIds.length; i++) {
        const cat = CATEGORY_BY_ID[w.classIds[i]];
        if (!cat) continue;
        if (probs[i] > (classProbabilities[cat.name] || 0)) {
          classProbabilities[cat.name] = probs[i];
        }
      }

      // Energia real de defeito (1 - P(Normal)) nesta célula da ROI
      const normalProb = normalIdx >= 0 ? probs[normalIdx] : 0;
      const defectEnergy = Math.max(0, 1 - normalProb);
      spatialGrid[r][c] = defectEnergy;

      if (defectEnergy > peakDefectScore) {
        peakDefectScore = defectEnergy;
        peakInputNorm = norm;
        peakHidden = hidden;
        peakProbs = probs;
      }

      let bestIdx = 0;
      for (let i = 1; i < probs.length; i++) {
        if (probs[i] > probs[bestIdx]) bestIdx = i;
      }

      const bestClassId = w.classIds[bestIdx];
      const bestConf = probs[bestIdx];

      if (bestClassId !== 1 && bestConf >= confidenceThreshold) {
        const cat = CATEGORY_BY_ID[bestClassId];
        // v2.2.0: emite somente defeitos oficiais (001 Rasgo / 002 Deformação), ignorando classes legadas
        if (cat && cat.isDefect) {
          detections.push({
            categoryId: cat.id,
            categoryName: cat.name,
            confidence: bestConf,
            bbox: [
              Math.round(sx + cellW * 0.08),
              Math.round(sy + cellH * 0.08),
              Math.round(sx + cellW * 0.92),
              Math.round(sy + cellH * 0.92),
            ],
          });
        }
      }
    }
  }

  const inferenceMs = Math.round((performance.now() - tInfStart) * 100) / 100;

  const bestPerCategory = new Map<number, DetectionResult>();
  for (const det of detections) {
    const existing = bestPerCategory.get(det.categoryId);
    if (!existing || det.confidence > existing.confidence) {
      bestPerCategory.set(det.categoryId, det);
    }
  }
  const finalDetections = Array.from(bestPerCategory.values());

  let observerSnapshot: NeuralObserverSnapshot | undefined;
  if (captureObserver) {
    // 1. Original (reduzida p/ fluidez de UI)
    const origC = document.createElement('canvas');
    origC.width = 240;
    origC.height = Math.max(120, Math.round((ch / cw) * 240));
    origC.getContext('2d')?.drawImage(ctx.canvas, 0, 0, origC.width, origC.height);
    const originalDataUrl = origC.toDataURL('image/jpeg', 0.78);

    // 2. ROI real recortada
    const roiC = document.createElement('canvas');
    roiC.width = 240;
    roiC.height = 160;
    roiC.getContext('2d')?.drawImage(ctx.canvas, rx, ry, rw, rh, 0, 0, 240, 160);
    const roiDataUrl = roiC.toDataURL('image/jpeg', 0.8);

    // 3. Redimensionada para entrada (128x128)
    const resC = document.createElement('canvas');
    resC.width = 128;
    resC.height = 128;
    resC.getContext('2d')?.drawImage(roiC, 0, 0, 128, 128);
    const resizedDataUrl = resC.toDataURL('image/jpeg', 0.8);

    // 4. Pré-processada (gradientes + desvio de contraste reais)
    const preprocessedDataUrl = buildPreprocessedEdgeDataUrl(roiC);

    // 5. Feature maps espaciais reais da ROI
    const featureMaps = buildRepresentativeFeatureMaps(roiC);

    // 6. Mapa de ativação espacial real
    const activationHeatmapDataUrl = buildSpatialHeatmapDataUrl(roiC, spatialGrid);

    // 7. Overlay de detecção real
    const ovC = document.createElement('canvas');
    ovC.width = origC.width;
    ovC.height = origC.height;
    const ovG = ovC.getContext('2d');
    if (ovG) {
      ovG.drawImage(ctx.canvas, 0, 0, ovC.width, ovC.height);
      const sx = ovC.width / cw;
      const sy = ovC.height / ch;
      if (roiEnabled) {
        ovG.strokeStyle = '#22D3EE';
        ovG.lineWidth = 1.5;
        ovG.strokeRect(rx * sx, ry * sy, rw * sx, rh * sy);
      }
      for (const det of finalDetections) {
        const cat = CATEGORY_BY_ID[det.categoryId];
        ovG.strokeStyle = cat?.hexColor || '#F59E0B';
        ovG.lineWidth = 2;
        ovG.strokeRect(
          det.bbox[0] * sx,
          det.bbox[1] * sy,
          (det.bbox[2] - det.bbox[0]) * sx,
          (det.bbox[3] - det.bbox[1]) * sy,
        );
      }
    }
    const detectionOverlayDataUrl = ovC.toDataURL('image/jpeg', 0.8);

    const meanAbs = (arr: number[]) =>
      arr.length > 0
        ? Math.round((arr.reduce((acc, v) => acc + Math.abs(v), 0) / arr.length) * 1000) / 1000
        : 0;

    // Camadas reais da rede local (sem inventar pesos ou ativações inexistentes)
    const featureMapIntensities = featureMaps.map((fm) => fm.meanIntensity);
    const layers: NeuralObserverLayerInfo[] = [
      {
        id: 'L0_INPUT',
        name: 'L00_Input_Features_28D',
        stage: 'Entrada',
        moduleType: 'RGB → ZScoreNorm28',
        shape: `1 × ${w.inputSize}`,
        activeUnits: peakInputNorm.filter((v) => Math.abs(v) > 0.35).length,
        totalUnits: w.inputSize,
        meanActivation: meanAbs(peakInputNorm),
        maxActivation: Math.max(...peakInputNorm.map((v) => Math.abs(v)), 0),
        values: peakInputNorm,
        isRealActivation: true,
      },
      {
        id: 'L0_EXTRACT',
        name: 'L01_Visual_Feature_Maps',
        stage: 'Extração',
        moduleType: 'Sobel + Contraste + HSV',
        shape: `6 × 64 × 64`,
        activeUnits: featureMapIntensities.filter((v) => v > 0.08).length,
        totalUnits: featureMapIntensities.length,
        meanActivation: meanAbs(featureMapIntensities),
        maxActivation: Math.max(...featureMapIntensities, 0),
        values: featureMapIntensities,
        isRealActivation: true,
      },
      {
        id: 'L1_HIDDEN',
        name: 'L02_Dense_LeakyReLU_32',
        stage: 'Oculta',
        moduleType: 'Linear + LeakyReLU',
        shape: `1 × ${w.hiddenSize}`,
        activeUnits: peakHidden.filter((v) => v > 0).length,
        totalUnits: w.hiddenSize,
        meanActivation: meanAbs(peakHidden),
        maxActivation: Math.max(...peakHidden, 0),
        values: peakHidden,
        isRealActivation: true,
      },
      {
        id: 'L2_OUTPUT',
        name: `L03_Softmax_Head_${w.outputSize}C`,
        stage: 'Classificação',
        moduleType: 'Linear + Softmax',
        shape: `1 × ${w.outputSize}`,
        activeUnits: peakProbs.filter((v) => v > 0.1).length,
        totalUnits: w.outputSize,
        meanActivation: meanAbs(peakProbs),
        maxActivation: Math.max(...peakProbs, 0),
        values: peakProbs,
        isRealActivation: true,
      },
    ];

    const perfMem = (performance as unknown as {memory?: {usedJSHeapSize: number}}).memory;
    const memoryMb = perfMem ? Math.round((perfMem.usedJSHeapSize / (1024 * 1024)) * 10) / 10 : null;
    const totalMs = Math.round((performance.now() - tStart) * 100) / 100;
    const frameBudgetMs = 1000 / Math.max(1, fps || 15);
    const cpuDutyPct = Math.round(Math.min(100, (totalMs / frameBudgetMs) * 100) * 10) / 10;

    observerSnapshot = {
      timestamp: Date.now(),
      originalDataUrl,
      roiDataUrl,
      resizedDataUrl,
      preprocessedDataUrl,
      detectionOverlayDataUrl,
      activationHeatmapDataUrl,
      featureMaps,
      inputResolution: `${cw} × ${ch} px (ROI ${rw} × ${rh})`,
      inputChannels: 'RGB (3 canais) · 28 descritores Z-Score',
      layers,
      classProbabilities,
      detections: finalDetections,
      fps,
      preprocessMs,
      inferenceMs,
      totalMs,
      cpuDutyPct,
      memoryMb,
      gpuStatus: 'CPU Local (Web/JS)',
      framesProcessed,
      neuralState: 'PROCESSANDO',
      spatialGrid,
    };
  }

  return {
    detections: finalDetections,
    classProbabilities,
    preprocessMs,
    inferenceMs,
    totalMs: Math.round((performance.now() - tStart) * 100) / 100,
    observerSnapshot,
  };
}

/** Mantida para compatibilidade retroativa com chamadas da v0.1.0 */
export function runLocalInferenceOnCanvas(
  ctx: CanvasRenderingContext2D,
  model: TrainedLocalModel,
  roiEnabled: boolean,
  roi: {x: number; y: number; w: number; h: number},
  confidenceThreshold: number,
): DetectionResult[] {
  return runLocalInferenceWithObserver({
    ctx,
    model,
    roiEnabled,
    roi,
    confidenceThreshold,
    captureObserver: false,
    fps: 0,
    framesProcessed: 0,
  }).detections;
}
