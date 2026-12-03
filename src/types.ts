export interface CategoryDef {
  id: number;
  name: string;
  isDefect: boolean;
  yoloClassId: number | null;
  pauseCode: string;
  pauseDescription: string;
  hexColor: string;
}

export const CATEGORIES: CategoryDef[] = [
  {
    id: 1,
    name: 'Normal',
    isDefect: false,
    yoloClassId: null,
    pauseCode: '000',
    pauseDescription: 'Operação normal',
    hexColor: '#10B981',
  },
  {
    id: 2,
    name: 'Mancha',
    isDefect: true,
    yoloClassId: 0,
    pauseCode: '001',
    pauseDescription: 'Mancha identificada',
    hexColor: '#F59E0B',
  },
  {
    id: 3,
    name: 'Rasgo',
    isDefect: true,
    yoloClassId: 1,
    pauseCode: '002',
    pauseDescription: 'Rasgo identificado',
    hexColor: '#EF4444',
  },
  {
    id: 4,
    name: 'Furo',
    isDefect: true,
    yoloClassId: 2,
    pauseCode: '004',
    pauseDescription: 'Furo identificado',
    hexColor: '#EC4899',
  },
  {
    id: 5,
    name: 'Risco',
    isDefect: true,
    yoloClassId: 3,
    pauseCode: '003',
    pauseDescription: 'Risco identificado',
    hexColor: '#38BDF8',
  },
  {
    id: 6,
    name: 'Deformação',
    isDefect: true,
    yoloClassId: 4,
    pauseCode: '005',
    pauseDescription: 'Deformação identificada',
    hexColor: '#A855F7',
  },
  {
    id: 7,
    name: 'Outro defeito',
    isDefect: true,
    yoloClassId: 5,
    pauseCode: '999',
    pauseDescription: 'Defeito não classificado',
    hexColor: '#FB923C',
  },
];

export const LEARNING_FOLDERS: Record<string, string> = {
  Normal: 'NORMAL',
  Mancha: 'MANCHA',
  Rasgo: 'RASGO',
  Furo: 'FURO',
  Risco: 'RISCO',
  'Deformação': 'DEFORMACAO',
  'Outro defeito': 'OUTROS',
  PENDING_REVIEW: 'PENDING_REVIEW',
  REJECTED_PREDICTIONS: 'REJECTED_PREDICTIONS',
};

export const PAUSE_CODES: Record<string, string> = {
  '000': 'Operação normal',
  '001': 'Mancha identificada',
  '002': 'Rasgo identificado',
  '003': 'Risco identificado',
  '004': 'Furo identificado',
  '005': 'Deformação identificada',
  '999': 'Defeito não classificado',
};

export const CATEGORY_BY_ID: Record<number, CategoryDef> = Object.fromEntries(
  CATEGORIES.map((c) => [c.id, c]),
);

export const CATEGORY_BY_NAME: Record<string, CategoryDef> = Object.fromEntries(
  CATEGORIES.map((c) => [c.name, c]),
);

export interface AnnotationBox {
  id: string;
  categoryId: number;
  xCenter: number; // 0..1
  yCenter: number; // 0..1
  width: number;   // 0..1
  height: number;  // 0..1
}

export interface NormalizedBBox {
  xCenter: number;
  yCenter: number;
  width: number;
  height: number;
}

export interface LabImage {
  id: string;
  filename: string;
  dataUrl: string;
  categoryId: number;
  isNormal: boolean;
  source: 'import' | 'camera';
  width: number;
  height: number;
  dhash: string;
  split: 'unassigned' | 'train' | 'val' | 'test';
  annotations: AnnotationBox[];
  createdAt: string;
}

export interface SerializedMLPWeights {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  classIds: number[]; // category IDs mapped to output neuron indices (includes Normal=1)
  featureMean: number[];
  featureStd: number[];
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
}

export interface TrainedLocalModel {
  id: string;
  name: string;
  architecture: string;
  epochs: number;
  batchSize: number;
  imgSize: number;
  trainSamples: number;
  valSamples: number;
  finalLoss: number;
  valAccuracy: number;
  createdAt: string;
  isActive: boolean;
  weights: SerializedMLPWeights;
}

export interface InspectionSettings {
  cameraDeviceId: string;
  cameraWidth: number;
  cameraHeight: number;
  cameraFps: number;
  confidenceThreshold: number;
  consecutiveFrames: number;
  dedupCooldownSec: number;
  roiEnabled: boolean;
  roiX: number;
  roiY: number;
  roiW: number;
  roiH: number;
  simulatePauseSignal: boolean;
  plcProtocol: string;
  plcHost: string;
  plcPort: number;
  // v0.2.0
  validationMode: 'notification' | 'queue';
  observerEnabled: boolean;
  observerSampleEveryN: number;
  highConfAuditRate: number;
}

export const DEFAULT_SETTINGS: InspectionSettings = {
  cameraDeviceId: '',
  cameraWidth: 1280,
  cameraHeight: 720,
  cameraFps: 30,
  confidenceThreshold: 0.55,
  consecutiveFrames: 3,
  dedupCooldownSec: 4,
  roiEnabled: true,
  roiX: 0.1,
  roiY: 0.1,
  roiW: 0.8,
  roiH: 0.8,
  simulatePauseSignal: true,
  plcProtocol: 'SIMULATED',
  plcHost: '192.168.0.10',
  plcPort: 502,
  validationMode: 'notification',
  observerEnabled: true,
  observerSampleEveryN: 4,
  highConfAuditRate: 0.05,
};

export interface DetectionResult {
  categoryId: number;
  categoryName: string;
  confidence: number;
  bbox: [number, number, number, number]; // x1, y1, x2, y2 in canvas pixels
}

export interface OccurrenceRecord {
  id: string;
  timestamp: string;
  pauseCode: string;
  pauseDescription: string;
  categoryName: string;
  confidence: number;
  imageDataUrl: string;
  modelName: string;
  pauseSimulated: boolean;
}

// ======================================================================
// v0.2.0 — Neural Observer, Human Feedback, Active Learning & Generations
// ======================================================================

export type ValidationStatus = 'pending' | 'approved' | 'rejected' | 'corrected';
export type PriorityLevel = 'ALTA' | 'MÉDIA' | 'BAIXA' | 'AUDITORIA';

export interface DetectionEvent {
  id: string;
  occurrenceId: string;
  pauseCode: string;
  predictedCategory: string;
  confidence: number;
  bboxNorm: NormalizedBBox;
  originalImageDataUrl: string;
  cropImageDataUrl: string;
  modelVersion: string;
  dhash: string;
  learningPriority: number; // 0..100
  priorityLevel: PriorityLevel;
  priorityReasons: string[];
  isAuditSample: boolean;
  validationStatus: ValidationStatus;
  validatedCategory?: string;
  correctedBBoxNorm?: NormalizedBBox | null;
  operatorNotes?: string;
  timestamp: string;
  validatedAt?: string;
}

export interface LearningSample {
  id: string;
  eventId: string;
  sourceType: 'feedback_confirmed' | 'feedback_corrected' | 'feedback_rejected';
  originalImageDataUrl: string;
  cropImageDataUrl: string;
  predictedCategory: string;
  validatedCategory: string;
  isNormal: boolean;
  bboxNorm: NormalizedBBox | null;
  originalConfidence: number;
  validationResult: 'approved' | 'corrected' | 'rejected';
  modelVersion: string;
  dhash: string;
  learningFolder: string;
  createdAt: string;
}

export interface EpochMetricPoint {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  precision: number;
  recall: number;
  map50: number;
  valAccuracy: number;
}

export interface TrainingRunRecord {
  id: string;
  generationId: string;
  generationName: string;
  baseModel: string;
  epochs: number;
  trainImages: number;
  valImages: number;
  testImages: number;
  startedAt: string;
  finishedAt: string;
  status: 'completed' | 'stopped' | 'failed';
  metricsHistory: EpochMetricPoint[];
  summary: string;
}

export type GenerationStatus =
  | 'production'
  | 'evaluated'
  | 'regression_blocked'
  | 'candidate'
  | 'archived';

export interface EvaluationMetricsSummary {
  precision: number;
  recall: number;
  map50: number;
  accuracy: number;
  falsePositives: number;
  falseNegatives: number;
  loss?: number;
}

export interface ModelGeneration {
  id: string;
  generationName: string; // VISION AI GEN 001, GEN 002...
  parentModel: string;
  trainingDate: string;
  totalImages: number;
  classDistribution: Record<string, number>;
  epochs: number;
  trainMetrics: {loss: number; samples: number};
  valMetrics: EvaluationMetricsSummary;
  testMetrics: EvaluationMetricsSummary;
  perClassMetrics: Record<string, number>;
  status: GenerationStatus;
  notes: string;
  modelId: string;
  weights: SerializedMLPWeights;
}

export interface NeuralObserverLayerInfo {
  id: string;
  name: string;
  stage: 'Entrada' | 'Extração' | 'Oculta' | 'Classificação';
  moduleType: string;
  shape: string;
  activeUnits: number;
  totalUnits: number;
  meanActivation: number;
  maxActivation: number;
  values: number[];
  isRealActivation: boolean;
}

export interface RepresentativeFeatureMap {
  id: string;
  label: string;
  operation: string;
  meanIntensity: number;
  dataUrl: string;
}

export interface NeuralObserverSnapshot {
  timestamp: number;
  originalDataUrl: string;
  roiDataUrl: string;
  resizedDataUrl: string;
  preprocessedDataUrl: string;
  detectionOverlayDataUrl: string;
  activationHeatmapDataUrl: string;
  featureMaps: RepresentativeFeatureMap[];
  inputResolution: string;
  inputChannels: string;
  layers: NeuralObserverLayerInfo[];
  classProbabilities: Record<string, number>;
  detections: DetectionResult[];
  fps: number;
  preprocessMs: number;
  inferenceMs: number;
  totalMs: number;
  cpuDutyPct: number | null;
  memoryMb: number | null;
  gpuStatus: string;
  framesProcessed: number;
  neuralState: 'PROCESSANDO' | 'STANDBY' | 'TREINANDO';
  spatialGrid: number[][];
}

export interface LearningStatistics {
  totalValidated: number;
  aiHits: number;
  falsePositives: number;
  falseNegatives: number;
  correctionsToOtherClass: number;
  pendingReview: number;
  hitRate: number;
  folderCounts: Record<string, number>;
  hardestCategories: Array<{category: string; errors: number; total: number; errorRate: number}>;
  accuracyTimeline: Array<{index: number; cumulativeHitRate: number; timestamp: string}>;
}

export type ActiveTab =
  | 'inspection'
  | 'neural_observer'
  | 'ai_lab'
  | 'validation_center'
  | 'learning_database'
  | 'model_generations'
  | 'history'
  | 'settings'
  | 'desktop';
