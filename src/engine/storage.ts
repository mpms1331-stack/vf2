import {
  CATEGORIES,
  DEFAULT_SETTINGS,
  DetectionEvent,
  InspectionSettings,
  LabImage,
  LEARNING_FOLDERS,
  LearningSample,
  LearningStatistics,
  ModelGeneration,
  OccurrenceRecord,
  TrainedLocalModel,
  TrainingRunRecord,
} from '../types';

const DB_NAME = 'vision_fabric_ai_v010';
const DB_VERSION = 2; // Migração não-destrutiva v0.1.0 (v1) -> v0.2.0 (v2)

const STORE_IMAGES = 'images';
const STORE_MODELS = 'models';
const STORE_OCCURRENCES = 'occurrences';
const STORE_SETTINGS = 'settings';

// Novos object stores v0.2.0
const STORE_DETECTION_EVENTS = 'detection_events';
const STORE_LEARNING_SAMPLES = 'learning_samples';
const STORE_MODEL_GENERATIONS = 'model_generations';
const STORE_TRAINING_RUNS = 'training_runs';

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      // Preserva integralmente os stores da v0.1.0
      if (!db.objectStoreNames.contains(STORE_IMAGES)) {
        db.createObjectStore(STORE_IMAGES, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_MODELS)) {
        db.createObjectStore(STORE_MODELS, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_OCCURRENCES)) {
        db.createObjectStore(STORE_OCCURRENCES, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_SETTINGS)) {
        db.createObjectStore(STORE_SETTINGS, {keyPath: 'key'});
      }
      // Cria os novos stores da v0.2.0 sem apagar dados antigos
      if (!db.objectStoreNames.contains(STORE_DETECTION_EVENTS)) {
        db.createObjectStore(STORE_DETECTION_EVENTS, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_LEARNING_SAMPLES)) {
        db.createObjectStore(STORE_LEARNING_SAMPLES, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_MODEL_GENERATIONS)) {
        db.createObjectStore(STORE_MODEL_GENERATIONS, {keyPath: 'id'});
      }
      if (!db.objectStoreNames.contains(STORE_TRAINING_RUNS)) {
        db.createObjectStore(STORE_TRAINING_RUNS, {keyPath: 'id'});
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function getAllFromStore<T>(storeName: string): Promise<T[]> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).getAll();
    req.onsuccess = () => resolve((req.result as T[]) || []);
    req.onerror = () => reject(req.error);
  });
}

async function putInStore<T>(storeName: string, value: T): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).put(value);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function deleteFromStore(storeName: string, id: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function clearStore(storeName: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/**
 * Remove integralmente todos os registros de treinamento, imagens, fotos de validação,
 * base de aprendizagem, gerações de modelo, históricos de treino e ocorrências.
 * Preserva apenas as configurações operacionais de câmera/ROI/CLP (STORE_SETTINGS).
 */
export async function clearAllAIDatabaseData(): Promise<void> {
  const storesToClear = [
    STORE_IMAGES,
    STORE_MODELS,
    STORE_OCCURRENCES,
    STORE_DETECTION_EVENTS,
    STORE_LEARNING_SAMPLES,
    STORE_MODEL_GENERATIONS,
    STORE_TRAINING_RUNS,
  ];
  for (const store of storesToClear) {
    await clearStore(store);
  }
}

// ------------------------------------------------------------------
// v0.1.0 Stores (preservados integralmente)
// ------------------------------------------------------------------
export async function loadSettings(): Promise<InspectionSettings> {
  try {
    const db = await openDB();
    const saved = await new Promise<InspectionSettings | null>((resolve, reject) => {
      const tx = db.transaction(STORE_SETTINGS, 'readonly');
      const req = tx.objectStore(STORE_SETTINGS).get('main');
      req.onsuccess = () => resolve(req.result ? (req.result.value as InspectionSettings) : null);
      req.onerror = () => reject(req.error);
    });
    return saved ? {...DEFAULT_SETTINGS, ...saved} : {...DEFAULT_SETTINGS};
  } catch {
    return {...DEFAULT_SETTINGS};
  }
}

export async function saveSettings(settings: InspectionSettings): Promise<void> {
  await putInStore(STORE_SETTINGS, {key: 'main', value: settings});
}

export async function loadImages(): Promise<LabImage[]> {
  const items = await getAllFromStore<LabImage>(STORE_IMAGES);
  return items.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function saveImage(image: LabImage): Promise<void> {
  await putInStore(STORE_IMAGES, image);
}

export async function removeImage(id: string): Promise<void> {
  await deleteFromStore(STORE_IMAGES, id);
}

export async function loadModels(): Promise<TrainedLocalModel[]> {
  const items = await getAllFromStore<TrainedLocalModel>(STORE_MODELS);
  return items.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function saveModel(model: TrainedLocalModel): Promise<void> {
  await putInStore(STORE_MODELS, model);
}

export async function setActiveModelInDB(modelId: string): Promise<TrainedLocalModel[]> {
  const models = await loadModels();
  const updated = models.map((m) => ({...m, isActive: m.id === modelId}));
  for (const m of updated) {
    await saveModel(m);
  }
  return updated;
}

export async function removeModel(id: string): Promise<void> {
  await deleteFromStore(STORE_MODELS, id);
}

export async function loadOccurrences(): Promise<OccurrenceRecord[]> {
  const items = await getAllFromStore<OccurrenceRecord>(STORE_OCCURRENCES);
  return items.sort((a, b) => b.timestamp.localeCompare(a.timestamp));
}

export async function saveOccurrence(occ: OccurrenceRecord): Promise<void> {
  await putInStore(STORE_OCCURRENCES, occ);
}

// ------------------------------------------------------------------
// v0.2.0 Stores (Human Feedback, Learning Database, Generations, Runs)
// ------------------------------------------------------------------
export async function loadDetectionEvents(): Promise<DetectionEvent[]> {
  const items = await getAllFromStore<DetectionEvent>(STORE_DETECTION_EVENTS);
  return items.sort((a, b) => {
    if (a.validationStatus === 'pending' && b.validationStatus !== 'pending') return -1;
    if (a.validationStatus !== 'pending' && b.validationStatus === 'pending') return 1;
    if (b.learningPriority !== a.learningPriority) return b.learningPriority - a.learningPriority;
    return b.timestamp.localeCompare(a.timestamp);
  });
}

export async function saveDetectionEvent(evt: DetectionEvent): Promise<void> {
  await putInStore(STORE_DETECTION_EVENTS, evt);
}

export async function loadLearningSamples(): Promise<LearningSample[]> {
  const items = await getAllFromStore<LearningSample>(STORE_LEARNING_SAMPLES);
  return items.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function saveLearningSample(sample: LearningSample): Promise<void> {
  await putInStore(STORE_LEARNING_SAMPLES, sample);
}

export async function loadModelGenerations(): Promise<ModelGeneration[]> {
  const items = await getAllFromStore<ModelGeneration>(STORE_MODEL_GENERATIONS);
  return items.sort((a, b) => b.trainingDate.localeCompare(a.trainingDate));
}

export async function saveModelGeneration(gen: ModelGeneration): Promise<void> {
  await putInStore(STORE_MODEL_GENERATIONS, gen);
}

export async function promoteGenerationInDB(generationId: string): Promise<ModelGeneration[]> {
  const gens = await loadModelGenerations();
  const updated = gens.map((g): ModelGeneration => {
    if (g.id === generationId) {
      return {...g, status: 'production'};
    }
    if (g.status === 'production') {
      return {...g, status: 'archived'};
    }
    return g;
  });
  for (const g of updated) {
    await saveModelGeneration(g);
  }
  return updated;
}

export async function loadTrainingRuns(): Promise<TrainingRunRecord[]> {
  const items = await getAllFromStore<TrainingRunRecord>(STORE_TRAINING_RUNS);
  return items.sort((a, b) => b.startedAt.localeCompare(a.startedAt));
}

export async function saveTrainingRun(run: TrainingRunRecord): Promise<void> {
  await putInStore(STORE_TRAINING_RUNS, run);
}

// ------------------------------------------------------------------
// Estatísticas reais de Aprendizado Contínuo (zero dados inventados)
// ------------------------------------------------------------------
export function computeLearningStatistics(
  events: DetectionEvent[],
  samples: LearningSample[],
): LearningStatistics {
  const pendingReview = events.filter((e) => e.validationStatus === 'pending').length;
  const validatedChrono = [...samples].sort((a, b) => a.createdAt.localeCompare(b.createdAt));

  let aiHits = 0;
  let falsePositives = 0;
  let falseNegatives = 0;
  let correctionsToOtherClass = 0;

  const folderCounts: Record<string, number> = {};
  for (const folder of Object.values(LEARNING_FOLDERS)) {
    folderCounts[folder] = 0;
  }
  folderCounts.PENDING_REVIEW = pendingReview;

  const catStats: Record<string, {errors: number; total: number}> = {};
  for (const c of CATEGORIES) {
    catStats[c.name] = {errors: 0, total: 0};
  }

  const accuracyTimeline: Array<{index: number; cumulativeHitRate: number; timestamp: string}> = [];

  validatedChrono.forEach((s, idx) => {
    const mappedFolder = LEARNING_FOLDERS[s.validatedCategory];
    if (mappedFolder) {
      folderCounts[mappedFolder] = (folderCounts[mappedFolder] || 0) + 1;
    }

    if (!catStats[s.predictedCategory]) {
      catStats[s.predictedCategory] = {errors: 0, total: 0};
    }
    catStats[s.predictedCategory].total += 1;

    if (s.validationResult === 'approved') {
      aiHits += 1;
    } else if (s.validationResult === 'rejected') {
      falsePositives += 1;
      catStats[s.predictedCategory].errors += 1;
      folderCounts.REJECTED_PREDICTIONS = (folderCounts.REJECTED_PREDICTIONS || 0) + 1;
    } else if (s.validationResult === 'corrected') {
      correctionsToOtherClass += 1;
      catStats[s.predictedCategory].errors += 1;
      folderCounts.REJECTED_PREDICTIONS = (folderCounts.REJECTED_PREDICTIONS || 0) + 1;
      if (s.predictedCategory === 'Normal' && s.validatedCategory !== 'Normal') {
        falseNegatives += 1;
      }
    }

    accuracyTimeline.push({
      index: idx + 1,
      cumulativeHitRate: aiHits / (idx + 1),
      timestamp: s.createdAt,
    });
  });

  const totalValidated = validatedChrono.length;
  const hitRate = totalValidated > 0 ? aiHits / totalValidated : 0;

  const hardestCategories = Object.entries(catStats)
    .filter(([, v]) => v.total > 0)
    .map(([category, v]) => ({
      category,
      errors: v.errors,
      total: v.total,
      errorRate: v.errors / v.total,
    }))
    .sort((a, b) => b.errorRate - a.errorRate || b.errors - a.errors);

  return {
    totalValidated,
    aiHits,
    falsePositives,
    falseNegatives,
    correctionsToOtherClass,
    pendingReview,
    hitRate,
    folderCounts,
    hardestCategories,
    accuracyTimeline,
  };
}
