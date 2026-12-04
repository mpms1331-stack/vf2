import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {
  Activity,
  Camera,
  Cpu,
  Database,
  Download,
  FlaskConical,
  GitBranch,
  History,
  Monitor,
  Settings,
  ShieldCheck,
} from 'lucide-react';
import {
  ActiveTab,
  CATEGORY_BY_ID,
  CATEGORY_BY_NAME,
  DEFAULT_SETTINGS,
  DetectionEvent,
  DetectionResult,
  EpochMetricPoint,
  InspectionSettings,
  LabImage,
  LEARNING_FOLDERS,
  LearningSample,
  ModelGeneration,
  NeuralObserverSnapshot,
  NormalizedBBox,
  OccurrenceRecord,
  PAUSE_CODES,
  TrainedLocalModel,
  TrainingRunRecord,
} from './types';
import {
  clearAllAIDatabaseData,
  computeLearningStatistics,
  loadDetectionEvents,
  loadImages,
  loadLearningSamples,
  loadModelGenerations,
  loadModels,
  loadOccurrences,
  loadSettings,
  loadTrainingRuns,
  promoteGenerationInDB,
  removeImage,
  removeModel,
  saveDetectionEvent,
  saveImage,
  saveLearningSample,
  saveModel,
  saveModelGeneration,
  saveOccurrence,
  saveSettings,
  saveTrainingRun,
  setActiveModelInDB,
} from './engine/storage';
import {computeLearningPriority} from './engine/activeLearning';
import {computeDHashFromSource} from './engine/vision';
import {
  runLocalInferenceWithObserver,
  TrainingBundleResult,
} from './engine/localNeuralNet';
import {InspectionWorkspace} from './components/InspectionWorkspace';
import {NeuralObserverWorkspace} from './components/NeuralObserverWorkspace';
import {AILabWorkspace} from './components/AILabWorkspace';
import {ValidationCenterWorkspace} from './components/ValidationCenterWorkspace';
import {LearningDatabaseWorkspace} from './components/LearningDatabaseWorkspace';
import {ModelGenerationsWorkspace} from './components/ModelGenerationsWorkspace';
import {HistoryWorkspace} from './components/HistoryWorkspace';
import {SettingsWorkspace} from './components/SettingsWorkspace';
import {DesktopProjectWorkspace} from './components/DesktopProjectWorkspace';

function computeBBoxIoU(
  a: [number, number, number, number],
  b: [number, number, number, number],
): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
  const areaB = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('inspection');
  const [aiLabInitialTab, setAiLabInitialTab] = useState<'dataset' | 'training' | 'validation_photos'>('dataset');

  // Dados persistentes (IndexedDB v2 — migração não-destrutiva da v0.1.0)
  const [settings, setSettings] = useState<InspectionSettings>(DEFAULT_SETTINGS);
  const [images, setImages] = useState<LabImage[]>([]);
  const [models, setModels] = useState<TrainedLocalModel[]>([]);
  const [occurrences, setOccurrences] = useState<OccurrenceRecord[]>([]);
  const [detectionEvents, setDetectionEvents] = useState<DetectionEvent[]>([]);
  const [learningSamples, setLearningSamples] = useState<LearningSample[]>([]);
  const [generations, setGenerations] = useState<ModelGeneration[]>([]);
  const [trainingRuns, setTrainingRuns] = useState<TrainingRunRecord[]>([]);

  // Estado real da câmera (WebRTC getUserMedia — compatível com USB, DroidCam e Camo)
  const [availableCameras, setAvailableCameras] = useState<MediaDeviceInfo[]>([]);
  const [cameraConnected, setCameraConnected] = useState(false);
  const [cameraLabel, setCameraLabel] = useState('');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [actualFps, setActualFps] = useState(0);

  // Estado real de inspeção, pausa, Neural Observer e Human Feedback
  const [inspectionActive, setInspectionActive] = useState(false);
  const [framesAnalyzed, setFramesAnalyzed] = useState(0);
  const [defectsFound, setDefectsFound] = useState(0);
  const [occurrencesCount, setOccurrencesCount] = useState(0);
  const [lastPauseCode, setLastPauseCode] = useState('000');
  const [pauseBannerActive, setPauseBannerActive] = useState(false);
  const [latestDetections, setLatestDetections] = useState<DetectionResult[]>([]);
  const [inspectionNotice, setInspectionNotice] = useState<string | null>(null);

  const [observerSnapshot, setObserverSnapshot] = useState<NeuralObserverSnapshot | null>(null);
  const [activeFeedbackEvent, setActiveFeedbackEvent] = useState<DetectionEvent | null>(null);
  const [focusedValidationEventId, setFocusedValidationEventId] = useState<string | null>(null);

  const [liveTrainingProgress, setLiveTrainingProgress] = useState<{
    active: boolean;
    epoch: number;
    totalEpochs: number;
    latest?: EpochMetricPoint;
    history: EpochMetricPoint[];
  }>({active: false, epoch: 0, totalEpochs: 0, history: []});

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Referências mutáveis usadas no loop de alta frequência (requestAnimationFrame)
  const settingsRef = useRef(settings);
  const inspectionActiveRef = useRef(inspectionActive);
  const activeModelRef = useRef<TrainedLocalModel | null>(null);
  const learningSamplesRef = useRef<LearningSample[]>(learningSamples);
  const framesAnalyzedRef = useRef(0);
  const actualFpsRef = useRef(0);
  const consecutiveStreakRef = useRef<Map<string, number>>(new Map());
  const lastConfirmedTsRef = useRef<Map<string, number>>(new Map());
  const lastConfirmedBBoxRef = useRef<Map<string, [number, number, number, number]>>(new Map());

  const activeModel = useMemo(
    () => models.find((m) => m.isActive) || null,
    [models],
  );

  const productionGeneration = useMemo(
    () => generations.find((g) => g.status === 'production') || null,
    [generations],
  );

  const learningStats = useMemo(
    () => computeLearningStatistics(detectionEvents, learningSamples),
    [detectionEvents, learningSamples],
  );

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    inspectionActiveRef.current = inspectionActive;
  }, [inspectionActive]);

  useEffect(() => {
    activeModelRef.current = activeModel;
  }, [activeModel]);

  useEffect(() => {
    learningSamplesRef.current = learningSamples;
  }, [learningSamples]);

  useEffect(() => {
    actualFpsRef.current = actualFps;
  }, [actualFps]);

  // Carrega todos os dados persistidos (v0.1.0 + v0.2.0) ao inicializar
  useEffect(() => {
    Promise.all([
      loadSettings(),
      loadImages(),
      loadModels(),
      loadOccurrences(),
      loadDetectionEvents(),
      loadLearningSamples(),
      loadModelGenerations(),
      loadTrainingRuns(),
    ]).then(
      ([
        loadedSettings,
        loadedImages,
        loadedModels,
        loadedOcc,
        loadedEvents,
        loadedSamples,
        loadedGens,
        loadedRuns,
      ]) => {
        setSettings(loadedSettings);
        setImages(loadedImages);
        setModels(loadedModels);
        setOccurrences(loadedOcc);
        setDetectionEvents(loadedEvents);
        setLearningSamples(loadedSamples);
        setGenerations(loadedGens);
        setTrainingRuns(loadedRuns);
      },
    );
  }, []);

  const refreshCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === 'videoinput');
      setAvailableCameras(videoInputs);
    } catch {
      setAvailableCameras([]);
    }
  }, []);

  useEffect(() => {
    refreshCameras();
    const md = navigator.mediaDevices;
    if (md?.addEventListener) {
      md.addEventListener('devicechange', refreshCameras);
      return () => md.removeEventListener('devicechange', refreshCameras);
    }
  }, [refreshCameras]);

  const stopCamera = useCallback(() => {
    setInspectionActive(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraConnected(false);
    setCameraLabel('');
    setActualFps(0);
    setLatestDetections([]);
  }, []);

  const startCamera = useCallback(
    async (overrideSettings?: InspectionSettings) => {
      const cfg = overrideSettings || settingsRef.current;
      stopCamera();
      setCameraError(null);

      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError(
          'Este navegador não oferece suporte à captura de câmera (getUserMedia). Utilize a versão Desktop Windows ou navegador atualizado.',
        );
        return;
      }

      try {
        const videoConstraint: MediaTrackConstraints = {
          width: {ideal: cfg.cameraWidth},
          height: {ideal: cfg.cameraHeight},
          frameRate: {ideal: cfg.cameraFps},
        };
        if (cfg.cameraDeviceId) {
          videoConstraint.deviceId = {exact: cfg.cameraDeviceId};
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraint,
          audio: false,
        });

        streamRef.current = stream;
        const track = stream.getVideoTracks()[0];
        const trackSettings = track?.getSettings();
        setCameraLabel(
          `${track?.label || 'Câmera USB'} (${trackSettings?.width || cfg.cameraWidth}×${trackSettings?.height || cfg.cameraHeight})`,
        );

        if (track) {
          track.onended = () => {
            setCameraConnected(false);
            setInspectionActive(false);
            setCameraError(
              'A câmera foi desconectada. Reconecte o cabo USB ou reinicie o DroidCam/Camo e clique em "Conectar câmera".',
            );
          };
        }

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        setCameraConnected(true);
        await refreshCameras();
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Permissão negada ou câmera ocupada.';
        setCameraError(
          `Não foi possível abrir a câmera: ${msg}. Verifique se o dispositivo USB, DroidCam ou Camo está ativo.`,
        );
        setCameraConnected(false);
      }
    },
    [refreshCameras, stopCamera],
  );

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const handleToggleCamera = () => {
    if (cameraConnected) {
      stopCamera();
    } else {
      startCamera();
    }
  };

  // Loop de renderização ao vivo + Inferência Local + Neural Observer + Human Feedback
  useEffect(() => {
    if (!cameraConnected) return;

    let rafId = 0;
    let frameCounter = 0;
    let fpsStart = performance.now();
    let lastInferTime = 0;
    let currentDetections: DetectionResult[] = [];

    const renderLoop = (now: number) => {
      const video = videoRef.current;
      const canvas = overlayCanvasRef.current;

      if (video && video.readyState >= 2 && video.videoWidth > 0) {
        if (!scratchCanvasRef.current) {
          scratchCanvasRef.current = document.createElement('canvas');
        }
        const scratch = scratchCanvasRef.current;
        if (scratch.width !== video.videoWidth || scratch.height !== video.videoHeight) {
          scratch.width = video.videoWidth;
          scratch.height = video.videoHeight;
        }
        const sCtx = scratch.getContext('2d', {willReadFrequently: true});
        if (sCtx) {
          sCtx.drawImage(video, 0, 0, scratch.width, scratch.height);

          const model = activeModelRef.current;
          const cfg = settingsRef.current;
          if (inspectionActiveRef.current && model && now - lastInferTime >= 160) {
            lastInferTime = now;
            framesAnalyzedRef.current += 1;
            const frameNum = framesAnalyzedRef.current;
            const sampleEvery = Math.max(1, cfg.observerSampleEveryN || 4);
            const shouldCaptureObserver = cfg.observerEnabled && frameNum % sampleEvery === 0;

            const result = runLocalInferenceWithObserver({
              ctx: sCtx,
              model,
              roiEnabled: cfg.roiEnabled,
              roi: {x: cfg.roiX, y: cfg.roiY, w: cfg.roiW, h: cfg.roiH},
              confidenceThreshold: cfg.confidenceThreshold,
              captureObserver: shouldCaptureObserver,
              fps: actualFpsRef.current,
              framesProcessed: frameNum,
            });

            const detections = result.detections;
            currentDetections = detections;
            setLatestDetections(detections);
            setFramesAnalyzed(frameNum);
            if (result.observerSnapshot) {
              setObserverSnapshot(result.observerSnapshot);
            }

            if (detections.length > 0) {
              setDefectsFound((c) => c + detections.length);
            }

            // Confirmação por quadros consecutivos + cooldown anti-repetição
            const presentCats = new Map<string, DetectionResult>();
            for (const d of detections) {
              const prev = presentCats.get(d.categoryName);
              if (!prev || d.confidence > prev.confidence) {
                presentCats.set(d.categoryName, d);
              }
            }

            for (const key of Array.from(consecutiveStreakRef.current.keys())) {
              if (!presentCats.has(key)) {
                consecutiveStreakRef.current.set(key, 0);
                // Quando o defeito sai completamente de cena, libera o bloqueio de região
                const lastTs = lastConfirmedTsRef.current.get(key) || 0;
                if (performance.now() / 1000 - lastTs >= cfg.dedupCooldownSec * 0.5) {
                  lastConfirmedBBoxRef.current.delete(key);
                }
              }
            }

            const nowSec = performance.now() / 1000;
            for (const [catName, det] of presentCats.entries()) {
              const catMeta = CATEGORY_BY_NAME[catName];
              // v2.2.0: aceita exclusivamente defeitos ativos (001 Rasgo, 002 Deformação)
              if (!catMeta || !catMeta.isDefect) continue;

              const streak = (consecutiveStreakRef.current.get(catName) || 0) + 1;
              consecutiveStreakRef.current.set(catName, streak);

              if (streak >= cfg.consecutiveFrames) {
                const lastTs = lastConfirmedTsRef.current.get(catName) || 0;
                const prevBox = lastConfirmedBBoxRef.current.get(catName);
                let sameVisibleRegion = false;
                if (prevBox) {
                  const iou = computeBBoxIoU(prevBox, det.bbox);
                  const cx1 = (prevBox[0] + prevBox[2]) * 0.5;
                  const cy1 = (prevBox[1] + prevBox[3]) * 0.5;
                  const cx2 = (det.bbox[0] + det.bbox[2]) * 0.5;
                  const cy2 = (det.bbox[1] + det.bbox[3]) * 0.5;
                  const dist = Math.hypot(cx1 - cx2, cy1 - cy2);
                  sameVisibleRegion = iou >= 0.35 || dist < Math.max(40, scratch.width * 0.15);
                }

                // Enquanto o mesmo defeito permanecer visível na mesma região, renova o bloqueio sem duplicar
                if (sameVisibleRegion) {
                  lastConfirmedTsRef.current.set(catName, nowSec);
                  lastConfirmedBBoxRef.current.set(catName, det.bbox);
                  consecutiveStreakRef.current.set(catName, 0);
                  continue;
                }

                if (nowSec - lastTs >= cfg.dedupCooldownSec) {
                  lastConfirmedTsRef.current.set(catName, nowSec);
                  lastConfirmedBBoxRef.current.set(catName, det.bbox);
                  consecutiveStreakRef.current.set(catName, 0);

                  const pauseCode = catMeta.pauseCode;
                  const pauseDesc = catMeta.pauseDescription;

                  // 1. Fotografia ORIGINAL limpa (sem caixas desenhadas) para treinamento futuro
                  const originalImageDataUrl = scratch.toDataURL('image/jpeg', 0.9);
                  const dhash = computeDHashFromSource(scratch);

                  // 2. Recorte (crop) com 12% de margem contextual
                  const [x1, y1, x2, y2] = det.bbox;
                  const padX = Math.round((x2 - x1) * 0.12);
                  const padY = Math.round((y2 - y1) * 0.12);
                  const cx1 = Math.max(0, x1 - padX);
                  const cy1 = Math.max(0, y1 - padY);
                  const cw = Math.max(16, Math.min(scratch.width - cx1, x2 - x1 + padX * 2));
                  const ch = Math.max(16, Math.min(scratch.height - cy1, y2 - y1 + padY * 2));
                  const cropCanvas = document.createElement('canvas');
                  cropCanvas.width = cw;
                  cropCanvas.height = ch;
                  cropCanvas.getContext('2d')?.drawImage(scratch, cx1, cy1, cw, ch, 0, 0, cw, ch);
                  const cropImageDataUrl = cropCanvas.toDataURL('image/jpeg', 0.92);

                  // 3. Evidência anotada para o Histórico
                  const snapCanvas = document.createElement('canvas');
                  snapCanvas.width = scratch.width;
                  snapCanvas.height = scratch.height;
                  const snapCtx = snapCanvas.getContext('2d');
                  if (snapCtx) {
                    snapCtx.drawImage(scratch, 0, 0);
                    const color = catMeta?.hexColor || '#FB923C';
                    snapCtx.strokeStyle = color;
                    snapCtx.lineWidth = 3;
                    snapCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    snapCtx.fillStyle = color;
                    snapCtx.fillRect(x1, Math.max(0, y1 - 24), 190, 24);
                    snapCtx.fillStyle = '#080B10';
                    snapCtx.font = 'bold 14px "IBM Plex Sans", sans-serif';
                    snapCtx.fillText(
                      `${catName} ${(det.confidence * 100).toFixed(1)}%`,
                      x1 + 6,
                      Math.max(16, y1 - 7),
                    );
                  }

                  const nowDate = new Date();
                  const timestamp = `${nowDate.getFullYear()}-${String(nowDate.getMonth() + 1).padStart(2, '0')}-${String(nowDate.getDate()).padStart(2, '0')} ${String(nowDate.getHours()).padStart(2, '0')}:${String(nowDate.getMinutes()).padStart(2, '0')}:${String(nowDate.getSeconds()).padStart(2, '0')}`;
                  const occId = `occ_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;

                  const record: OccurrenceRecord = {
                    id: occId,
                    timestamp,
                    pauseCode,
                    pauseDescription: pauseDesc,
                    categoryName: catName,
                    confidence: det.confidence,
                    imageDataUrl: snapCanvas.toDataURL('image/jpeg', 0.85),
                    modelName: model.name,
                    pauseSimulated: true,
                  };

                  // 4. Calcula LEARNING PRIORITY real via Active Learning e cria DetectionEvent pendente
                  const currentSamples = learningSamplesRef.current;
                  const knownHashes = currentSamples.map((s) => s.dhash);
                  const catCounts: Record<string, number> = {};
                  const catTotals: Record<string, number> = {};
                  const catErrors: Record<string, number> = {};
                  for (const s of currentSamples) {
                    catCounts[s.validatedCategory] = (catCounts[s.validatedCategory] || 0) + 1;
                    catTotals[s.predictedCategory] = (catTotals[s.predictedCategory] || 0) + 1;
                    if (s.validationResult !== 'approved') {
                      catErrors[s.predictedCategory] = (catErrors[s.predictedCategory] || 0) + 1;
                    }
                  }
                  const catErrorRates: Record<string, number> = {};
                  for (const [k, tot] of Object.entries(catTotals)) {
                    catErrorRates[k] = (catErrors[k] || 0) / Math.max(1, tot);
                  }
                  const sortedProbs = Object.values(result.classProbabilities).sort((a, b) => b - a);
                  const priority = computeLearningPriority({
                    confidence: det.confidence,
                    predictedCategory: catName,
                    dhash,
                    knownHashes,
                    categorySampleCounts: catCounts,
                    categoryErrorRates: catErrorRates,
                    secondBestConfidence: sortedProbs[1],
                    highConfAuditRate: cfg.highConfAuditRate,
                  });

                  const bboxNorm: NormalizedBBox = {
                    xCenter: ((x1 + x2) / 2) / Math.max(1, scratch.width),
                    yCenter: ((y1 + y2) / 2) / Math.max(1, scratch.height),
                    width: (x2 - x1) / Math.max(1, scratch.width),
                    height: (y2 - y1) / Math.max(1, scratch.height),
                  };

                  const pendingEvent: DetectionEvent = {
                    id: `evt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
                    occurrenceId: occId,
                    pauseCode,
                    predictedCategory: catName,
                    confidence: det.confidence,
                    bboxNorm,
                    originalImageDataUrl,
                    cropImageDataUrl,
                    modelVersion: model.name,
                    dhash,
                    learningPriority: priority.score,
                    priorityLevel: priority.level,
                    priorityReasons: priority.reasons,
                    isAuditSample: priority.isAuditSample,
                    validationStatus: 'pending',
                    timestamp: nowDate.toISOString(),
                  };

                  setOccurrencesCount((c) => c + 1);
                  setLastPauseCode(pauseCode);
                  setPauseBannerActive(true);
                  setOccurrences((prev) => [record, ...prev]);
                  saveOccurrence(record).catch(() => {});

                  setDetectionEvents((prev) =>
                    [pendingEvent, ...prev].sort((a, b) => {
                      if (a.validationStatus === 'pending' && b.validationStatus !== 'pending') return -1;
                      if (a.validationStatus !== 'pending' && b.validationStatus === 'pending') return 1;
                      return b.learningPriority - a.learningPriority;
                    }),
                  );
                  saveDetectionEvent(pendingEvent).catch(() => {});

                  // Notificação NÃO-BLOQUEANTE se modo = notification
                  if (cfg.validationMode === 'notification') {
                    setActiveFeedbackEvent(pendingEvent);
                  }
                }
              }
            }
          } else if (!inspectionActiveRef.current && currentDetections.length > 0) {
            currentDetections = [];
            setLatestDetections([]);
          }

          // Renderiza no canvas visível da aba de inspeção
          if (canvas) {
            if (canvas.width !== scratch.width || canvas.height !== scratch.height) {
              canvas.width = scratch.width;
              canvas.height = scratch.height;
            }
            const ctx = canvas.getContext('2d');
            if (ctx) {
              ctx.drawImage(scratch, 0, 0);

              const cfg = settingsRef.current;
              if (cfg.roiEnabled) {
                const rx = cfg.roiX * canvas.width;
                const ry = cfg.roiY * canvas.height;
                const rw = cfg.roiW * canvas.width;
                const rh = cfg.roiH * canvas.height;
                const roiStroke = inspectionActiveRef.current ? '#06B6D4' : '#94A3B8';

                ctx.strokeStyle = roiStroke;
                ctx.lineWidth = 2;
                ctx.strokeRect(rx, ry, rw, rh);

                ctx.fillStyle = roiStroke;
                ctx.font = '600 13px "JetBrains Mono", monospace';
                ctx.fillText(
                  inspectionActiveRef.current ? 'ROI ATIVA' : 'ROI CONFIGURADA',
                  rx + 8,
                  Math.max(18, ry - 6),
                );
              }

              for (const det of currentDetections) {
                const [x1, y1, x2, y2] = det.bbox;
                const cat = CATEGORY_BY_ID[det.categoryId];
                const color = cat?.hexColor || '#FB923C';
                ctx.strokeStyle = color;
                ctx.lineWidth = 2.5;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                const label = `${det.categoryName} ${(det.confidence * 100).toFixed(1)}%`;
                ctx.font = '700 13px "IBM Plex Sans", sans-serif';
                const textW = ctx.measureText(label).width;
                const ly = Math.max(0, y1 - 24);
                ctx.fillStyle = color;
                ctx.fillRect(x1, ly, textW + 14, 24);
                ctx.fillStyle = '#080B10';
                ctx.fillText(label, x1 + 7, ly + 16);
              }
            }
          }
        }

        frameCounter++;
        const elapsed = now - fpsStart;
        if (elapsed >= 500) {
          setActualFps((frameCounter * 1000) / elapsed);
          frameCounter = 0;
          fpsStart = now;
        }
      }

      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [cameraConnected]);

  // Handlers de inspeção
  const handleStartInspection = () => {
    if (!cameraConnected) {
      setInspectionNotice(
        'Conecte uma câmera USB ou smartphone (DroidCam / Camo) antes de iniciar a inspeção.',
      );
      return;
    }
    if (!activeModel) {
      setInspectionNotice(
        'Nenhum modelo treinado está promovido para operação. Treine uma geração no Laboratório de IA e promova-a em Gerações de Modelos.',
      );
      return;
    }
    setInspectionNotice(null);
    consecutiveStreakRef.current.clear();
    setInspectionActive(true);
  };

  const handleStopInspection = () => {
    setInspectionActive(false);
    consecutiveStreakRef.current.clear();
  };

  const handleResetCounters = () => {
    framesAnalyzedRef.current = 0;
    setFramesAnalyzed(0);
    setDefectsFound(0);
    setOccurrencesCount(0);
    consecutiveStreakRef.current.clear();
    lastConfirmedTsRef.current.clear();
    lastConfirmedBBoxRef.current.clear();
  };

  const handleAcknowledgePause = () => {
    setPauseBannerActive(false);
    setLastPauseCode('000');
  };

  const handleCaptureCameraFrame = useCallback(() => {
    const scratch = scratchCanvasRef.current;
    if (!cameraConnected || !scratch || scratch.width === 0) return null;
    const dataUrl = scratch.toDataURL('image/jpeg', 0.92);
    const dhash = computeDHashFromSource(scratch);
    return {dataUrl, width: scratch.width, height: scratch.height, dhash};
  }, [cameraConnected]);

  // Human Feedback (SIM / NÃO + categoria / NÃO SEI) — tanto inline quanto na Central de Validação
  const handleSubmitFeedback = useCallback(
    async (params: {
      eventId: string;
      decision: 'confirmed' | 'corrected' | 'unsure';
      correctedCategory?: string;
      correctedBBoxNorm?: NormalizedBBox | null;
      operatorNotes?: string;
    }) => {
      const target = detectionEvents.find((e) => e.id === params.eventId);
      if (!target) return;

      const nowIso = new Date().toISOString();

      if (params.decision === 'unsure') {
        const updatedEvt: DetectionEvent = {
          ...target,
          validationStatus: 'pending',
          operatorNotes: params.operatorNotes ?? target.operatorNotes,
        };
        await saveDetectionEvent(updatedEvt);
        setDetectionEvents((prev) => prev.map((e) => (e.id === updatedEvt.id ? updatedEvt : e)));
        if (activeFeedbackEvent?.id === target.id) setActiveFeedbackEvent(null);
        return;
      }

      const finalCategory =
        params.decision === 'confirmed'
          ? target.predictedCategory
          : params.correctedCategory || 'Normal';
      const isNormal = finalCategory === 'Normal';
      const validationStatus =
        params.decision === 'confirmed'
          ? 'approved'
          : isNormal
            ? 'rejected'
            : 'corrected';

      const finalBBox: NormalizedBBox | null = isNormal
        ? null
        : (params.correctedBBoxNorm ?? target.bboxNorm);

      const updatedEvt: DetectionEvent = {
        ...target,
        validationStatus,
        validatedCategory: finalCategory,
        correctedBBoxNorm: finalBBox,
        operatorNotes: params.operatorNotes ?? target.operatorNotes,
        validatedAt: nowIso,
      };
      await saveDetectionEvent(updatedEvt);
      setDetectionEvents((prev) => prev.map((e) => (e.id === updatedEvt.id ? updatedEvt : e)));

      const learningFolder = LEARNING_FOLDERS[finalCategory] || 'NORMAL';
      const sample: LearningSample = {
        id: `ls_${target.id}`,
        eventId: target.id,
        sourceType:
          params.decision === 'confirmed'
            ? 'feedback_confirmed'
            : isNormal
              ? 'feedback_rejected'
              : 'feedback_corrected',
        originalImageDataUrl: target.originalImageDataUrl,
        cropImageDataUrl: target.cropImageDataUrl,
        predictedCategory: target.predictedCategory,
        validatedCategory: finalCategory,
        isNormal,
        bboxNorm: finalBBox,
        originalConfidence: target.confidence,
        validationResult: validationStatus,
        modelVersion: target.modelVersion,
        dhash: target.dhash,
        learningFolder,
        createdAt: nowIso,
      };
      await saveLearningSample(sample);
      setLearningSamples((prev) => {
        const filtered = prev.filter((s) => s.id !== sample.id);
        return [sample, ...filtered];
      });

      if (activeFeedbackEvent?.id === target.id) {
        setActiveFeedbackEvent(null);
      }
    },
    [detectionEvents, activeFeedbackEvent],
  );

  const handleOpenOccurrenceDetails = useCallback(
    (occurrenceId: string) => {
      const linked = detectionEvents.find((e) => e.occurrenceId === occurrenceId);
      if (linked) {
        setFocusedValidationEventId(linked.id);
      }
      setActiveTab('validation_center');
    },
    [detectionEvents],
  );

  // Persistência de configurações, imagens, gerações e modelos
  const handleChangeSettings = (partial: Partial<InspectionSettings>) => {
    setSettings((prev) => {
      const next = {...prev, ...partial};
      saveSettings(next).catch(() => {});
      return next;
    });
  };

  const handleAddImages = async (newImages: LabImage[]) => {
    for (const img of newImages) {
      await saveImage(img);
    }
    setImages((prev) => [...newImages, ...prev]);
  };

  const handleUpdateImage = async (updated: LabImage) => {
    await saveImage(updated);
    setImages((prev) => prev.map((img) => (img.id === updated.id ? updated : img)));
  };

  const handleDeleteImage = async (id: string) => {
    await removeImage(id);
    setImages((prev) => prev.filter((img) => img.id !== id));
  };

  // Nova geração treinada: NUNCA substitui produção automaticamente na v0.2.0!
  const handleGenerationTrained = async (bundle: TrainingBundleResult) => {
    await saveModel(bundle.model);
    await saveModelGeneration(bundle.generation);
    await saveTrainingRun(bundle.trainingRun);

    setModels((prev) => [bundle.model, ...prev]);
    setGenerations((prev) => [bundle.generation, ...prev]);
    setTrainingRuns((prev) => [bundle.trainingRun, ...prev]);
  };

  const handlePromoteGeneration = async (generationId: string) => {
    const targetGen = generations.find((g) => g.id === generationId);
    if (!targetGen) return;
    const updatedGens = await promoteGenerationInDB(generationId);
    setGenerations(updatedGens);

    // Garante que o modelo vinculado a esta geração esteja ativo para inspeção
    const updatedModels = await setActiveModelInDB(targetGen.modelId);
    setModels(updatedModels);
    setInspectionNotice(null);
  };

  const handleRollbackGeneration = async (generationId: string) => {
    await handlePromoteGeneration(generationId);
  };

  const handleActivateModel = async (modelId: string) => {
    const updated = await setActiveModelInDB(modelId);
    setModels(updated);
    setInspectionNotice(null);
  };

  const handleDeleteModel = async (modelId: string) => {
    await removeModel(modelId);
    setModels((prev) => prev.filter((m) => m.id !== modelId));
    if (activeModel?.id === modelId) {
      setInspectionActive(false);
    }
  };

  // Importa uma foto da Central de Validação diretamente para o Dataset do Laboratório de IA
  const handleImportValidationEventToLab = async (ev: DetectionEvent): Promise<LabImage> => {
    const targetCatName = ev.validatedCategory || ev.predictedCategory;
    const cat = CATEGORY_BY_NAME[targetCatName] || CATEGORY_BY_ID[3];
    const isNormal = !cat.isDefect;
    const bbox = ev.correctedBBoxNorm ?? ev.bboxNorm;
    const created: LabImage = {
      id: `val_lab_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      filename: `validacao_${cat.name.toLowerCase()}_${ev.id.slice(-6)}.jpg`,
      dataUrl: ev.originalImageDataUrl,
      categoryId: cat.id,
      isNormal,
      source: 'camera',
      width: settingsRef.current.cameraWidth || 1280,
      height: settingsRef.current.cameraHeight || 720,
      dhash: ev.dhash,
      split: 'unassigned',
      annotations:
        !isNormal && bbox
          ? [
              {
                id: `box_${Date.now()}`,
                categoryId: cat.id,
                xCenter: bbox.xCenter,
                yCenter: bbox.yCenter,
                width: bbox.width,
                height: bbox.height,
              },
            ]
          : [],
      createdAt: new Date().toISOString(),
    };
    await saveImage(created);
    setImages((prev) => [created, ...prev]);
    return created;
  };

  // Limpa integralmente todos os dados da IA (imagens, validações, treinamentos, modelos, ocorrências)
  const handleClearAIDatabase = async () => {
    setInspectionActive(false);
    consecutiveStreakRef.current.clear();
    lastConfirmedTsRef.current.clear();
    lastConfirmedBBoxRef.current.clear();
    framesAnalyzedRef.current = 0;

    await clearAllAIDatabaseData();

    setImages([]);
    setModels([]);
    setOccurrences([]);
    setDetectionEvents([]);
    setLearningSamples([]);
    setGenerations([]);
    setTrainingRuns([]);
    setObserverSnapshot(null);
    setActiveFeedbackEvent(null);
    setFocusedValidationEventId(null);
    setLatestDetections([]);
    setPauseBannerActive(false);
    setLastPauseCode('000');
    setFramesAnalyzed(0);
    setDefectsFound(0);
    setOccurrencesCount(0);
    setInspectionNotice(null);
    setLiveTrainingProgress({active: false, epoch: 0, totalEpochs: 0, history: []});
  };

  // 8 seções oficiais da v0.2.0 + Desktop Windows
  const sidebarItems: Array<{
    id: ActiveTab;
    label: string;
    icon: React.ComponentType<{className?: string}>;
    badgeCount?: number;
  }> = [
    {id: 'inspection', label: 'Inspeção', icon: Camera},
    {id: 'neural_observer', label: 'Neural Observer', icon: Cpu},
    {id: 'ai_lab', label: 'Laboratório de IA', icon: FlaskConical},
    {
      id: 'validation_center',
      label: 'Central de Validação',
      icon: ShieldCheck,
      badgeCount: learningStats.pendingReview,
    },
    {id: 'learning_database', label: 'Base de Aprendizagem', icon: Database},
    {id: 'model_generations', label: 'Gerações de Modelos', icon: GitBranch},
    {id: 'history', label: 'Histórico', icon: History},
    {id: 'settings', label: 'Configurações', icon: Settings},
    {id: 'desktop', label: 'Desktop Windows', icon: Monitor},
  ];

  // Top bar mantém contrato limpo de 3 zonas (Wordmark — 4 atalhos principais — 1 CTA)
  const topQuickNav: Array<{id: ActiveTab; label: string}> = [
    {id: 'inspection', label: 'Inspeção'},
    {id: 'neural_observer', label: 'Neural Observer'},
    {id: 'validation_center', label: 'Central de Validação'},
    {id: 'model_generations', label: 'Gerações'},
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#060A12] text-slate-100">
      {/* Elemento de vídeo persistente (mantém stream ativo entre trocas de módulo) */}
      <video ref={videoRef} playsInline muted className="hidden" />

      {/* Top Bar: contrato rigoroso de 3 zonas */}
      <header className="sticky top-0 z-30 flex items-center justify-between gap-8 px-6 h-14 bg-[#0B111E] border-b border-[#172235]">
        <button
          type="button"
          onClick={() => setActiveTab('inspection')}
          className="text-base font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0 flex items-center gap-2"
        >
          <Activity className="w-4 h-4 text-cyan-400" />
          VISION FABRIC AI
        </button>

        <nav className="hidden md:flex items-center gap-6">
          {topQuickNav.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'border-cyan-400 text-cyan-300'
                    : 'border-transparent text-slate-400 hover:text-slate-100'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center shrink-0">
          <a
            href="/api/desktop/download"
            download="VISION_FABRIC_AI_v2.2.0_Windows.zip"
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-950 bg-cyan-400 hover:bg-cyan-300 rounded transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Baixar Desktop v2.2.0 .ZIP
          </a>
        </div>
      </header>

      {/* Faixa de telemetria industrial (indicadores reais sem pílulas) */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-2 bg-[#080D17] border-b border-[#172235] text-xs">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="font-mono text-cyan-400 font-semibold">v2.2.0 · 2 Classes</span>
          <span className="text-slate-700" aria-hidden="true">·</span>
          <span className={cameraConnected ? 'text-emerald-400 font-medium' : 'text-slate-400'}>
            {cameraConnected ? 'Câmera: Conectada' : 'Câmera: Desconectada'}
          </span>
          <span className="text-slate-700" aria-hidden="true">·</span>
          <span className={activeModel ? 'text-cyan-300 font-medium' : 'text-amber-400 font-medium'}>
            {productionGeneration
              ? `Produção: ${productionGeneration.generationName}`
              : activeModel
                ? `IA Ativa: ${activeModel.name}`
                : 'IA: Sem geração em produção'}
          </span>
          <span className="text-slate-700" aria-hidden="true">·</span>
          <span className={inspectionActive ? 'text-emerald-400 font-medium' : 'text-slate-400'}>
            {inspectionActive ? 'Inspeção: Ativa' : 'Inspeção: Interrompida'}
          </span>
        </div>

        <div className="flex items-center gap-4 font-mono tabular-nums text-slate-400">
          <button
            type="button"
            onClick={() => setActiveTab('validation_center')}
            className={
              learningStats.pendingReview > 0
                ? 'text-amber-400 hover:text-amber-300 font-semibold'
                : 'text-slate-400 hover:text-slate-200'
            }
          >
            Pendentes: {learningStats.pendingReview}
          </button>
          <span className="text-slate-700" aria-hidden="true">·</span>
          <span>
            Último código:{' '}
            <strong className={lastPauseCode === '000' ? 'text-emerald-400' : 'text-red-400'}>
              {lastPauseCode}
            </strong>
          </span>
          <span className="text-slate-700" aria-hidden="true">·</span>
          <span>
            FPS: <strong className="text-slate-200">{actualFps.toFixed(1)}</strong>
          </span>
        </div>
      </div>

      {/* Corpo com menu lateral industrial dos 8 módulos oficiais + conteúdo */}
      <div className="flex-1 flex flex-col lg:flex-row min-h-0">
        <aside className="lg:w-56 shrink-0 bg-[#080D17] border-b lg:border-b-0 lg:border-r border-[#172235] p-2.5 flex lg:flex-col gap-1 overflow-x-auto">
          <div className="hidden lg:block px-2.5 py-1.5 text-[11px] font-medium text-slate-500">
            Módulos · v2.2.0
          </div>
          {sidebarItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  if (item.id === 'ai_lab') setAiLabInitialTab('dataset');
                  setActiveTab(item.id);
                }}
                className={`flex items-center justify-between gap-2 px-3 py-2 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-[#111827] border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </span>
                {item.badgeCount !== undefined && item.badgeCount > 0 && (
                  <span className="font-mono tabular-nums text-[11px] font-semibold text-amber-400">
                    {item.badgeCount}
                  </span>
                )}
              </button>
            );
          })}
        </aside>

        <main className="flex-1 min-w-0 overflow-y-auto">
          {activeTab === 'inspection' && (
            <InspectionWorkspace
              videoRef={videoRef}
              cameraConnected={cameraConnected}
              cameraError={cameraError}
              cameraLabel={cameraLabel}
              actualFps={actualFps}
              activeModel={activeModel}
              productionGenerationName={productionGeneration?.generationName || null}
              inspectionActive={inspectionActive}
              framesAnalyzed={framesAnalyzed}
              defectsFound={defectsFound}
              occurrencesCount={occurrencesCount}
              lastPauseCode={lastPauseCode}
              pauseBannerActive={pauseBannerActive}
              latestDetections={latestDetections}
              recentOccurrences={occurrences}
              settings={settings}
              activeFeedbackEvent={activeFeedbackEvent}
              onInlineFeedback={async (decision, correctedCategory) => {
                if (!activeFeedbackEvent) return;
                await handleSubmitFeedback({
                  eventId: activeFeedbackEvent.id,
                  decision,
                  correctedCategory,
                });
              }}
              onOpenEventInValidation={(eventId) => {
                setFocusedValidationEventId(eventId);
                setActiveTab('validation_center');
              }}
              onOpenOccurrenceDetails={handleOpenOccurrenceDetails}
              onToggleCamera={handleToggleCamera}
              onStartInspection={handleStartInspection}
              onStopInspection={handleStopInspection}
              onResetCounters={handleResetCounters}
              onAcknowledgePause={handleAcknowledgePause}
              onUpdateRoi={(roi) => handleChangeSettings(roi)}
              onGoToAILab={() => {
                setAiLabInitialTab('dataset');
                setActiveTab('ai_lab');
              }}
              onGoToNeuralObserver={() => setActiveTab('neural_observer')}
              inspectionNotice={inspectionNotice}
              onDismissNotice={() => setInspectionNotice(null)}
              overlayCanvasRef={overlayCanvasRef}
            />
          )}

          {activeTab === 'neural_observer' && (
            <NeuralObserverWorkspace
              snapshot={observerSnapshot}
              activeModel={activeModel}
              inspectionActive={inspectionActive}
              cameraConnected={cameraConnected}
              settings={settings}
              onUpdateSettings={handleChangeSettings}
              trainingRuns={trainingRuns}
              liveTrainingProgress={liveTrainingProgress}
            />
          )}

          {activeTab === 'ai_lab' && (
            <AILabWorkspace
              images={images}
              detectionEvents={detectionEvents}
              learningSamples={learningSamples}
              models={models}
              generations={generations}
              initialSubTab={aiLabInitialTab}
              cameraConnected={cameraConnected}
              onCaptureCameraFrame={handleCaptureCameraFrame}
              onAddImages={handleAddImages}
              onUpdateImage={handleUpdateImage}
              onDeleteImage={handleDeleteImage}
              onImportValidationEventToLab={handleImportValidationEventToLab}
              onClearAIDatabase={handleClearAIDatabase}
              onTrainingStateChange={(active) => {
                setLiveTrainingProgress((prev) =>
                  active
                    ? {active: true, epoch: 0, totalEpochs: 0, history: []}
                    : {...prev, active: false},
                );
              }}
              onTrainingEpochProgress={(pt, totalEpochs) => {
                setLiveTrainingProgress((prev) => ({
                  active: true,
                  epoch: pt.epoch,
                  totalEpochs,
                  latest: pt,
                  history: [...prev.history, pt],
                }));
              }}
              onGenerationTrained={handleGenerationTrained}
              onActivateModel={handleActivateModel}
              onDeleteModel={handleDeleteModel}
              onGoToGenerations={() => setActiveTab('model_generations')}
            />
          )}

          {activeTab === 'validation_center' && (
            <ValidationCenterWorkspace
              events={detectionEvents}
              focusedEventId={focusedValidationEventId}
              onClearFocus={() => setFocusedValidationEventId(null)}
              onSubmitFeedback={handleSubmitFeedback}
            />
          )}

          {activeTab === 'learning_database' && (
            <LearningDatabaseWorkspace
              samples={learningSamples}
              stats={learningStats}
              onOpenTraining={() => {
                setAiLabInitialTab('training');
                setActiveTab('ai_lab');
              }}
            />
          )}

          {activeTab === 'model_generations' && (
            <ModelGenerationsWorkspace
              generations={generations}
              onPromoteGeneration={handlePromoteGeneration}
              onRollbackGeneration={handleRollbackGeneration}
            />
          )}

          {activeTab === 'history' && (
            <HistoryWorkspace
              occurrences={occurrences}
              onOpenOccurrenceDetails={handleOpenOccurrenceDetails}
            />
          )}

          {activeTab === 'settings' && (
            <SettingsWorkspace
              settings={settings}
              availableCameras={availableCameras}
              onRefreshCameras={refreshCameras}
              onChangeSettings={handleChangeSettings}
              onReconnectCamera={() => startCamera(settings)}
            />
          )}

          {activeTab === 'desktop' && <DesktopProjectWorkspace />}
        </main>
      </div>
    </div>
  );
}
