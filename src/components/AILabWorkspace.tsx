import React, {useMemo, useRef, useState} from 'react';
import {
  AlertTriangle,
  ArrowDownToLine,
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  FolderArchive,
  Play,
  ShieldCheck,
  Square,
  Trash2,
  Undo2,
  Upload,
} from 'lucide-react';
import {
  AnnotationBox,
  CATEGORIES,
  CATEGORY_BY_ID,
  DetectionEvent,
  EpochMetricPoint,
  LabImage,
  LearningSample,
  ModelGeneration,
  TrainedLocalModel,
} from '../types';
import {
  buildYoloDatasetZip,
  computeDHashFromSource,
  loadImageElement,
} from '../engine/vision';
import {
  TrainingBundleResult,
  trainLocalNeuralModel,
  validateLabDatasetForTraining,
} from '../engine/localNeuralNet';

interface AILabWorkspaceProps {
  images: LabImage[];
  detectionEvents: DetectionEvent[];
  learningSamples: LearningSample[];
  models: TrainedLocalModel[];
  generations: ModelGeneration[];
  initialSubTab?: 'dataset' | 'training' | 'validation_photos';
  cameraConnected: boolean;
  onCaptureCameraFrame: () => {dataUrl: string; width: number; height: number; dhash: string} | null;
  onAddImages: (newImages: LabImage[]) => Promise<void>;
  onUpdateImage: (updated: LabImage) => Promise<void>;
  onDeleteImage: (id: string) => Promise<void>;
  onImportValidationEventToLab: (event: DetectionEvent) => Promise<LabImage>;
  onClearAIDatabase: () => Promise<void>;
  onTrainingStateChange: (active: boolean) => void;
  onTrainingEpochProgress: (pt: EpochMetricPoint, totalEpochs: number) => void;
  onGenerationTrained: (bundle: TrainingBundleResult) => Promise<void>;
  onActivateModel: (modelId: string) => Promise<void>;
  onDeleteModel: (modelId: string) => Promise<void>;
  onGoToGenerations: () => void;
}

export const AILabWorkspace: React.FC<AILabWorkspaceProps> = ({
  images,
  detectionEvents,
  learningSamples,
  models,
  generations,
  initialSubTab = 'dataset',
  cameraConnected,
  onCaptureCameraFrame,
  onAddImages,
  onUpdateImage,
  onDeleteImage,
  onImportValidationEventToLab,
  onClearAIDatabase,
  onTrainingStateChange,
  onTrainingEpochProgress,
  onGenerationTrained,
  onActivateModel,
  onDeleteModel,
  onGoToGenerations,
}) => {
  const [subTab, setSubTab] = useState<'dataset' | 'training' | 'validation_photos'>(initialSubTab);
  const [importCategoryId, setImportCategoryId] = useState<number>(3);
  const [filterType, setFilterType] = useState<'all' | 'normal' | 'defect'>('all');
  const [filterCategoryId, setFilterCategoryId] = useState<number>(0);
  const [selectedImageId, setSelectedImageId] = useState<string | null>(null);
  const [boxCategoryId, setBoxCategoryId] = useState<number>(3);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [valPhotoFilter, setValPhotoFilter] = useState<'all' | DetectionEvent['validationStatus']>('all');
  const [selectedValEventId, setSelectedValEventId] = useState<string | null>(null);
  const [importingEventId, setImportingEventId] = useState<string | null>(null);
  const [showClearModal, setShowClearModal] = useState(false);
  const [clearingDb, setClearingDb] = useState(false);

  // Estado de desenho de caixa delimitadora manual
  const canvasBoxRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{x: number; y: number} | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{x: number; y: number} | null>(null);

  // Estado de treinamento real
  const [modelName, setModelName] = useState('');
  const [yoloArch, setYoloArch] = useState('yolov8n.pt');
  const [epochs, setEpochs] = useState(40);
  const [imgSize, setImgSize] = useState(640);
  const [batchSize, setBatchSize] = useState(8);
  const [isTraining, setIsTraining] = useState(false);
  const stopTrainRef = useRef(false);
  const [trainProgress, setTrainProgress] = useState<{
    epoch: number;
    totalEpochs: number;
    trainLoss: number;
    valAccuracy: number;
  } | null>(null);
  const [lossHistory, setLossHistory] = useState<number[]>([]);
  const [trainLogs, setTrainLogs] = useState<string[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const filteredImages = useMemo(() => {
    return images.filter((img) => {
      if (filterType === 'normal' && !img.isNormal) return false;
      if (filterType === 'defect' && img.isNormal) return false;
      if (filterCategoryId !== 0 && img.categoryId !== filterCategoryId) return false;
      return true;
    });
  }, [images, filterType, filterCategoryId]);

  const selectedImage = useMemo(
    () => images.find((i) => i.id === selectedImageId) || filteredImages[0] || null,
    [images, selectedImageId, filteredImages],
  );

  const categoryCounts = useMemo(() => {
    const counts = new Map<number, number>();
    for (const c of CATEGORIES) counts.set(c.id, 0);
    for (const img of images) {
      counts.set(img.categoryId, (counts.get(img.categoryId) || 0) + 1);
    }
    return counts;
  }, [images]);

  const trainingValidation = useMemo(
    () => validateLabDatasetForTraining(images, learningSamples),
    [images, learningSamples],
  );

  const filteredValEvents = useMemo(() => {
    if (valPhotoFilter === 'all') return detectionEvents;
    return detectionEvents.filter((ev) => ev.validationStatus === valPhotoFilter);
  }, [detectionEvents, valPhotoFilter]);

  const selectedValEvent = useMemo(() => {
    if (selectedValEventId) {
      const match =
        filteredValEvents.find((ev) => ev.id === selectedValEventId) ||
        detectionEvents.find((ev) => ev.id === selectedValEventId);
      if (match) return match;
    }
    return filteredValEvents[0] || null;
  }, [filteredValEvents, detectionEvents, selectedValEventId]);

  const handleImportValEvent = async (ev: DetectionEvent) => {
    if (importingEventId) return;
    setImportingEventId(ev.id);
    try {
      const created = await onImportValidationEventToLab(ev);
      setSelectedImageId(created.id);
      setSubTab('dataset');
      setStatusMessage(
        `Foto da Central de Validação (${ev.validatedCategory || ev.predictedCategory}) enviada para o Dataset do Laboratório.`,
      );
    } finally {
      setImportingEventId(null);
    }
  };

  const handleConfirmClearDatabase = async () => {
    if (clearingDb || isTraining) return;
    setClearingDb(true);
    try {
      await onClearAIDatabase();
      setSelectedImageId(null);
      setSelectedValEventId(null);
      setTrainProgress(null);
      setLossHistory([]);
      setTrainLogs([]);
      setShowClearModal(false);
      setStatusMessage(
        'Base de dados da IA limpa com sucesso. Imagens, fotos de validação, treinamentos e modelos foram removidos.',
      );
    } finally {
      setClearingDb(false);
    }
  };

  const handleFileImport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    const cat = CATEGORY_BY_ID[importCategoryId];
    const created: LabImage[] = [];

    for (const file of Array.from(files)) {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error('Erro ao ler arquivo'));
        reader.readAsDataURL(file);
      });
      const imgEl = await loadImageElement(dataUrl);
      const dhash = computeDHashFromSource(imgEl);
      created.push({
        id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        filename: file.name,
        dataUrl,
        categoryId: cat.id,
        isNormal: !cat.isDefect,
        source: 'import',
        width: imgEl.naturalWidth,
        height: imgEl.naturalHeight,
        dhash,
        split: 'unassigned',
        annotations: [],
        createdAt: new Date().toISOString(),
      });
    }

    await onAddImages(created);
    if (created[0]) setSelectedImageId(created[0].id);
    setStatusMessage(`${created.length} imagem(ns) importada(s) na categoria "${cat.name}".`);
    e.target.value = '';
  };

  const handleCaptureFromCamera = async () => {
    const captured = onCaptureCameraFrame();
    if (!captured) {
      setStatusMessage('Conecte a câmera na aba Inspeção antes de capturar fotografias.');
      return;
    }
    const cat = CATEGORY_BY_ID[importCategoryId];
    const newImg: LabImage = {
      id: `cam_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      filename: `captura_${new Date().toISOString().slice(11, 19).replace(/:/g, '')}.jpg`,
      dataUrl: captured.dataUrl,
      categoryId: cat.id,
      isNormal: !cat.isDefect,
      source: 'camera',
      width: captured.width,
      height: captured.height,
      dhash: captured.dhash,
      split: 'unassigned',
      annotations: [],
      createdAt: new Date().toISOString(),
    };
    await onAddImages([newImg]);
    setSelectedImageId(newImg.id);
    setStatusMessage(`Fotografia capturada da câmera como "${cat.name}".`);
  };

  const handleChangeSelectedImageCategory = async (newCatId: number) => {
    if (!selectedImage) return;
    const cat = CATEGORY_BY_ID[newCatId];
    const isNormal = !cat.isDefect;
    const updated: LabImage = {
      ...selectedImage,
      categoryId: newCatId,
      isNormal,
      // Regra obrigatória: imagens normais nunca recebem caixas de defeito
      annotations: isNormal ? [] : selectedImage.annotations,
    };
    await onUpdateImage(updated);
    if (!isNormal) setBoxCategoryId(newCatId);
  };

  const getRelPoint = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = canvasBoxRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return null;
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!selectedImage || selectedImage.isNormal) return;
    const pt = getRelPoint(e);
    if (pt) {
      setDragStart(pt);
      setDragCurrent(pt);
    }
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragStart) return;
    const pt = getRelPoint(e);
    if (pt) setDragCurrent(pt);
  };

  const handleCanvasMouseUp = async () => {
    if (!selectedImage || selectedImage.isNormal || !dragStart || !dragCurrent) {
      setDragStart(null);
      setDragCurrent(null);
      return;
    }
    const x1 = Math.min(dragStart.x, dragCurrent.x);
    const y1 = Math.min(dragStart.y, dragCurrent.y);
    const w = Math.abs(dragCurrent.x - dragStart.x);
    const h = Math.abs(dragCurrent.y - dragStart.y);
    setDragStart(null);
    setDragCurrent(null);

    if (w < 0.025 || h < 0.025) return;

    const newBox: AnnotationBox = {
      id: `box_${Date.now()}`,
      categoryId: boxCategoryId,
      xCenter: x1 + w / 2,
      yCenter: y1 + h / 2,
      width: w,
      height: h,
    };

    await onUpdateImage({
      ...selectedImage,
      annotations: [...selectedImage.annotations, newBox],
    });
  };

  const handleUndoBox = async () => {
    if (!selectedImage || selectedImage.annotations.length === 0) return;
    await onUpdateImage({
      ...selectedImage,
      annotations: selectedImage.annotations.slice(0, -1),
    });
  };

  const handleClearBoxes = async () => {
    if (!selectedImage || selectedImage.annotations.length === 0) return;
    await onUpdateImage({...selectedImage, annotations: []});
  };

  const handleExportYoloZip = async () => {
    try {
      const {blob, trainCount, valCount, testCount} = await buildYoloDatasetZip(images);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'dataset_yolo_vision_fabric_ai.zip';
      a.click();
      URL.revokeObjectURL(url);
      setStatusMessage(
        `Dataset YOLO exportado (70/20/10 anti-duplicação): ${trainCount} treino, ${valCount} validação, ${testCount} teste.`,
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : 'Falha ao exportar dataset YOLO.');
    }
  };

  const handleStartTraining = async () => {
    if (!trainingValidation.ready || isTraining) return;
    setIsTraining(true);
    onTrainingStateChange(true);
    stopTrainRef.current = false;
    setLossHistory([]);

    const nextGenNum = generations.length + 1;
    const generationName = `VISION AI GEN ${String(nextGenNum).padStart(3, '0')}`;
    const prodGen = generations.find((g) => g.status === 'production') || null;
    const parentModel = prodGen ? prodGen.generationName : yoloArch;

    setTrainLogs([
      `Iniciando treinamento da geração ${generationName} (origem: ${parentModel})...`,
      `Dataset combinado: ${trainingValidation.totalImages} imagens (${trainingValidation.normalImages} normais, ${trainingValidation.totalAnnotations} anotações, ${trainingValidation.validatedLearningSamples} da Base Validada).`,
    ]);

    try {
      const bundle = await trainLocalNeuralModel({
        images,
        learningSamples,
        modelName: modelName.trim() || generationName,
        generationName,
        parentModel,
        productionGeneration: prodGen,
        epochs,
        batchSize,
        imgSize,
        shouldStop: () => stopTrainRef.current,
        onProgress: (p) => {
          setTrainProgress(p);
          setLossHistory((prev) => [...prev, p.trainLoss]);
          onTrainingEpochProgress(
            {
              epoch: p.epoch,
              trainLoss: p.trainLoss,
              valLoss: p.valLoss,
              precision: p.precision,
              recall: p.recall,
              map50: p.map50,
              valAccuracy: p.valAccuracy,
            },
            p.totalEpochs,
          );
          if (p.epoch === 1 || p.epoch % 5 === 0 || p.epoch === p.totalEpochs) {
            setTrainLogs((prev) => [
              ...prev,
              `Época ${p.epoch}/${p.totalEpochs} — Loss: ${p.trainLoss.toFixed(4)} · ValLoss: ${p.valLoss.toFixed(4)} · mAP50: ${(p.map50 * 100).toFixed(1)}% · Prec: ${(p.precision * 100).toFixed(1)}%`,
            ]);
          }
        },
      });

      await onGenerationTrained(bundle);
      setTrainLogs((prev) => [
        ...prev,
        `Geração "${bundle.generation.generationName}" salva (mAP50 teste: ${(bundle.generation.testMetrics.map50 * 100).toFixed(1)}%).`,
        `Regra v0.2.0: Produção NÃO foi substituída automaticamente. ${bundle.regressionVerdict}`,
      ]);
      setStatusMessage(
        `${bundle.generation.generationName} concluída. Abra "Gerações de Modelos" para comparar métricas e aprovar a promoção.`,
      );
      setModelName('');
    } catch (err) {
      setTrainLogs((prev) => [
        ...prev,
        `Erro: ${err instanceof Error ? err.message : 'Falha no treinamento.'}`,
      ]);
    } finally {
      setIsTraining(false);
      onTrainingStateChange(false);
    }
  };

  const handleStopTraining = () => {
    stopTrainRef.current = true;
    setTrainLogs((prev) => [...prev, 'Interrupção solicitada pelo operador...']);
  };

  // Curva SVG real da perda de treinamento
  const lossPath = useMemo(() => {
    if (lossHistory.length < 2) return '';
    const maxL = Math.max(...lossHistory, 0.001);
    const minL = Math.min(...lossHistory, 0);
    const range = Math.max(0.001, maxL - minL);
    return lossHistory
      .map((val, i) => {
        const x = (i / (lossHistory.length - 1)) * 280;
        const y = 84 - ((val - minL) / range) * 72;
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
  }, [lossHistory]);

  return (
    <div className="flex flex-col gap-5 p-6 max-w-[1600px] mx-auto w-full">
      {/* Cabeçalho e abas internas do Laboratório */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Laboratório de Inteligência Artificial</h1>
          <p className="text-xs text-slate-400 mt-1">
            Coleta de imagens (000 Normal · 001 Rasgo · 002 Deformação), fotos da Central de Validação, preparação YOLO (nc=2) e treinamento local.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1 p-1 bg-[#0D121B] border border-slate-800 rounded-md">
            <button
              type="button"
              onClick={() => setSubTab('dataset')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded transition-colors whitespace-nowrap ${
                subTab === 'dataset'
                  ? 'bg-slate-800 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              1. Imagens e Anotação ({images.length})
            </button>
            <button
              type="button"
              onClick={() => setSubTab('training')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded transition-colors whitespace-nowrap ${
                subTab === 'training'
                  ? 'bg-slate-800 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              2. Treinamento e Modelos ({models.length})
            </button>
            <button
              type="button"
              onClick={() => setSubTab('validation_photos')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded transition-colors whitespace-nowrap inline-flex items-center gap-1.5 ${
                subTab === 'validation_photos'
                  ? 'bg-slate-800 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              3. Fotos da Validação ({detectionEvents.length})
            </button>
          </div>

          <button
            type="button"
            disabled={isTraining}
            onClick={() => setShowClearModal(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-rose-950/70 hover:bg-rose-900/90 text-rose-200 border border-rose-700/70 rounded transition-colors disabled:opacity-40 whitespace-nowrap shrink-0"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Limpar Dados
          </button>
        </div>
      </div>

      {statusMessage && (
        <div className="flex items-center justify-between px-4 py-2.5 bg-[#0D121B] border border-cyan-800/60 rounded text-xs text-cyan-200">
          <span>{statusMessage}</span>
          <button
            type="button"
            onClick={() => setStatusMessage(null)}
            className="text-slate-400 hover:text-slate-200"
          >
            Fechar
          </button>
        </div>
      )}

      {subTab === 'dataset' ? (
        <div className="flex flex-col gap-4">
          {/* Barra de importação, captura e exportação YOLO */}
          <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-[#0D121B] border border-slate-800 rounded-md">
            <div className="flex flex-wrap items-center gap-2.5">
              <label className="text-xs text-slate-400">Categoria inicial:</label>
              <select
                value={importCategoryId}
                onChange={(e) => setImportCategoryId(Number(e.target.value))}
                className="bg-[#080B10] border border-slate-700 rounded px-3 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
              >
                {CATEGORIES.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                onChange={handleFileImport}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-[#151D2C] hover:bg-[#1C273B] text-slate-100 border border-slate-700 rounded transition-colors whitespace-nowrap"
              >
                <Upload className="w-3.5 h-3.5" />
                Importar do computador
              </button>

              <button
                type="button"
                onClick={handleCaptureFromCamera}
                disabled={!cameraConnected}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors disabled:opacity-40 whitespace-nowrap"
              >
                <Camera className="w-3.5 h-3.5" />
                Capturar da câmera
              </button>
            </div>

            <button
              type="button"
              onClick={handleExportYoloZip}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-[#151D2C] hover:bg-[#1C273B] text-cyan-300 border border-cyan-800/70 rounded transition-colors whitespace-nowrap"
            >
              <FolderArchive className="w-3.5 h-3.5" />
              Exportar dataset YOLO (70/20/10 .ZIP)
            </button>
          </div>

          {/* Contagem por categoria (metadados limpos sem pílulas) */}
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 px-1 text-xs text-slate-400">
            <span className="font-medium text-slate-300">Contagem por categoria:</span>
            {CATEGORIES.map((cat) => (
              <span key={cat.id} className="font-mono tabular-nums">
                <span style={{color: cat.hexColor}}>{cat.name}</span>:{' '}
                <strong className="text-slate-200">{categoryCounts.get(cat.id) || 0}</strong>
              </span>
            ))}
          </div>

          {/* Área dividida: Galeria à esquerda | Ferramenta de Anotação à direita */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Galeria */}
            <div className="lg:col-span-4 bg-[#0D121B] border border-slate-800 rounded-md p-4 flex flex-col gap-3">
              <div className="flex items-center gap-2">
                <select
                  value={filterType}
                  onChange={(e) => setFilterType(e.target.value as 'all' | 'normal' | 'defect')}
                  className="flex-1 bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-xs text-slate-200"
                >
                  <option value="all">Todas (Normais + Defeitos)</option>
                  <option value="normal">Somente Normais</option>
                  <option value="defect">Somente Defeituosas</option>
                </select>
                <select
                  value={filterCategoryId}
                  onChange={(e) => setFilterCategoryId(Number(e.target.value))}
                  className="flex-1 bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-xs text-slate-200"
                >
                  <option value={0}>Todas categorias</option>
                  {CATEGORIES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>

              {filteredImages.length === 0 ? (
                <div className="py-12 text-center text-xs text-slate-500">
                  Nenhuma imagem neste filtro. Importe fotos do computador ou capture da câmera ao vivo.
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2.5 max-h-[520px] overflow-y-auto pr-1">
                  {filteredImages.map((img) => {
                    const cat = CATEGORY_BY_ID[img.categoryId];
                    const isSelected = selectedImage?.id === img.id;
                    return (
                      <button
                        key={img.id}
                        type="button"
                        onClick={() => setSelectedImageId(img.id)}
                        className={`text-left rounded overflow-hidden border transition-colors bg-[#080B10] ${
                          isSelected
                            ? 'border-cyan-400'
                            : 'border-slate-800 hover:border-slate-600'
                        }`}
                      >
                        <div className="aspect-[4/3] bg-black overflow-hidden">
                          <img
                            src={img.dataUrl}
                            alt={img.filename}
                            className="w-full h-full object-cover"
                          />
                        </div>
                        <div className="p-2">
                          <p className="text-[11px] font-medium text-slate-200 truncate">
                            {img.filename}
                          </p>
                          <p className="text-[11px] text-slate-400 mt-0.5 flex items-center justify-between">
                            <span style={{color: cat?.hexColor || '#94A3B8'}}>
                              {cat?.name || 'Histórico (legado)'}
                            </span>
                            <span className="font-mono tabular-nums">
                              {img.isNormal ? 'Normal' : `${img.annotations.length} cx`}
                            </span>
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Ferramenta de anotação manual */}
            <div className="lg:col-span-8 bg-[#0D121B] border border-slate-800 rounded-md p-4 flex flex-col gap-3">
              {selectedImage ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800">
                    <div className="flex flex-wrap items-center gap-3">
                      <label className="text-xs text-slate-400">Classificação:</label>
                      <select
                        value={selectedImage.categoryId}
                        onChange={(e) => handleChangeSelectedImageCategory(Number(e.target.value))}
                        className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-xs text-slate-100"
                      >
                        {CATEGORIES.map((c) => (
                          <option key={c.id} value={c.id}>
                            {c.name}
                          </option>
                        ))}
                      </select>

                      {!selectedImage.isNormal && (
                        <>
                          <label className="text-xs text-slate-400">Classe da caixa:</label>
                          <select
                            value={boxCategoryId}
                            onChange={(e) => setBoxCategoryId(Number(e.target.value))}
                            className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-xs text-slate-100"
                          >
                            {CATEGORIES.filter((c) => c.isDefect).map((c) => (
                              <option key={c.id} value={c.id}>
                                {c.name}
                              </option>
                            ))}
                          </select>
                        </>
                      )}
                    </div>

                    <div className="flex items-center gap-2">
                      {!selectedImage.isNormal && (
                        <>
                          <button
                            type="button"
                            onClick={handleUndoBox}
                            disabled={selectedImage.annotations.length === 0}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs bg-[#151D2C] hover:bg-[#1C273B] text-slate-200 border border-slate-700 rounded disabled:opacity-40"
                          >
                            <Undo2 className="w-3.5 h-3.5" />
                            Desfazer
                          </button>
                          <button
                            type="button"
                            onClick={handleClearBoxes}
                            disabled={selectedImage.annotations.length === 0}
                            className="px-2.5 py-1.5 text-xs bg-[#151D2C] hover:bg-[#1C273B] text-slate-200 border border-slate-700 rounded disabled:opacity-40"
                          >
                            Limpar caixas
                          </button>
                        </>
                      )}
                      <button
                        type="button"
                        onClick={() => onDeleteImage(selectedImage.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs bg-red-950/70 hover:bg-red-900/70 text-red-200 border border-red-800/70 rounded"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Excluir
                      </button>
                    </div>
                  </div>

                  {selectedImage.isNormal && (
                    <div className="px-3.5 py-2 bg-emerald-950/50 border border-emerald-800/60 rounded text-xs text-emerald-200">
                      Imagem classificada como <strong>Normal</strong>: o desenho de caixas de defeito permanece bloqueado. Ela será utilizada como referência sem falhas no treinamento.
                    </div>
                  )}

                  {/* Área interativa de anotação */}
                  <div className="flex justify-center bg-[#05070B] border border-slate-800 rounded p-2">
                    <div
                      ref={canvasBoxRef}
                      onMouseDown={handleCanvasMouseDown}
                      onMouseMove={handleCanvasMouseMove}
                      onMouseUp={handleCanvasMouseUp}
                      className={`relative inline-block max-h-[480px] select-none ${
                        selectedImage.isNormal ? 'cursor-default' : 'cursor-crosshair'
                      }`}
                    >
                      <img
                        src={selectedImage.dataUrl}
                        alt={selectedImage.filename}
                        draggable={false}
                        className="max-h-[460px] w-auto block object-contain pointer-events-none"
                      />

                      {/* Caixas salvas */}
                      {!selectedImage.isNormal &&
                        selectedImage.annotations.map((box) => {
                          const cat = CATEGORY_BY_ID[box.categoryId];
                          const color = cat?.hexColor || '#FB923C';
                          return (
                            <div
                              key={box.id}
                              style={{
                                left: `${(box.xCenter - box.width / 2) * 100}%`,
                                top: `${(box.yCenter - box.height / 2) * 100}%`,
                                width: `${box.width * 100}%`,
                                height: `${box.height * 100}%`,
                                borderColor: color,
                                backgroundColor: `${color}26`,
                              }}
                              className="absolute border-2 pointer-events-none"
                            >
                              <span
                                style={{backgroundColor: color}}
                                className="absolute -top-5 left-0 px-1.5 py-0.5 text-[10px] font-bold text-slate-950 whitespace-nowrap"
                              >
                                {cat?.name || 'Defeito'}
                              </span>
                            </div>
                          );
                        })}

                      {/* Caixa sendo desenhada */}
                      {dragStart && dragCurrent && (
                        <div
                          style={{
                            left: `${Math.min(dragStart.x, dragCurrent.x) * 100}%`,
                            top: `${Math.min(dragStart.y, dragCurrent.y) * 100}%`,
                            width: `${Math.abs(dragCurrent.x - dragStart.x) * 100}%`,
                            height: `${Math.abs(dragCurrent.y - dragStart.y) * 100}%`,
                          }}
                          className="absolute border-2 border-dashed border-cyan-400 bg-cyan-400/20 pointer-events-none"
                        />
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                    <span>
                      {selectedImage.isNormal
                        ? 'Sem caixas delimitadoras (arquivo .txt vazio no padrão YOLO).'
                        : 'Clique e arraste sobre a imagem para desenhar retângulos nos defeitos. As anotações são salvas automaticamente.'}
                    </span>
                    <span className="font-mono tabular-nums text-slate-500">
                      {selectedImage.width}×{selectedImage.height}px · dHash {selectedImage.dhash.slice(0, 8)}
                    </span>
                  </div>
                </>
              ) : (
                <div className="py-20 text-center text-sm text-slate-500">
                  Importe ou capture imagens para começar a classificar e anotar defeitos.
                </div>
              )}
            </div>
          </div>
        </div>
      ) : subTab === 'training' ? (
        /* Aba 2: Treinamento real e modelos salvos */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Painel de configuração de treinamento */}
          <div className="lg:col-span-5 bg-[#0D121B] border border-slate-800 rounded-md p-5 flex flex-col gap-4">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">
                Treinamento Local da Rede Neural
              </h2>
            </div>

            {/* Diagnóstico honesto de prontidão do dataset */}
            <div
              className={`p-3.5 rounded border text-xs leading-relaxed ${
                trainingValidation.ready
                  ? 'bg-emerald-950/35 border-emerald-800/60 text-emerald-200'
                  : 'bg-amber-950/35 border-amber-800/60 text-amber-200'
              }`}
            >
              <p className="font-semibold">{trainingValidation.reason}</p>
              <p className="mt-1 font-mono text-[11px] opacity-85 tabular-nums">
                Combinado: {trainingValidation.totalImages} imagens · Normais: {trainingValidation.normalImages} · Defeituosas: {trainingValidation.annotatedDefectImages} · Base Validada (v0.2.0): {trainingValidation.validatedLearningSamples} · Caixas: {trainingValidation.totalAnnotations}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="col-span-2">
                <label className="block text-slate-400 mb-1">Nome do modelo</label>
                <input
                  type="text"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  placeholder="Ex: papel_inspecao_v1"
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 text-slate-100 focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label className="block text-slate-400 mb-1">Arquitetura base (Desktop YOLO)</label>
                <select
                  value={yoloArch}
                  onChange={(e) => setYoloArch(e.target.value)}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-2.5 py-2 text-slate-100"
                >
                  <option value="yolov8n.pt">yolov8n.pt (Nano)</option>
                  <option value="yolov8s.pt">yolov8s.pt (Small)</option>
                  <option value="yolo11n.pt">yolo11n.pt (Nano v11)</option>
                  <option value="yolo11s.pt">yolo11s.pt (Small v11)</option>
                </select>
              </div>

              <div>
                <label className="block text-slate-400 mb-1">Tamanho da imagem</label>
                <select
                  value={imgSize}
                  onChange={(e) => setImgSize(Number(e.target.value))}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-2.5 py-2 text-slate-100"
                >
                  <option value={320}>320 × 320 px</option>
                  <option value={416}>416 × 416 px</option>
                  <option value={640}>640 × 640 px</option>
                  <option value={800}>800 × 800 px</option>
                </select>
              </div>

              <div>
                <label className="block text-slate-400 mb-1">Épocas</label>
                <input
                  type="number"
                  min={5}
                  max={250}
                  value={epochs}
                  onChange={(e) => setEpochs(Math.max(5, Number(e.target.value)))}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 font-mono text-slate-100"
                />
              </div>

              <div>
                <label className="block text-slate-400 mb-1">Tamanho do lote (batch)</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value)))}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 font-mono text-slate-100"
                />
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                disabled={!trainingValidation.ready || isTraining}
                onClick={handleStartTraining}
                className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                {isTraining ? 'Treinando localmente...' : 'Iniciar treinamento'}
              </button>

              <button
                type="button"
                disabled={!isTraining}
                onClick={handleStopTraining}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold bg-red-900/80 hover:bg-red-800 text-red-100 border border-red-700/70 rounded disabled:opacity-40"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                Interromper
              </button>
            </div>

            {/* Progresso e curva real de perda */}
            {trainProgress && (
              <div className="space-y-2.5 pt-2 border-t border-slate-800">
                <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                  <span className="text-slate-300">
                    Época {trainProgress.epoch}/{trainProgress.totalEpochs}
                  </span>
                  <span className="text-cyan-300">
                    Perda: {trainProgress.trainLoss.toFixed(4)} · Val: {(trainProgress.valAccuracy * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="w-full h-2 bg-[#080B10] rounded overflow-hidden border border-slate-800">
                  <div
                    className="h-full bg-cyan-400 transition-all duration-150"
                    style={{
                      width: `${Math.round((trainProgress.epoch / Math.max(1, trainProgress.totalEpochs)) * 100)}%`,
                    }}
                  />
                </div>
                {lossPath && (
                  <div className="bg-[#080B10] border border-slate-800 rounded p-2.5">
                    <p className="text-[11px] text-slate-400 mb-1">Curva real de perda (Cross-Entropy)</p>
                    <svg viewBox="0 0 280 92" className="w-full h-20">
                      <line x1="0" y1="84" x2="280" y2="84" stroke="#1E293B" strokeWidth="1" />
                      <path d={lossPath} fill="none" stroke="#22D3EE" strokeWidth="2" />
                    </svg>
                  </div>
                )}
              </div>
            )}

            {/* Log real */}
            <div className="bg-[#080B10] border border-slate-800 rounded p-3 h-36 overflow-y-auto font-mono text-[11px] text-slate-300 space-y-1">
              {trainLogs.length === 0 ? (
                <p className="text-slate-500">
                  Aguardando início do treinamento. Para treinamento completo com PyTorch e Ultralytics YOLO ({yoloArch}), exporte o dataset ou execute a versão Desktop Windows.
                </p>
              ) : (
                trainLogs.map((line, i) => <div key={i}>{line}</div>)
              )}
            </div>
          </div>

          {/* Lista de modelos salvos localmente */}
          <div className="lg:col-span-7 bg-[#0D121B] border border-slate-800 rounded-md p-5 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Modelos Treinados Armazenados Localmente
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Pesos persistidos no banco local para uso imediato na aba de Inspeção Ao Vivo.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onGoToGenerations}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-slate-950 bg-cyan-400 hover:bg-cyan-300 rounded"
                >
                  Abrir Gerações de Modelos ({generations.length})
                </button>
                <button
                  type="button"
                  onClick={handleExportYoloZip}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-cyan-300 bg-[#151D2C] hover:bg-[#1C273B] border border-slate-700 rounded"
                >
                  <Download className="w-3.5 h-3.5" />
                  Baixar Dataset YOLO
                </button>
              </div>
            </div>

            {models.length === 0 ? (
              <div className="py-16 text-center border border-dashed border-slate-800 rounded text-xs text-slate-500">
                Nenhum modelo treinado ainda. Cadastre imagens normais e defeituosas anotadas e execute o treinamento ao lado.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2.5 pr-3 font-medium">Modelo</th>
                      <th className="py-2.5 px-3 font-medium">Épocas</th>
                      <th className="py-2.5 px-3 font-medium">Perda Final</th>
                      <th className="py-2.5 px-3 font-medium">Acurácia Val.</th>
                      <th className="py-2.5 px-3 font-medium">Estado</th>
                      <th className="py-2.5 pl-3 font-medium text-right">Ações</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {models.map((m) => (
                      <tr key={m.id} className="hover:bg-slate-900/50">
                        <td className="py-3 pr-3">
                          <p className="font-mono font-semibold text-slate-100">{m.name}</p>
                          <p className="text-[11px] text-slate-500">
                            {m.trainSamples} treino · {m.valSamples} val.
                          </p>
                        </td>
                        <td className="py-3 px-3 font-mono tabular-nums text-slate-300">
                          {m.epochs}
                        </td>
                        <td className="py-3 px-3 font-mono tabular-nums text-slate-300">
                          {m.finalLoss.toFixed(4)}
                        </td>
                        <td className="py-3 px-3 font-mono tabular-nums text-cyan-300">
                          {(m.valAccuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-3">
                          {m.isActive ? (
                            <span className="inline-flex items-center gap-1 text-emerald-400 font-semibold">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              Ativo
                            </span>
                          ) : (
                            <span className="text-slate-500">Salvo</span>
                          )}
                        </td>
                        <td className="py-3 pl-3 text-right whitespace-nowrap">
                          {!m.isActive && (
                            <button
                              type="button"
                              onClick={() => onActivateModel(m.id)}
                              className="px-2.5 py-1 text-xs font-semibold text-cyan-300 hover:text-cyan-200 mr-2"
                            >
                              Ativar
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onDeleteModel(m.id)}
                            className="px-2 py-1 text-xs text-red-400 hover:text-red-300"
                          >
                            Excluir
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* Sub-aba 3: Fotos enviadas pela Central de Validação */
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-[#0D121B] border border-slate-800 rounded-md">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Fotos da Central de Validação ({filteredValEvents.length})
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Visualize todas as fotografias originais e recortes capturados na inspeção e enviados à Central de Validação. Importe qualquer imagem diretamente para o dataset do Laboratório.
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              <span className="text-slate-400">Status:</span>
              <select
                value={valPhotoFilter}
                onChange={(e) =>
                  setValPhotoFilter(e.target.value as 'all' | DetectionEvent['validationStatus'])
                }
                className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-slate-200"
              >
                <option value="all">Todas ({detectionEvents.length})</option>
                <option value="pending">Pendentes</option>
                <option value="approved">Aprovadas</option>
                <option value="corrected">Corrigidas</option>
                <option value="rejected">Rejeitadas (Normal)</option>
              </select>
            </div>
          </div>

          {filteredValEvents.length === 0 ? (
            <div className="p-12 text-center bg-[#0D121B] border border-dashed border-slate-800 rounded-md text-xs text-slate-500">
              Nenhuma fotografia recebida da Central de Validação neste filtro ainda. Quando a IA detectar defeitos durante a inspeção, as fotos aparecerão automaticamente aqui.
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              {/* Galeria de miniaturas */}
              <div className="lg:col-span-5 bg-[#0D121B] border border-slate-800 rounded-md p-4">
                <div className="grid grid-cols-2 gap-2.5 max-h-[560px] overflow-y-auto pr-1">
                  {filteredValEvents.map((ev) => {
                    const isSel = selectedValEvent?.id === ev.id;
                    const displayClass = ev.validatedCategory || ev.predictedCategory;
                    const statusBadge =
                      ev.validationStatus === 'approved'
                        ? {txt: 'APROVADA', cls: 'text-emerald-400'}
                        : ev.validationStatus === 'corrected'
                          ? {txt: 'CORRIGIDA', cls: 'text-cyan-400'}
                          : ev.validationStatus === 'rejected'
                            ? {txt: 'NORMAL', cls: 'text-rose-400'}
                            : {txt: 'PENDENTE', cls: 'text-amber-400'};
                    return (
                      <button
                        key={ev.id}
                        type="button"
                        onClick={() => setSelectedValEventId(ev.id)}
                        className={`text-left rounded overflow-hidden border transition-colors bg-[#080B10] ${
                          isSel ? 'border-cyan-400' : 'border-slate-800 hover:border-slate-600'
                        }`}
                      >
                        <div className="aspect-[4/3] bg-black overflow-hidden">
                          <img
                            src={ev.originalImageDataUrl}
                            alt={displayClass}
                            className="w-full h-full object-cover"
                          />
                        </div>
                        <div className="p-2 space-y-0.5">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-mono font-semibold text-slate-100 truncate">
                              [{ev.pauseCode}] {displayClass}
                            </span>
                            <span className="font-mono tabular-nums text-slate-400">
                              {(ev.confidence * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div className="flex items-center justify-between text-[10px] font-mono">
                            <span className={statusBadge.cls}>{statusBadge.txt}</span>
                            <span className="text-slate-500">
                              {new Date(ev.timestamp).toLocaleTimeString('pt-BR')}
                            </span>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Detalhe da fotografia selecionada + ação de envio para Dataset do Laboratório */}
              <div className="lg:col-span-7 bg-[#0D121B] border border-slate-800 rounded-md p-4 space-y-4">
                {selectedValEvent && (
                  <>
                    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-3">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-100">
                          Previsto pela IA: {selectedValEvent.predictedCategory}
                          {selectedValEvent.validatedCategory
                            ? ` · Validado: ${selectedValEvent.validatedCategory}`
                            : ''}
                        </h3>
                        <p className="text-xs font-mono text-slate-400 mt-0.5">
                          Código {selectedValEvent.pauseCode} · Confiança{' '}
                          {(selectedValEvent.confidence * 100).toFixed(1)}% · Modelo{' '}
                          {selectedValEvent.modelVersion} ·{' '}
                          {new Date(selectedValEvent.timestamp).toLocaleString('pt-BR')}
                        </p>
                      </div>
                      <button
                        type="button"
                        disabled={importingEventId === selectedValEvent.id}
                        onClick={() => handleImportValEvent(selectedValEvent)}
                        className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors disabled:opacity-40 whitespace-nowrap shrink-0"
                      >
                        <ArrowDownToLine className="w-3.5 h-3.5" />
                        Enviar para Dataset do Laboratório
                      </button>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
                      <div className="md:col-span-8 space-y-1.5">
                        <div className="text-[11px] text-slate-400">
                          Fotografia Original Capturada
                        </div>
                        <div className="relative aspect-video bg-[#05070B] border border-slate-800 rounded overflow-hidden">
                          <img
                            src={selectedValEvent.originalImageDataUrl}
                            alt="Fotografia original"
                            className="w-full h-full object-fill"
                          />
                          {(selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm) && (
                            <div
                              style={{
                                left: `${(((selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).xCenter) - ((selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).width) / 2) * 100}%`,
                                top: `${(((selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).yCenter) - ((selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).height) / 2) * 100}%`,
                                width: `${(selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).width * 100}%`,
                                height: `${(selectedValEvent.correctedBBoxNorm ?? selectedValEvent.bboxNorm).height * 100}%`,
                              }}
                              className="absolute border-2 border-cyan-400 bg-cyan-400/10 pointer-events-none"
                            />
                          )}
                        </div>
                      </div>

                      <div className="md:col-span-4 space-y-1.5">
                        <div className="text-[11px] text-slate-400">Recorte Ampliado</div>
                        <div className="aspect-square bg-[#05070B] border border-slate-800 rounded overflow-hidden flex items-center justify-center">
                          <img
                            src={
                              selectedValEvent.cropImageDataUrl ||
                              selectedValEvent.originalImageDataUrl
                            }
                            alt="Recorte do defeito"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                    </div>

                    {selectedValEvent.operatorNotes && (
                      <div className="text-xs text-slate-300 bg-[#080B10] border border-slate-800 rounded px-3 py-2">
                        <span className="text-slate-400">Observação do operador:</span>{' '}
                        {selectedValEvent.operatorNotes}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Modal de confirmação in-app para Limpar Dados (evita exclusão acidental) */}
      {showClearModal && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="clear-db-modal-title"
        >
          <div className="w-full max-w-md bg-[#0B111E] border border-rose-500/50 rounded-md p-5 space-y-4 shadow-2xl">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
              <div>
                <h2 id="clear-db-modal-title" className="text-sm font-semibold text-slate-100">
                  Confirmar Limpeza da Base de Dados da IA
                </h2>
                <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">
                  Esta ação removerá permanentemente todos os registros de treinamento e imagens armazenados:
                </p>
                <ul className="mt-2 space-y-1 text-xs text-slate-400 list-disc pl-4">
                  <li>{images.length} imagem(ns) e anotações do Laboratório de IA</li>
                  <li>{detectionEvents.length} foto(s) da Central de Validação</li>
                  <li>{learningSamples.length} amostra(s) da Base de Aprendizagem</li>
                  <li>{models.length} modelo(s), {generations.length} geração(ões) e histórico de ocorrências</li>
                </ul>
                <p className="text-[11px] text-slate-400 mt-2.5">
                  As configurações de câmera, ROI e CLP serão preservadas. Esta operação não pode ser desfeita.
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2.5 pt-2 border-t border-slate-800">
              <button
                type="button"
                disabled={clearingDb}
                onClick={() => setShowClearModal(false)}
                className="px-4 py-2 text-xs font-medium text-slate-200 bg-[#151D2C] hover:bg-[#1C273B] border border-slate-700 rounded"
              >
                Cancelar
              </button>
              <button
                type="button"
                disabled={clearingDb}
                onClick={handleConfirmClearDatabase}
                className="px-4 py-2 text-xs font-semibold text-white bg-rose-600 hover:bg-rose-500 rounded disabled:opacity-50"
              >
                {clearingDb ? 'Limpando...' : 'Sim, Limpar Tudo'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
