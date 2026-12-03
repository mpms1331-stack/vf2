import React, {useEffect, useRef, useState} from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Crosshair,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
} from 'lucide-react';
import {
  CATEGORIES,
  CATEGORY_BY_NAME,
  DetectionEvent,
  DetectionResult,
  InspectionSettings,
  OccurrenceRecord,
  PAUSE_CODES,
  TrainedLocalModel,
} from '../types';

interface InspectionWorkspaceProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  cameraConnected: boolean;
  cameraError: string | null;
  cameraLabel: string;
  actualFps: number;
  activeModel: TrainedLocalModel | null;
  productionGenerationName: string | null;
  inspectionActive: boolean;
  framesAnalyzed: number;
  defectsFound: number;
  occurrencesCount: number;
  lastPauseCode: string;
  pauseBannerActive: boolean;
  latestDetections: DetectionResult[];
  recentOccurrences: OccurrenceRecord[];
  settings: InspectionSettings;
  activeFeedbackEvent: DetectionEvent | null;
  onInlineFeedback: (
    decision: 'confirmed' | 'corrected' | 'unsure',
    correctedCategory?: string,
  ) => Promise<void>;
  onOpenEventInValidation: (eventId: string) => void;
  onOpenOccurrenceDetails: (occurrenceId: string) => void;
  onToggleCamera: () => void;
  onStartInspection: () => void;
  onStopInspection: () => void;
  onResetCounters: () => void;
  onAcknowledgePause: () => void;
  onUpdateRoi: (roi: {roiX: number; roiY: number; roiW: number; roiH: number}) => void;
  onGoToAILab: () => void;
  onGoToNeuralObserver: () => void;
  inspectionNotice: string | null;
  onDismissNotice: () => void;
  overlayCanvasRef: React.RefObject<HTMLCanvasElement | null>;
}

export const InspectionWorkspace: React.FC<InspectionWorkspaceProps> = ({
  cameraConnected,
  cameraError,
  cameraLabel,
  actualFps,
  activeModel,
  productionGenerationName,
  inspectionActive,
  framesAnalyzed,
  defectsFound,
  occurrencesCount,
  lastPauseCode,
  pauseBannerActive,
  latestDetections,
  recentOccurrences,
  settings,
  activeFeedbackEvent,
  onInlineFeedback,
  onOpenEventInValidation,
  onOpenOccurrenceDetails,
  onToggleCamera,
  onStartInspection,
  onStopInspection,
  onResetCounters,
  onAcknowledgePause,
  onUpdateRoi,
  onGoToAILab,
  onGoToNeuralObserver,
  inspectionNotice,
  onDismissNotice,
  overlayCanvasRef,
}) => {
  const [roiEditMode, setRoiEditMode] = useState(false);
  const [showInlineCorrection, setShowInlineCorrection] = useState(false);
  const [inlineCorrectionCat, setInlineCorrectionCat] = useState('Normal');
  const [dragStart, setDragStart] = useState<{x: number; y: number} | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{x: number; y: number} | null>(null);
  const [cursorCoords, setCursorCoords] = useState<{x: number; y: number} | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!cameraConnected) setRoiEditMode(false);
  }, [cameraConnected]);

  const getRelativePoint = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return null;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return {x, y};
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!roiEditMode) return;
    const pt = getRelativePoint(e);
    if (pt) {
      setDragStart(pt);
      setDragCurrent(pt);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const pt = getRelativePoint(e);
    if (pt) setCursorCoords(pt);
    if (roiEditMode && dragStart && pt) {
      setDragCurrent(pt);
    }
  };

  const handleMouseUp = () => {
    if (!roiEditMode || !dragStart || !dragCurrent) return;
    const x1 = Math.min(dragStart.x, dragCurrent.x);
    const y1 = Math.min(dragStart.y, dragCurrent.y);
    const w = Math.abs(dragCurrent.x - dragStart.x);
    const h = Math.abs(dragCurrent.y - dragStart.y);
    if (w >= 0.08 && h >= 0.08) {
      onUpdateRoi({
        roiX: Number(x1.toFixed(3)),
        roiY: Number(y1.toFixed(3)),
        roiW: Number(Math.min(1 - x1, w).toFixed(3)),
        roiH: Number(Math.min(1 - y1, h).toFixed(3)),
      });
    }
    setDragStart(null);
    setDragCurrent(null);
    setRoiEditMode(false);
  };

  const dragRect =
    dragStart && dragCurrent
      ? {
          left: `${Math.min(dragStart.x, dragCurrent.x) * 100}%`,
          top: `${Math.min(dragStart.y, dragCurrent.y) * 100}%`,
          width: `${Math.abs(dragCurrent.x - dragStart.x) * 100}%`,
          height: `${Math.abs(dragCurrent.y - dragStart.y) * 100}%`,
        }
      : null;

  return (
    <div className="flex flex-col gap-5 p-6 max-w-[1600px] mx-auto w-full">
      {/* Alerta visual de pausa solicitada (simulado na v0.1.0) */}
      {pauseBannerActive && (
        <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-3.5 bg-red-950/80 border border-red-700/70 rounded-md">
          <div className="flex items-center gap-3">
            <ShieldAlert className="w-5 h-5 text-red-400 shrink-0" />
            <div>
              <p className="text-sm font-semibold text-red-100">
                Pausa solicitada (sinal simulado) — Código {lastPauseCode}: {PAUSE_CODES[lastPauseCode] || 'Defeito'}
              </p>
              <p className="text-xs text-red-200/80">
                Nenhum acionamento elétrico foi disparado. Interface preparada para futura integração CLP.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onAcknowledgePause}
            className="px-4 py-2 text-xs font-semibold bg-red-900/90 hover:bg-red-800 text-red-50 border border-red-600/60 rounded transition-colors whitespace-nowrap shrink-0"
          >
            Reconhecer pausa (retornar 000)
          </button>
        </div>
      )}

      {/* Notificação NÃO-BLOQUEANTE de Human Feedback (câmera segue operando em tempo real) */}
      {activeFeedbackEvent && (
        <div className="px-4 py-3 bg-[#0C1826] border border-cyan-500/70 rounded-md space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="text-xs sm:text-sm font-semibold text-slate-100">
                DEFEITO IDENTIFICADO: {activeFeedbackEvent.predictedCategory.toUpperCase()} — Essa classificação está correta?
              </p>
              <p className="text-[11px] font-mono text-slate-400 mt-0.5 tabular-nums">
                Código {activeFeedbackEvent.pauseCode} · Confiança{' '}
                {(activeFeedbackEvent.confidence * 100).toFixed(1)}% · LEARNING PRIORITY{' '}
                {activeFeedbackEvent.learningPriority.toFixed(0)} ({activeFeedbackEvent.priorityLevel})
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => {
                  setShowInlineCorrection(false);
                  onInlineFeedback('confirmed');
                }}
                className="px-3 py-1.5 text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white rounded whitespace-nowrap"
              >
                SIM
              </button>
              <button
                type="button"
                onClick={() => setShowInlineCorrection((v) => !v)}
                className="px-3 py-1.5 text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white rounded whitespace-nowrap"
              >
                NÃO (Corrigir)
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowInlineCorrection(false);
                  onInlineFeedback('unsure');
                }}
                className="px-3 py-1.5 text-xs font-medium bg-[#151D2C] hover:bg-[#1C273B] border border-slate-700 text-slate-200 rounded whitespace-nowrap"
              >
                NÃO SEI / ANÁLISE
              </button>
              <button
                type="button"
                onClick={() => onOpenEventInValidation(activeFeedbackEvent.id)}
                className="px-3 py-1.5 text-xs font-medium text-cyan-300 hover:text-cyan-200 border border-cyan-500/40 rounded whitespace-nowrap"
              >
                Abrir na Central
              </button>
            </div>
          </div>

          {showInlineCorrection && (
            <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-800 text-xs">
              <span className="text-slate-300">Categoria correta:</span>
              <select
                value={inlineCorrectionCat}
                onChange={(e) => setInlineCorrectionCat(e.target.value)}
                className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1 text-slate-100"
              >
                {CATEGORIES.map((c) => (
                  <option key={c.id} value={c.name}>
                    {c.name} {!c.isDefect ? '(Falso Positivo)' : ''}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => {
                  setShowInlineCorrection(false);
                  onInlineFeedback('corrected', inlineCorrectionCat);
                }}
                className="px-3 py-1 bg-cyan-600 hover:bg-cyan-500 text-white font-semibold rounded whitespace-nowrap"
              >
                Confirmar Correção
              </button>
            </div>
          )}
        </div>
      )}

      {/* Aviso operacional (ex.: tentativa de inspecionar sem modelo treinado) */}
      {inspectionNotice && (
        <div className="flex items-center justify-between gap-4 px-4 py-3 bg-amber-950/50 border border-amber-700/60 rounded-md">
          <div className="flex items-center gap-3 text-sm text-amber-100">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
            <span>{inspectionNotice}</span>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            {!activeModel && (
              <button
                type="button"
                onClick={onGoToAILab}
                className="px-3 py-1.5 text-xs font-semibold text-slate-950 bg-cyan-400 hover:bg-cyan-300 rounded transition-colors whitespace-nowrap"
              >
                Abrir Laboratório de IA
              </button>
            )}
            <button
              type="button"
              onClick={onDismissNotice}
              className="text-xs text-amber-300 hover:text-amber-100 whitespace-nowrap"
            >
              Fechar
            </button>
          </div>
        </div>
      )}

      {/* Grade principal: Visor da câmera ao centro + Painel lateral direito */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Coluna central (9 colunas): Controles + Visor + Métricas */}
        <div className="lg:col-span-9 flex flex-col gap-4">
          {/* Barra de ações de captura e inspeção */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-[#0D121B] border border-slate-800 rounded-md">
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={onToggleCamera}
                className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded border transition-colors whitespace-nowrap shrink-0 ${
                  cameraConnected
                    ? 'bg-slate-800/80 border-slate-700 text-slate-100 hover:bg-slate-700'
                    : 'bg-cyan-500 border-cyan-400 text-slate-950 hover:bg-cyan-400'
                }`}
              >
                {cameraConnected ? <CameraOff className="w-4 h-4" /> : <Camera className="w-4 h-4" />}
                {cameraConnected ? 'Desconectar câmera' : 'Conectar câmera'}
              </button>

              <button
                type="button"
                disabled={!cameraConnected}
                onClick={() => setRoiEditMode((v) => !v)}
                className={`inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded border transition-colors whitespace-nowrap shrink-0 disabled:opacity-40 ${
                  roiEditMode
                    ? 'bg-cyan-950 border-cyan-500 text-cyan-200'
                    : 'bg-[#131A26] border-slate-700/80 text-slate-200 hover:border-slate-600'
                }`}
              >
                <Crosshair className="w-4 h-4" />
                {roiEditMode ? 'Arraste sobre o vídeo...' : 'Ajustar ROI'}
              </button>

              <span className="text-xs text-slate-400 hidden sm:inline">
                {cameraConnected ? cameraLabel : 'Aguardando câmera USB, DroidCam ou Camo'}
              </span>
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={onStartInspection}
                disabled={inspectionActive}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded bg-cyan-500 text-slate-950 hover:bg-cyan-400 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                Iniciar inspeção
              </button>

              <button
                type="button"
                onClick={onStopInspection}
                disabled={!inspectionActive}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded bg-red-900/80 text-red-100 border border-red-700/70 hover:bg-red-800 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                Interromper inspeção
              </button>
            </div>
          </div>

          {/* Área central de visualização ao vivo da câmera */}
          <div
            ref={viewportRef}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={() => setCursorCoords(null)}
            className={`relative w-full aspect-video bg-[#040609] border border-slate-800 rounded-md overflow-hidden select-none ${
              roiEditMode ? 'cursor-crosshair' : 'cursor-default'
            }`}
          >
            <canvas
              ref={overlayCanvasRef}
              className="w-full h-full object-contain block"
            />

            {/* Seleção interativa de ROI */}
            {dragRect && (
              <div
                style={dragRect}
                className="absolute border-2 border-dashed border-cyan-400 bg-cyan-400/15 pointer-events-none"
              />
            )}

            {/* Estado desconectado */}
            {!cameraConnected && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-8 text-center bg-[#05080D]">
                <Camera className="w-10 h-10 text-slate-600 mb-3" />
                <p className="text-base font-semibold text-slate-200">
                  Câmera desconectada
                </p>
                <p className="text-sm text-slate-400 max-w-md mt-1.5 leading-relaxed">
                  {cameraError ||
                    'Clique em "Conectar câmera" para iniciar o fluxo de vídeo em tempo real via webcam USB ou smartphone conectado por USB (DroidCam / Camo).'}
                </p>
              </div>
            )}

            {/* HUD discreto de coordenadas e detecções ativas */}
            {cameraConnected && (
              <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-xs font-mono text-slate-300 pointer-events-none bg-black/65 px-3 py-1.5 rounded border border-slate-800/80">
                <span>
                  {settings.roiEnabled
                    ? `ROI (${Math.round(settings.roiX * 100)}%, ${Math.round(settings.roiY * 100)}% · ${Math.round(settings.roiW * 100)}x${Math.round(settings.roiH * 100)}%)`
                    : 'ROI desativada (quadro completo)'}
                </span>
                <span>
                  {cursorCoords
                    ? `X: ${(cursorCoords.x * 100).toFixed(1)}% · Y: ${(cursorCoords.y * 100).toFixed(1)}%`
                    : `${latestDetections.length} detecção(ões) no quadro`}
                </span>
              </div>
            )}
          </div>

          {/* Linha de contadores operacionais (5 métricas solicitadas) */}
          <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-3">
            <div className="px-4 py-3.5 bg-[#0D121B] border border-slate-800 rounded-md">
              <p className="text-xs text-slate-400">Imagens analisadas</p>
              <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-100">
                {framesAnalyzed.toLocaleString('pt-BR')}
              </p>
            </div>
            <div className="px-4 py-3.5 bg-[#0D121B] border border-slate-800 rounded-md">
              <p className="text-xs text-slate-400">Defeitos encontrados</p>
              <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-amber-400">
                {defectsFound.toLocaleString('pt-BR')}
              </p>
            </div>
            <div className="px-4 py-3.5 bg-[#0D121B] border border-slate-800 rounded-md">
              <p className="text-xs text-slate-400">Ocorrências confirmadas</p>
              <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-red-400">
                {occurrencesCount.toLocaleString('pt-BR')}
              </p>
            </div>
            <div className="px-4 py-3.5 bg-[#0D121B] border border-slate-800 rounded-md">
              <p className="text-xs text-slate-400">Taxa de processamento</p>
              <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-cyan-400">
                {actualFps.toFixed(1)}
                <span className="text-xs font-normal text-slate-400 ml-1">FPS</span>
              </p>
            </div>
            <div className="px-4 py-3.5 bg-[#0D121B] border border-slate-800 rounded-md">
              <p className="text-xs text-slate-400">Código última ocorrência</p>
              <p
                className={`mt-1.5 text-2xl font-mono font-semibold tabular-nums ${
                  lastPauseCode === '000' ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {lastPauseCode}
              </p>
              <p className="text-[11px] text-slate-400 truncate mt-0.5">
                {PAUSE_CODES[lastPauseCode] || 'Desconhecido'}
              </p>
            </div>
          </div>
        </div>

        {/* Coluna lateral direita (3 colunas): Estado da IA + Últimas falhas */}
        <aside className="lg:col-span-3 flex flex-col gap-4">
          <div className="p-4 bg-[#0D121B] border border-slate-800 rounded-md">
            <h2 className="text-sm font-semibold text-slate-100">Motor de IA local</h2>
            {activeModel ? (
              <div className="mt-3 space-y-2 text-xs text-slate-300">
                <p className="font-mono text-cyan-300 font-medium">
                  {productionGenerationName || activeModel.name}
                </p>
                <p className="text-slate-400">
                  Acurácia val.:{' '}
                  <span className="font-mono text-slate-200 tabular-nums">
                    {(activeModel.valAccuracy * 100).toFixed(1)}%
                  </span>{' '}
                  · Perda:{' '}
                  <span className="font-mono text-slate-200 tabular-nums">
                    {activeModel.finalLoss.toFixed(4)}
                  </span>
                </p>
                <p className="text-slate-400">
                  Confiança mín.:{' '}
                  <span className="font-mono text-slate-200 tabular-nums">
                    {(settings.confidenceThreshold * 100).toFixed(0)}%
                  </span>{' '}
                  · Confirmação:{' '}
                  <span className="font-mono text-slate-200 tabular-nums">
                    {settings.consecutiveFrames} quadros
                  </span>
                </p>
                <button
                  type="button"
                  onClick={onGoToNeuralObserver}
                  className="w-full mt-2 py-1.5 px-3 text-xs font-medium text-cyan-300 bg-[#111827] hover:bg-[#192233] border border-slate-700 rounded transition-colors"
                >
                  Abrir Neural Observer
                </button>
              </div>
            ) : (
              <div className="mt-2.5 space-y-3">
                <p className="text-xs text-amber-300 leading-relaxed">
                  Nenhum modelo treinado carregado. A visualização da câmera está operacional, mas a inspeção inteligente exige treinamento e promoção de geração.
                </p>
                <button
                  type="button"
                  onClick={onGoToAILab}
                  className="w-full py-2 px-3 text-xs font-semibold text-slate-100 bg-[#151D2C] hover:bg-[#1C273B] border border-slate-700 rounded transition-colors"
                >
                  Ir para o Laboratório de IA
                </button>
              </div>
            )}
          </div>

          <div className="p-4 bg-[#0D121B] border border-slate-800 rounded-md flex flex-col">
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-slate-800">
              <h2 className="text-sm font-semibold text-slate-100">Últimas falhas</h2>
              <button
                type="button"
                onClick={onResetCounters}
                className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200 transition-colors whitespace-nowrap"
                title="Zerar contadores da sessão"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Zerar
              </button>
            </div>

            {recentOccurrences.length === 0 ? (
              <p className="py-8 text-xs text-slate-500 text-center">
                Nenhuma ocorrência confirmada até o momento.
              </p>
            ) : (
              <ul className="divide-y divide-slate-800/80 max-h-[380px] overflow-y-auto mt-1">
                {recentOccurrences.slice(0, 15).map((occ) => {
                  const cat = CATEGORY_BY_NAME[occ.categoryName];
                  return (
                    <li key={occ.id}>
                      <button
                        type="button"
                        onClick={() => onOpenOccurrenceDetails(occ.id)}
                        title="Clique para abrir detalhes e validar na Central de Validação"
                        className="w-full text-left py-2.5 px-1.5 hover:bg-[#111827] rounded flex items-start justify-between gap-3 transition-colors"
                      >
                        <div className="min-w-0">
                          <p className="text-xs font-semibold text-slate-100 truncate">
                            <span
                              className="font-mono mr-1.5 underline decoration-dotted"
                              style={{color: cat?.hexColor || '#FB923C'}}
                            >
                              [{occ.pauseCode}]
                            </span>
                            {occ.categoryName}
                          </p>
                          <p className="text-[11px] text-slate-400 mt-0.5 truncate">
                            {occ.pauseDescription}
                          </p>
                          <p className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
                            {occ.timestamp}
                          </p>
                        </div>
                        <span className="text-xs font-mono tabular-nums text-slate-300 shrink-0">
                          {(occ.confidence * 100).toFixed(1)}%
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
};
