import React, {useEffect, useMemo, useState} from 'react';
import {
  Activity,
  Cpu,
  Eye,
  EyeOff,
  Layers,
  Pause,
  Play,
  Sliders,
} from 'lucide-react';
import {
  EpochMetricPoint,
  InspectionSettings,
  NeuralObserverSnapshot,
  TrainedLocalModel,
  TrainingRunRecord,
} from '../types';
import {
  NeuralNetworkCanvas,
  OFFICIAL_OUTPUT_CLASSES,
} from './NeuralNetworkCanvas';

interface Props {
  snapshot: NeuralObserverSnapshot | null;
  activeModel: TrainedLocalModel | null;
  inspectionActive: boolean;
  cameraConnected: boolean;
  settings: InspectionSettings;
  onUpdateSettings: (partial: Partial<InspectionSettings>) => void;
  trainingRuns: TrainingRunRecord[];
  liveTrainingProgress: {
    active: boolean;
    epoch: number;
    totalEpochs: number;
    latest?: EpochMetricPoint;
    history: EpochMetricPoint[];
  };
}

function TelemetrySparkline({
  values,
  color = '#22D3EE',
}: {
  values: number[];
  color?: string;
}) {
  if (values.length < 2) {
    return (
      <div className="h-6 flex items-center text-[10px] font-mono text-slate-600">
        —
      </div>
    );
  }
  const w = 88;
  const h = 24;
  const min = Math.min(...values);
  const max = Math.max(...values, min + 1);
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - 2 - ((v - min) / (max - min)) * (h - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-20 h-6 overflow-visible">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        strokeLinejoin="round"
        points={pts}
      />
    </svg>
  );
}

function MetricCurveSVG({points}: {points: EpochMetricPoint[]}) {
  if (points.length === 0) {
    return (
      <div className="h-52 flex items-center justify-center border border-[#172235] bg-[#05080F] rounded-md text-xs text-slate-500">
        Nenhum histórico de épocas disponível. Inicie um treinamento no Laboratório de IA para visualizar as curvas reais.
      </div>
    );
  }

  const w = 640;
  const h = 196;
  const padL = 44;
  const padR = 16;
  const padT = 22;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxLoss = Math.max(0.5, ...points.map((p) => Math.max(p.trainLoss, p.valLoss)));
  const xFor = (idx: number) =>
    padL + (points.length === 1 ? plotW / 2 : (idx / (points.length - 1)) * plotW);

  const lossPath = points
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${(padT + (1 - Math.min(1, p.trainLoss / maxLoss)) * plotH).toFixed(1)}`,
    )
    .join(' ');

  const valLossPath = points
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${(padT + (1 - Math.min(1, p.valLoss / maxLoss)) * plotH).toFixed(1)}`,
    )
    .join(' ');

  const mapPath = points
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${(padT + (1 - Math.min(1, Math.max(0, p.map50))) * plotH).toFixed(1)}`,
    )
    .join(' ');

  const precPath = points
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${(padT + (1 - Math.min(1, Math.max(0, p.precision))) * plotH).toFixed(1)}`,
    )
    .join(' ');

  return (
    <div className="border border-[#172235] bg-[#05080F] rounded-md p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2 text-xs">
        <span className="font-semibold text-slate-200">Evolução Real por Época</span>
        <div className="flex items-center gap-4 font-mono text-[11px]">
          <span className="text-amber-400">— Train Loss</span>
          <span className="text-rose-400">-- Val Loss</span>
          <span className="text-emerald-400">— mAP50 (0..1)</span>
          <span className="text-cyan-400">— Precisão (0..1)</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-48 overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + t * plotH;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#172235" strokeWidth="1" />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill="#64748B"
                fontSize="9"
                fontFamily="monospace"
              >
                {((1 - t) * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}
        <path d={lossPath} fill="none" stroke="#F59E0B" strokeWidth="2" />
        <path d={valLossPath} fill="none" stroke="#FB7185" strokeWidth="1.5" strokeDasharray="4 3" />
        <path d={mapPath} fill="none" stroke="#10B981" strokeWidth="2" />
        <path d={precPath} fill="none" stroke="#22D3EE" strokeWidth="1.5" />
        <text x={padL} y={h - 6} fill="#64748B" fontSize="9" fontFamily="monospace">
          Época {points[0].epoch}
        </text>
        <text x={w - padR} y={h - 6} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="monospace">
          Época {points[points.length - 1].epoch}
        </text>
      </svg>
    </div>
  );
}

const FEATURE_LABELS_28 = [
  'R μ', 'G μ', 'B μ', 'R σ', 'G σ', 'B σ',
  'Lum μ', 'Lum σ', 'Escuro%', 'Claro%', 'Grad μ', 'Grad σ',
  'Borda%', 'H-Grad', 'V-Grad', 'Aniso',
  'LumMin', 'LumMax', 'Contr', 'Sat μ',
  'Q1 μ', 'Q2 μ', 'Q3 μ', 'Q4 μ',
  'Q1 σ', 'Q2 σ', 'Q3 σ', 'Q4 σ',
];

const PROPAGATION_STAGES = [
  {id: 'L0_INPUT', label: '1. Entrada'},
  {id: 'L0_EXTRACT', label: '2. Extração Visual'},
  {id: 'L1_HIDDEN', label: '3. Camada Oculta'},
  {id: 'L2_OUTPUT', label: '4. Classificação'},
];

export const NeuralObserverWorkspace: React.FC<Props> = ({
  snapshot,
  activeModel,
  inspectionActive,
  cameraConnected,
  settings,
  onUpdateSettings,
  trainingRuns,
  liveTrainingProgress,
}) => {
  const [subTab, setSubTab] = useState<'live' | 'training'>('live');
  const [selectedLayerId, setSelectedLayerId] = useState<string>('L1_HIDDEN');
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [animationPaused, setAnimationPaused] = useState<boolean>(false);
  const [visualEffectsEnabled, setVisualEffectsEnabled] = useState<boolean>(true);
  const [activePropagationStage, setActivePropagationStage] = useState<number>(-1);

  // Histórico curto para sparklines reais de FPS e Latência
  const [fpsHistory, setFpsHistory] = useState<number[]>([]);
  const [latencyHistory, setLatencyHistory] = useState<number[]>([]);

  useEffect(() => {
    if (!snapshot) return;
    setFpsHistory((prev) => [...prev.slice(-19), snapshot.fps]);
    setLatencyHistory((prev) => [...prev.slice(-19), snapshot.totalMs]);
  }, [snapshot?.timestamp]);

  const neuralState = useMemo(() => {
    if (liveTrainingProgress.active) {
      return {label: 'TREINANDO', tone: 'text-amber-400', detail: 'Ajustando pesos em épocas'};
    }
    if (!activeModel) {
      return {label: 'SEM MODELO', tone: 'text-slate-400', detail: 'Promova uma geração treinada'};
    }
    if (inspectionActive && cameraConnected) {
      return {
        label: 'PROCESSANDO',
        tone: 'text-cyan-300',
        detail: settings.observerEnabled ? 'Inferência + hooks ativos' : 'Inferência ativa (hooks pausados)',
      };
    }
    return {label: 'EM ESPERA', tone: 'text-emerald-400', detail: 'Modelo carregado e pronto'};
  }, [liveTrainingProgress.active, activeModel, inspectionActive, cameraConnected, settings.observerEnabled]);

  const activeLayer = useMemo(() => {
    if (!snapshot || snapshot.layers.length === 0) return null;
    return (
      snapshot.layers.find((l) => l.id === selectedLayerId) ||
      snapshot.layers[2] ||
      snapshot.layers[0]
    );
  }, [snapshot, selectedLayerId]);

  const outputSummary = useMemo(() => {
    if (!snapshot) {
      return {
        predictedClass: OFFICIAL_OUTPUT_CLASSES[0],
        detectionConfidence: null as number | null,
        hasDefectDetection: false,
        hasRealOutput: false,
      };
    }
    if (snapshot.detections.length > 0) {
      const bestDet = [...snapshot.detections].sort((a, b) => b.confidence - a.confidence)[0];
      const matched =
        OFFICIAL_OUTPUT_CLASSES.find((c) => c.systemName === bestDet.categoryName) ||
        OFFICIAL_OUTPUT_CLASSES[0];
      return {
        predictedClass: matched,
        detectionConfidence: bestDet.confidence,
        hasDefectDetection: true,
        hasRealOutput: true,
      };
    }
    const entries = Object.entries(snapshot.classProbabilities);
    if (entries.length > 0) {
      entries.sort((a, b) => b[1] - a[1]);
      const matched =
        OFFICIAL_OUTPUT_CLASSES.find((c) => c.systemName === entries[0][0]) ||
        OFFICIAL_OUTPUT_CLASSES[0];
      return {
        predictedClass: matched,
        detectionConfidence: entries[0][1],
        hasDefectDetection: matched.code !== '000',
        hasRealOutput: true,
      };
    }
    return {
      predictedClass: OFFICIAL_OUTPUT_CLASSES[0],
      detectionConfidence: null,
      hasDefectDetection: false,
      hasRealOutput: false,
    };
  }, [snapshot]);

  const inspectedRun = useMemo(() => {
    if (selectedRunId) {
      return trainingRuns.find((r) => r.id === selectedRunId) || trainingRuns[0] || null;
    }
    return trainingRuns[0] || null;
  }, [trainingRuns, selectedRunId]);

  const chartPoints = liveTrainingProgress.active
    ? liveTrainingProgress.history
    : inspectedRun?.metricsHistory || [];

  return (
    <div className="p-5 space-y-4 max-w-[1680px] mx-auto">
      {/* Cabeçalho Técnico + Controles de Animação, Efeitos e Amostragem */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#172235] pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <Cpu className="w-5 h-5 text-cyan-400 shrink-0" />
            <h1 className="text-lg font-semibold text-slate-100 tracking-tight">
              NEURAL OBSERVER
            </h1>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className={`text-xs font-mono font-semibold ${neuralState.tone}`}>
              {neuralState.label}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Visualização horizontal da rede neural conectada às ativações reais do modelo local ({activeModel ? activeModel.name : 'nenhum modelo carregado'}).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setAnimationPaused((p) => !p)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-[#1E2E46] bg-[#0B111E] text-slate-200 hover:border-cyan-500/50 transition-colors whitespace-nowrap shrink-0"
          >
            {animationPaused ? <Play className="w-3.5 h-3.5 text-cyan-400" /> : <Pause className="w-3.5 h-3.5 text-cyan-400" />}
            {animationPaused ? 'Retomar Animação' : 'Pausar Animação'}
          </button>

          <button
            type="button"
            onClick={() => setVisualEffectsEnabled((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
              visualEffectsEnabled
                ? 'border-cyan-500/45 bg-cyan-500/10 text-cyan-300'
                : 'border-[#1E2E46] bg-[#0B111E] text-slate-400 hover:text-slate-200'
            }`}
          >
            {visualEffectsEnabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            {visualEffectsEnabled ? 'Efeitos Visuais: Ativos' : 'Efeitos Visuais: Ocultos'}
          </button>

          <label className="flex items-center gap-2 px-2.5 py-1.5 text-xs text-slate-300 cursor-pointer whitespace-nowrap shrink-0">
            <input
              type="checkbox"
              checked={settings.observerEnabled}
              onChange={(e) => onUpdateSettings({observerEnabled: e.target.checked})}
              className="accent-cyan-500"
            />
            Capturar ativações
          </label>

          <div className="flex items-center gap-1.5 text-xs text-slate-400 whitespace-nowrap shrink-0">
            <Sliders className="w-3.5 h-3.5 text-slate-500" />
            <span>1/</span>
            <input
              type="number"
              min={1}
              max={30}
              value={settings.observerSampleEveryN}
              onChange={(e) =>
                onUpdateSettings({
                  observerSampleEveryN: Math.max(1, Math.min(30, Number(e.target.value) || 4)),
                })
              }
              title="Amostragem (1 a cada N quadros)"
              className="w-14 bg-[#0B111E] border border-[#1E2E46] rounded px-2 py-1 text-slate-100 font-mono tabular-nums"
            />
          </div>

          <div className="flex border border-[#1E2E46] rounded overflow-hidden">
            <button
              type="button"
              onClick={() => setSubTab('live')}
              className={`px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                subTab === 'live'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'bg-[#0B111E] text-slate-400 hover:text-slate-200'
              }`}
            >
              Rede Neural Ao Vivo
            </button>
            <button
              type="button"
              onClick={() => setSubTab('training')}
              className={`px-3 py-1.5 text-xs font-medium whitespace-nowrap border-l border-[#1E2E46] transition-colors ${
                subTab === 'training'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'bg-[#0B111E] text-slate-400 hover:text-slate-200'
              }`}
            >
              Modo de Treinamento
            </button>
          </div>
        </div>
      </div>

      {/* Painel de Telemetria Industrial Completo (9 indicadores reais) */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 xl:grid-cols-9 gap-2.5">
        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5 flex items-center justify-between gap-2">
          <div>
            <div className="text-[11px] text-slate-400">FPS</div>
            <div className="text-base font-mono font-semibold tabular-nums text-cyan-300 mt-0.5">
              {snapshot ? snapshot.fps.toFixed(1) : '0.0'}
            </div>
          </div>
          <TelemetrySparkline values={fpsHistory} color="#22D3EE" />
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Inferência</div>
          <div className="text-base font-mono font-semibold tabular-nums text-cyan-300 mt-0.5">
            {snapshot ? `${snapshot.inferenceMs.toFixed(1)}` : '--'}
            <span className="text-[10px] text-slate-500 ml-1">ms</span>
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Pré-proc.</div>
          <div className="text-base font-mono font-semibold tabular-nums text-slate-100 mt-0.5">
            {snapshot ? `${snapshot.preprocessMs.toFixed(1)}` : '--'}
            <span className="text-[10px] text-slate-500 ml-1">ms</span>
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5 flex items-center justify-between gap-2">
          <div>
            <div className="text-[11px] text-slate-400">Latência Total</div>
            <div className="text-base font-mono font-semibold tabular-nums text-slate-100 mt-0.5">
              {snapshot ? `${snapshot.totalMs.toFixed(1)}` : '--'}
              <span className="text-[10px] text-slate-500 ml-1">ms</span>
            </div>
          </div>
          <TelemetrySparkline values={latencyHistory} color="#38BDF8" />
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Uso de CPU</div>
          <div className="text-base font-mono font-semibold tabular-nums text-slate-100 mt-0.5">
            {snapshot?.cpuDutyPct != null ? `${snapshot.cpuDutyPct.toFixed(1)}` : '--'}
            <span className="text-[10px] text-slate-500 ml-1">%</span>
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Memória RAM</div>
          <div className="text-base font-mono font-semibold tabular-nums text-slate-200 mt-0.5">
            {snapshot?.memoryMb != null ? `${snapshot.memoryMb.toFixed(1)}` : 'N/D'}
            {snapshot?.memoryMb != null && <span className="text-[10px] text-slate-500 ml-1">MB</span>}
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">GPU / Motor</div>
          <div className="text-xs font-mono font-semibold text-slate-200 mt-1.5 truncate" title={snapshot?.gpuStatus || 'CPU Local (Web/JS)'}>
            {snapshot?.gpuStatus || 'CPU Local'}
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Processadas</div>
          <div className="text-base font-mono font-semibold tabular-nums text-slate-100 mt-0.5">
            {snapshot ? snapshot.framesProcessed : 0}
          </div>
        </div>

        <div className="bg-[#0B111E] border border-[#172235] rounded-md px-3 py-2.5">
          <div className="text-[11px] text-slate-400">Estado da Rede</div>
          <div className={`text-xs font-mono font-semibold mt-1.5 truncate ${neuralState.tone}`}>
            {neuralState.label}
          </div>
        </div>
      </div>

      {subTab === 'live' ? (
        <div className="space-y-4">
          {/* PALCO PRINCIPAL: Entrada → Rede Neural Clássica Horizontal → Camada de Saída */}
          <div className="bg-[#0B111E] border border-[#172235] rounded-md p-4 space-y-3">
            {/* Barra de Propagação e Transparência */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#172235] pb-3">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-semibold text-slate-200">
                  Fluxo da Rede Neural (Input → Hidden Layers → Output)
                </span>
                <span className="text-slate-600" aria-hidden="true">·</span>
                <span className="text-slate-400">
                  {snapshot
                    ? `Último quadro: ${new Date(snapshot.timestamp).toLocaleTimeString('pt-BR')}`
                    : 'Aguardando quadro da câmera com inspeção ativa'}
                </span>
              </div>

              <div className="flex items-center gap-1.5 text-[11px] font-mono">
                {PROPAGATION_STAGES.map((stage, idx) => {
                  const isCurrent = activePropagationStage === idx;
                  const isSelected = selectedLayerId === stage.id;
                  return (
                    <React.Fragment key={stage.id}>
                      <button
                        type="button"
                        onClick={() => setSelectedLayerId(stage.id)}
                        className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
                          isSelected
                            ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                            : isCurrent
                              ? 'text-sky-300 border border-sky-500/30 bg-sky-500/10'
                              : 'text-slate-400 hover:text-slate-200 border border-transparent'
                        }`}
                      >
                        {stage.label}
                      </button>
                      {idx < PROPAGATION_STAGES.length - 1 && (
                        <span className="text-slate-600" aria-hidden="true">→</span>
                      )}
                    </React.Fragment>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
              {/* 3. CAMADA DE ENTRADA (Lateral Esquerda) */}
              <div className="xl:col-span-3 flex flex-col justify-between gap-3 bg-[#070B14] border border-[#172235] rounded-md p-3">
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-200">Camada de Entrada</span>
                    <span className="font-mono text-[11px] text-cyan-400">INPUT</span>
                  </div>

                  <div className="grid grid-cols-2 xl:grid-cols-1 gap-2.5">
                    <div className="border border-[#172235] bg-[#05080F] rounded overflow-hidden">
                      <div className="px-2 py-1 border-b border-[#172235] text-[11px] text-slate-400">
                        Imagem da Câmera
                      </div>
                      <div className="h-28 flex items-center justify-center">
                        {snapshot?.originalDataUrl ? (
                          <img
                            src={snapshot.originalDataUrl}
                            alt="Imagem recebida pela câmera"
                            className="w-full h-full object-contain"
                          />
                        ) : (
                          <span className="text-[11px] text-slate-600">Sem quadro capturado</span>
                        )}
                      </div>
                    </div>

                    <div className="border border-[#172235] bg-[#05080F] rounded overflow-hidden">
                      <div className="px-2 py-1 border-b border-[#172235] text-[11px] text-slate-400">
                        Após Pré-processamento
                      </div>
                      <div className="h-28 flex items-center justify-center">
                        {snapshot?.preprocessedDataUrl ? (
                          <img
                            src={snapshot.preprocessedDataUrl}
                            alt="Imagem após pré-processamento"
                            className="w-full h-full object-contain"
                          />
                        ) : (
                          <span className="text-[11px] text-slate-600">Gradientes & contraste</span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-1.5 pt-2 border-t border-[#172235] text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-400">Resolução</span>
                    <span className="font-mono text-slate-200 tabular-nums truncate">
                      {snapshot?.inputResolution || `${settings.cameraWidth} × ${settings.cameraHeight} px`}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-400">Canais</span>
                    <span className="font-mono text-slate-200 truncate">
                      {snapshot?.inputChannels || 'RGB (3 canais)'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-400">Estado</span>
                    <span className={`font-mono font-semibold ${neuralState.tone}`}>
                      {neuralState.detail}
                    </span>
                  </div>
                </div>
              </div>

              {/* 1 & 2. VISUALIZAÇÃO CLÁSSICA DA REDE NEURAL (Centro — Âncora Visual) */}
              <div className="xl:col-span-6 flex flex-col justify-between gap-2">
                <NeuralNetworkCanvas
                  snapshot={snapshot}
                  activeModel={activeModel}
                  selectedLayerId={selectedLayerId}
                  onSelectLayer={setSelectedLayerId}
                  animationPaused={animationPaused}
                  visualEffectsEnabled={visualEffectsEnabled}
                  isTraining={liveTrainingProgress.active}
                  onPropagationStageChange={setActivePropagationStage}
                />

                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400 px-1">
                  <span>
                    <strong className="text-slate-300 font-medium">Transparência técnica:</strong>{' '}
                    {snapshot
                      ? 'Intensidade luminosa dos nós e pesos da saída (w2) refletem ativações reais da rede MLP-28×32 agrupadas em 8→6→10→3 nós para leitura visual (Normal, Rasgo, Deformação).'
                      : 'Sem inferência ativa: estrutura topológica exibida de forma ilustrativa até iniciar a inspeção.'}
                  </span>
                </div>
              </div>

              {/* 5. CAMADA DE SAÍDA + CONFIANÇA DA DETECÇÃO SEPARADA (Lateral Direita) */}
              <div className="xl:col-span-3 flex flex-col justify-between gap-3 bg-[#070B14] border border-[#172235] rounded-md p-3">
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-200">Camada de Saída</span>
                    <span className="font-mono text-[11px] text-cyan-400">OUTPUT</span>
                  </div>

                  {/* Confiança da Detecção separada das ativações internas */}
                  <div className="border border-[#1E2E46] bg-[#05080F] rounded p-3 space-y-1.5">
                    <div className="text-[11px] text-slate-400">
                      Classificação Efetiva da IA
                    </div>
                    <div
                      className="text-base font-mono font-semibold tracking-tight"
                      style={{
                        color: outputSummary.hasRealOutput
                          ? outputSummary.predictedClass.color
                          : '#94A3B8',
                      }}
                    >
                      {outputSummary.hasRealOutput
                        ? outputSummary.predictedClass.label
                        : 'Aguardando inferência'}
                    </div>
                    <div className="flex items-center justify-between pt-1.5 border-t border-[#172235] text-xs">
                      <span className="text-slate-400">Confiança da detecção</span>
                      <span className="font-mono font-semibold tabular-nums text-slate-100">
                        {outputSummary.detectionConfidence != null
                          ? `${(outputSummary.detectionConfidence * 100).toFixed(1)}%`
                          : '--'}
                      </span>
                    </div>
                  </div>

                  {/* As 3 classes oficiais v2.2.0 (000 Normal, 001 Rasgo, 002 Deformação) */}
                  <div className="space-y-1.5">
                    <div className="text-[11px] text-slate-400">
                      Distribuição Softmax por Classe (000 Normal · 001 Rasgo · 002 Deformação)
                    </div>
                    {OFFICIAL_OUTPUT_CLASSES.map((cls) => {
                      const prob = snapshot?.classProbabilities[cls.systemName];
                      const pct = prob !== undefined ? Math.min(100, Math.max(0, prob * 100)) : 0;
                      const isWinner =
                        outputSummary.hasRealOutput &&
                        outputSummary.predictedClass.code === cls.code;
                      return (
                        <div key={cls.code} className="space-y-0.5">
                          <div className="flex items-center justify-between text-[11px]">
                            <span
                              className={
                                isWinner
                                  ? 'font-mono font-semibold text-slate-100'
                                  : 'font-mono text-slate-400'
                              }
                            >
                              {cls.label}
                            </span>
                            <span className="font-mono tabular-nums text-slate-300">
                              {prob !== undefined ? `${pct.toFixed(1)}%` : '--'}
                            </span>
                          </div>
                          <div className="h-1.5 bg-[#0F172A] rounded overflow-hidden">
                            <div
                              className="h-full transition-all duration-150"
                              style={{
                                width: `${pct}%`,
                                backgroundColor: isWinner ? cls.color : '#38BDF8',
                                opacity: isWinner ? 1 : 0.65,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="text-[10px] text-slate-500 pt-2 border-t border-[#172235]">
                  Limiar de detecção configurado: {(settings.confidenceThreshold * 100).toFixed(0)}% · Probabilidades internas separadas da confirmação de defeito.
                </div>
              </div>
            </div>
          </div>

          {/* SEÇÃO INFERIOR: 4. Camadas Intermediárias & Feature Maps + Detecção / Salience */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            {/* 4. CAMADAS INTERMEDIÁRIAS */}
            <div className="xl:col-span-7 bg-[#0B111E] border border-[#172235] rounded-md p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                  <Layers className="w-4 h-4 text-cyan-400" />
                  Camadas Intermediárias — Inspeção de Operações e Feature Maps
                </h2>
                <select
                  value={activeLayer?.id || selectedLayerId}
                  onChange={(e) => setSelectedLayerId(e.target.value)}
                  className="bg-[#070B14] border border-[#1E2E46] rounded px-2.5 py-1 text-slate-200 font-mono text-xs"
                >
                  {(snapshot?.layers || [
                    {id: 'L0_INPUT', name: 'L00_Input_Features_28D', shape: '1 × 28'},
                    {id: 'L0_EXTRACT', name: 'L01_Visual_Feature_Maps', shape: '6 × 64 × 64'},
                    {id: 'L1_HIDDEN', name: 'L02_Dense_LeakyReLU_32', shape: '1 × 32'},
                    {id: 'L2_OUTPUT', name: 'L03_Softmax_Head', shape: '1 × N'},
                  ]).map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name} ({l.shape})
                    </option>
                  ))}
                </select>
              </div>

              {/* Metadados da Camada Selecionada: Nome, Tipo de operação, Ativações, Intensidade média */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="bg-[#070B14] border border-[#172235] rounded px-3 py-2">
                  <div className="text-[11px] text-slate-400">Nome da Camada</div>
                  <div className="text-xs font-mono font-semibold text-cyan-300 mt-1 truncate" title={activeLayer?.name}>
                    {activeLayer?.name || 'Aguardando'}
                  </div>
                </div>
                <div className="bg-[#070B14] border border-[#172235] rounded px-3 py-2">
                  <div className="text-[11px] text-slate-400">Tipo de Operação</div>
                  <div className="text-xs font-mono font-semibold text-slate-200 mt-1 truncate">
                    {activeLayer?.moduleType || '--'}
                  </div>
                </div>
                <div className="bg-[#070B14] border border-[#172235] rounded px-3 py-2">
                  <div className="text-[11px] text-slate-400">Unidades Ativas</div>
                  <div className="text-xs font-mono font-semibold text-slate-100 tabular-nums mt-1">
                    {activeLayer ? `${activeLayer.activeUnits} / ${activeLayer.totalUnits}` : '--'}
                  </div>
                </div>
                <div className="bg-[#070B14] border border-[#172235] rounded px-3 py-2">
                  <div className="text-[11px] text-slate-400">Intensidade Média</div>
                  <div className="text-xs font-mono font-semibold text-cyan-300 tabular-nums mt-1">
                    {activeLayer ? activeLayer.meanActivation.toFixed(3) : '--'}
                  </div>
                </div>
              </div>

              {/* Feature Maps Representativos Reais */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-300">Feature Maps Representativos Extraídos da ROI</span>
                  <span className="text-[11px] font-mono text-slate-500">6 canais espaciais 64×64</span>
                </div>
                {snapshot && snapshot.featureMaps && snapshot.featureMaps.length > 0 ? (
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                    {snapshot.featureMaps.map((fm) => (
                      <div
                        key={fm.id}
                        className="border border-[#172235] bg-[#05080F] rounded overflow-hidden"
                      >
                        <img
                          src={fm.dataUrl}
                          alt={fm.label}
                          className="w-full h-16 object-cover block"
                        />
                        <div className="p-1.5">
                          <div className="text-[10px] font-mono text-slate-200 truncate">
                            {fm.label.replace(/^FM-\d+\s+/, '')}
                          </div>
                          <div className="text-[10px] font-mono text-cyan-400 tabular-nums">
                            μ {fm.meanIntensity.toFixed(2)}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="h-20 flex items-center justify-center border border-[#172235] bg-[#05080F] rounded text-xs text-slate-500">
                    Os mapas espaciais reais (Sobel-X/Y, Bordas, Desvio, Contraste e HSV) serão exibidos durante a inspeção.
                  </div>
                )}
              </div>

              {/* Matriz de Ativações Reais da Camada Selecionada */}
              <div className="border border-[#172235] bg-[#05080F] rounded-md p-3">
                <div className="flex items-center justify-between text-xs mb-2">
                  <span className="font-mono text-slate-300">
                    {activeLayer
                      ? `Tensor ${activeLayer.shape} · Máx: ${activeLayer.maxActivation.toFixed(3)}`
                      : 'Tensor de ativações aguardando inferência'}
                  </span>
                  <span className="text-[11px] text-slate-500">Forward pass real</span>
                </div>
                {activeLayer && activeLayer.values.length > 0 ? (
                  <div className="grid grid-cols-4 sm:grid-cols-8 gap-1.5">
                    {activeLayer.values.map((val, idx) => {
                      const norm =
                        activeLayer.maxActivation > 1e-6
                          ? Math.min(1, Math.abs(val) / activeLayer.maxActivation)
                          : 0;
                      const bg =
                        val >= 0
                          ? `rgba(6, 182, 212, ${(0.08 + norm * 0.68).toFixed(2)})`
                          : `rgba(56, 189, 248, ${(0.06 + norm * 0.42).toFixed(2)})`;
                      const unitLabel =
                        activeLayer.id === 'L0_INPUT'
                          ? FEATURE_LABELS_28[idx] || `F${idx}`
                          : activeLayer.id === 'L0_EXTRACT'
                            ? `FM${idx + 1}`
                            : activeLayer.id === 'L2_OUTPUT'
                              ? `C${idx}`
                              : `U${String(idx).padStart(2, '0')}`;
                      return (
                        <div
                          key={idx}
                          style={{backgroundColor: bg}}
                          className="border border-[#172235] rounded px-1.5 py-1 text-center"
                        >
                          <div className="text-[9px] font-mono text-slate-300 truncate">{unitLabel}</div>
                          <div className="text-[11px] font-mono font-semibold text-slate-100 tabular-nums">
                            {val.toFixed(2)}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="h-24 flex items-center justify-center text-xs text-slate-500">
                    Inicie uma inspeção com um modelo promovido para observar as ativações reais desta camada.
                  </div>
                )}
              </div>
            </div>

            {/* DETECÇÃO, ROI E MAPA DE ATIVAÇÃO ESPACIAL */}
            <div className="xl:col-span-5 bg-[#0B111E] border border-[#172235] rounded-md p-4 space-y-3">
              <h2 className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-400" />
                Detecção Espacial, ROI e Mapa de Salience
              </h2>

              <div className="grid grid-cols-2 gap-3">
                <div className="border border-[#172235] bg-[#05080F] rounded-md overflow-hidden">
                  <div className="px-2.5 py-1.5 border-b border-[#172235] text-[11px] text-slate-400">
                    Região de Interesse & Caixas
                  </div>
                  <div className="h-44 flex items-center justify-center">
                    {snapshot?.detectionOverlayDataUrl ? (
                      <img
                        src={snapshot.detectionOverlayDataUrl}
                        alt="Overlay de detecção"
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <span className="text-xs text-slate-600">Sem quadro</span>
                    )}
                  </div>
                </div>

                <div className="border border-[#172235] bg-[#05080F] rounded-md overflow-hidden">
                  <div className="px-2.5 py-1.5 border-b border-[#172235] text-[11px] text-slate-400">
                    Mapa de Ativação Espacial
                  </div>
                  <div className="h-44 flex items-center justify-center">
                    {snapshot?.activationHeatmapDataUrl ? (
                      <img
                        src={snapshot.activationHeatmapDataUrl}
                        alt="Mapa de ativação espacial"
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <span className="text-xs text-slate-600">Sem quadro</span>
                    )}
                  </div>
                </div>
              </div>

              <div className="border border-[#172235] bg-[#05080F] rounded-md p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-300">Detecções Ativas no Quadro</span>
                  <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                    {snapshot ? `${snapshot.detections.length} região(ões)` : '0 regiões'}
                  </span>
                </div>
                {snapshot && snapshot.detections.length > 0 ? (
                  <div className="space-y-1.5">
                    {snapshot.detections.map((det, idx) => (
                      <div
                        key={`${det.categoryId}_${idx}`}
                        className="flex items-center justify-between text-xs border border-[#172235] bg-[#0B111E] rounded px-2.5 py-1.5"
                      >
                        <span className="font-mono text-slate-100">{det.categoryName}</span>
                        <span className="font-mono text-cyan-300 tabular-nums">
                          Confiança {(det.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs text-slate-500 py-2">
                    {snapshot
                      ? 'Nenhum defeito acima do limiar de confiança neste quadro (Operação 000 — Normal).'
                      : 'Aguardando início da inspeção com modelo promovido.'}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* MODO DE TREINAMENTO (E) — Preservado e modernizado */
        <div className="space-y-4">
          <div className="bg-[#0B111E] border border-[#172235] rounded-md p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-xs font-semibold text-slate-200">
                Modo de Treinamento — Métricas em Tempo Real e Evolução
              </h2>
              <span className="text-xs font-mono text-cyan-400">
                {liveTrainingProgress.active
                  ? `Treinando: Época ${liveTrainingProgress.epoch} / ${liveTrainingProgress.totalEpochs}`
                  : inspectedRun
                    ? `Inspecionando execução: ${inspectedRun.generationName}`
                    : 'Treinamento inativo'}
              </span>
            </div>

            {liveTrainingProgress.active && (
              <div className="w-full h-2 bg-[#111827] rounded overflow-hidden">
                <div
                  className="h-full bg-cyan-500 transition-all"
                  style={{
                    width: `${Math.round(
                      (liveTrainingProgress.epoch / Math.max(1, liveTrainingProgress.totalEpochs)) * 100,
                    )}%`,
                  }}
                />
              </div>
            )}

            {(() => {
              const lastPt =
                liveTrainingProgress.latest ||
                (chartPoints.length > 0 ? chartPoints[chartPoints.length - 1] : null);
              return (
                <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5">
                  {[
                    {label: 'Época', val: lastPt ? String(lastPt.epoch) : '--'},
                    {label: 'Train Loss', val: lastPt ? lastPt.trainLoss.toFixed(4) : '--'},
                    {label: 'Val Loss', val: lastPt ? lastPt.valLoss.toFixed(4) : '--'},
                    {label: 'Precision', val: lastPt ? `${(lastPt.precision * 100).toFixed(1)}%` : '--'},
                    {label: 'Recall', val: lastPt ? `${(lastPt.recall * 100).toFixed(1)}%` : '--'},
                    {label: 'mAP50', val: lastPt ? `${(lastPt.map50 * 100).toFixed(1)}%` : '--'},
                  ].map((k) => (
                    <div key={k.label} className="bg-[#05080F] border border-[#172235] rounded px-3 py-2">
                      <div className="text-[11px] text-slate-400">{k.label}</div>
                      <div className="font-mono font-semibold text-sm text-cyan-300 tabular-nums mt-0.5">
                        {k.val}
                      </div>
                    </div>
                  ))}
                </div>
              );
            })()}

            <MetricCurveSVG points={chartPoints} />
          </div>

          <div className="bg-[#0B111E] border border-[#172235] rounded-md p-4">
            <h3 className="text-xs font-semibold text-slate-200 mb-3">
              Histórico de Treinamentos (clique em uma execução para inspecionar as curvas)
            </h3>
            {trainingRuns.length === 0 ? (
              <div className="text-xs text-slate-500 py-6 text-center border border-[#172235] rounded">
                Nenhum treinamento registrado ainda.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-[#172235] text-slate-400">
                      <th className="py-2 pr-3 font-medium">Geração</th>
                      <th className="py-2 pr-3 font-medium">Origem</th>
                      <th className="py-2 pr-3 font-medium">Épocas</th>
                      <th className="py-2 pr-3 font-medium">Treino / Val / Teste</th>
                      <th className="py-2 pr-3 font-medium">Data</th>
                      <th className="py-2 pr-3 font-medium">Status</th>
                      <th className="py-2 font-medium">Resumo</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trainingRuns.map((run) => {
                      const active = inspectedRun?.id === run.id;
                      return (
                        <tr
                          key={run.id}
                          onClick={() => setSelectedRunId(run.id)}
                          className={`border-b border-[#172235]/60 cursor-pointer ${
                            active ? 'bg-cyan-500/10' : 'hover:bg-[#111827]'
                          }`}
                        >
                          <td className="py-2 pr-3 font-mono font-semibold text-cyan-300">
                            {run.generationName}
                          </td>
                          <td className="py-2 pr-3 text-slate-300">{run.baseModel}</td>
                          <td className="py-2 pr-3 font-mono tabular-nums text-slate-200">{run.epochs}</td>
                          <td className="py-2 pr-3 font-mono tabular-nums text-slate-300">
                            {run.trainImages} / {run.valImages} / {run.testImages}
                          </td>
                          <td className="py-2 pr-3 font-mono text-slate-400">
                            {new Date(run.startedAt).toLocaleString('pt-BR')}
                          </td>
                          <td className="py-2 pr-3 font-mono text-emerald-400">{run.status}</td>
                          <td className="py-2 text-slate-400 truncate max-w-xs">{run.summary}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
