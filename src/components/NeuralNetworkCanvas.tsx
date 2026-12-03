import React, {useEffect, useMemo, useRef, useState} from 'react';
import {NeuralObserverSnapshot, TrainedLocalModel} from '../types';

export interface OfficialOutputClass {
  code: string;
  label: string;
  systemName: string;
  categoryId: number;
  color: string;
}

export const OFFICIAL_OUTPUT_CLASSES: OfficialOutputClass[] = [
  {code: '000', label: '000 — Normal', systemName: 'Normal', categoryId: 1, color: '#10B981'},
  {code: '001', label: '001 — Mancha', systemName: 'Mancha', categoryId: 2, color: '#F59E0B'},
  {code: '002', label: '002 — Rasgo', systemName: 'Rasgo', categoryId: 3, color: '#EF4444'},
  {code: '003', label: '003 — Risco', systemName: 'Risco', categoryId: 5, color: '#38BDF8'},
  {code: '004', label: '004 — Furo', systemName: 'Furo', categoryId: 4, color: '#EC4899'},
  {code: '005', label: '005 — Deformação', systemName: 'Deformação', categoryId: 6, color: '#A855F7'},
  {code: '999', label: '999 — Outros', systemName: 'Outro defeito', categoryId: 7, color: '#FB923C'},
];

interface NeuronNode {
  layerIdx: number;
  layerId: string;
  nodeIdx: number;
  x: number;
  y: number;
  radius: number;
  label: string;
  detail: string;
  activation: number; // 0..1 normalized luminosity
  rawValue: number | null;
  color: string;
  isWinner?: boolean;
  isReal: boolean;
}

interface SynapseEdge {
  from: NeuronNode;
  to: NeuronNode;
  strength: number; // 0..1
  stageIdx: number; // 0, 1, 2
  accentColor: string;
  isPrimaryPath: boolean;
}

interface Props {
  snapshot: NeuralObserverSnapshot | null;
  activeModel: TrainedLocalModel | null;
  selectedLayerId: string;
  onSelectLayer: (layerId: string) => void;
  animationPaused: boolean;
  visualEffectsEnabled: boolean;
  isTraining: boolean;
  onPropagationStageChange?: (stageIdx: number) => void;
}

const INPUT_GROUP_LABELS = [
  {label: 'RGB μ', indices: [0, 1, 2], desc: 'Média espectral dos canais R, G, B'},
  {label: 'RGB σ', indices: [3, 4, 5], desc: 'Desvio-padrão cromático R, G, B'},
  {label: 'Lum μ/σ', indices: [6, 7], desc: 'Luminância média e dispersão global'},
  {label: 'Tonal', indices: [8, 9, 16, 17], desc: 'Proporção de pixels escuros/claros e amplitude'},
  {label: 'Grad', indices: [10, 11, 13, 14], desc: 'Gradientes direcionais horizontal e vertical'},
  {label: 'Bordas', indices: [12, 15], desc: 'Densidade de bordas e anisotropia'},
  {label: 'Contr', indices: [18, 19], desc: 'Contraste local e saturação média'},
  {label: 'Quad', indices: [20, 21, 22, 23, 24, 25, 26, 27], desc: 'Médias e desvios espaciais Q1–Q4'},
];

const EXTRACT_LABELS = [
  {label: 'Sobel-X', desc: 'FM-01 Gradiente horizontal'},
  {label: 'Sobel-Y', desc: 'FM-02 Gradiente vertical'},
  {label: 'Bordas', desc: 'FM-03 Magnitude de bordas |∇I|'},
  {label: 'Desvio', desc: 'FM-04 Desvio em relação ao fundo'},
  {label: 'Contraste', desc: 'FM-05 Filtro passa-alta local'},
  {label: 'Saturação', desc: 'FM-06 Canal cromático HSV'},
];

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [34, 211, 238];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

export const NeuralNetworkCanvas: React.FC<Props> = ({
  snapshot,
  activeModel,
  selectedLayerId,
  onSelectLayer,
  animationPaused,
  visualEffectsEnabled,
  isTraining,
  onPropagationStageChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [canvasSize, setCanvasSize] = useState({width: 820, height: 390});
  const [hoveredNode, setHoveredNode] = useState<NeuronNode | null>(null);

  // Controla a onda de propagação acionada por cada snapshot real
  const waveStartRef = useRef<number>(performance.now());
  const lastTimestampRef = useRef<number>(0);
  const pausedProgressRef = useRef<number>(0.85);
  const lastReportedStageRef = useRef<number>(-1);

  useEffect(() => {
    if (snapshot && snapshot.timestamp !== lastTimestampRef.current) {
      lastTimestampRef.current = snapshot.timestamp;
      waveStartRef.current = performance.now();
    }
  }, [snapshot]);

  // Observa redimensionamento responsivo do container
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(540, Math.floor(entry.contentRect.width));
        const h = Math.max(360, Math.min(430, Math.floor(w * 0.44)));
        setCanvasSize({width: w, height: h});
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Constrói o grafo da rede (nós + conexões) a partir das ativações REAIS quando disponíveis
  const graph = useMemo(() => {
    const {width, height} = canvasSize;
    const padX = Math.max(66, width * 0.085);
    const rightPad = Math.max(150, width * 0.2);
    const usableW = width - padX - rightPad;
    const colXs = [
      padX,
      padX + usableW * 0.34,
      padX + usableW * 0.68,
      padX + usableW,
    ];
    const topY = 54;
    const bottomY = height - 42;
    const usableH = bottomY - topY;

    const hasRealSnapshot = Boolean(snapshot && snapshot.layers.length > 0);
    const inputLayer = snapshot?.layers.find((l) => l.id === 'L0_INPUT');
    const extractLayer = snapshot?.layers.find((l) => l.id === 'L0_EXTRACT');
    const hiddenLayer = snapshot?.layers.find((l) => l.id === 'L1_HIDDEN');

    // Identifica classificação vencedora real
    let winningClassName = 'Normal';
    let highestDefectConf = 0;
    if (snapshot) {
      if (snapshot.detections.length > 0) {
        const bestDet = [...snapshot.detections].sort((a, b) => b.confidence - a.confidence)[0];
        winningClassName = bestDet.categoryName;
        highestDefectConf = bestDet.confidence;
      } else {
        const entries = Object.entries(snapshot.classProbabilities);
        if (entries.length > 0) {
          entries.sort((a, b) => b[1] - a[1]);
          winningClassName = entries[0][0];
          highestDefectConf = entries[0][1];
        }
      }
    }

    const layoutColumn = (count: number, x: number): number[] => {
      if (count <= 1) return [topY + usableH / 2];
      const step = usableH / (count - 1);
      return Array.from({length: count}, (_, i) => topY + i * step);
    };

    // 1. Camada de Entrada (8 grupos reais dos 28 descritores Z-Score)
    const inputMax = Math.max(1.2, inputLayer?.maxActivation || 1.2);
    const inputYs = layoutColumn(INPUT_GROUP_LABELS.length, colXs[0]);
    const inputNodes: NeuronNode[] = INPUT_GROUP_LABELS.map((grp, idx) => {
      let rawVal: number | null = null;
      let act = 0.16;
      if (hasRealSnapshot && inputLayer && inputLayer.values.length >= 28) {
        const vals = grp.indices.map((i) => Math.abs(inputLayer.values[i] ?? 0));
        rawVal = vals.reduce((a, b) => a + b, 0) / vals.length;
        act = Math.min(1, Math.max(0.12, rawVal / inputMax));
      }
      return {
        layerIdx: 0,
        layerId: 'L0_INPUT',
        nodeIdx: idx,
        x: colXs[0],
        y: inputYs[idx],
        radius: 10.5,
        label: grp.label,
        detail: grp.desc,
        activation: act,
        rawValue: rawVal,
        color: '#38BDF8',
        isReal: hasRealSnapshot,
      };
    });

    // 2. Camada Intermediária 1 — Extração Visual (6 mapas reais de características)
    const extractMax = Math.max(0.25, extractLayer?.maxActivation || 0.25);
    const extractYs = layoutColumn(EXTRACT_LABELS.length, colXs[1]);
    const extractNodes: NeuronNode[] = EXTRACT_LABELS.map((fm, idx) => {
      let rawVal: number | null = null;
      let act = 0.14;
      if (hasRealSnapshot && extractLayer && extractLayer.values[idx] !== undefined) {
        rawVal = extractLayer.values[idx];
        act = Math.min(1, Math.max(0.12, rawVal / extractMax));
      }
      return {
        layerIdx: 1,
        layerId: 'L0_EXTRACT',
        nodeIdx: idx,
        x: colXs[1],
        y: extractYs[idx],
        radius: 11.5,
        label: fm.label,
        detail: fm.desc,
        activation: act,
        rawValue: rawVal,
        color: '#22D3EE',
        isReal: hasRealSnapshot,
      };
    });

    // 3. Camada Intermediária 2 — Oculta Densa (32 unidades LeakyReLU agrupadas em 10 nós representativos)
    const hiddenNodeCount = 10;
    const hiddenMax = Math.max(0.5, hiddenLayer?.maxActivation || 0.5);
    const hiddenYs = layoutColumn(hiddenNodeCount, colXs[2]);
    const hiddenSlices: number[][] = [];
    const hiddenNodes: NeuronNode[] = Array.from({length: hiddenNodeCount}, (_, idx) => {
      const startU = Math.floor((idx * 32) / hiddenNodeCount);
      const endU = Math.floor(((idx + 1) * 32) / hiddenNodeCount);
      const sliceIndices: number[] = [];
      for (let u = startU; u < endU; u++) sliceIndices.push(u);
      hiddenSlices.push(sliceIndices);

      let rawVal: number | null = null;
      let act = 0.14;
      if (hasRealSnapshot && hiddenLayer && hiddenLayer.values.length > 0) {
        const vals = sliceIndices.map((u) => Math.max(0, hiddenLayer.values[u] ?? 0));
        rawVal = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
        act = Math.min(1, Math.max(0.1, rawVal / hiddenMax));
      }

      return {
        layerIdx: 2,
        layerId: 'L1_HIDDEN',
        nodeIdx: idx,
        x: colXs[2],
        y: hiddenYs[idx],
        radius: 10,
        label: `H${String(idx + 1).padStart(2, '0')}`,
        detail: `Unidades reais U${String(startU).padStart(2, '0')}–U${String(endU - 1).padStart(2, '0')} (LeakyReLU)`,
        activation: act,
        rawValue: rawVal,
        color: '#06B6D4',
        isReal: hasRealSnapshot,
      };
    });

    // 4. Camada de Saída — 7 Classes Oficiais do Sistema (000..999)
    const outputYs = layoutColumn(OFFICIAL_OUTPUT_CLASSES.length, colXs[3]);
    const outputNodes: NeuronNode[] = OFFICIAL_OUTPUT_CLASSES.map((cls, idx) => {
      const prob = snapshot?.classProbabilities[cls.systemName];
      const hasProb = prob !== undefined;
      const isWinner = hasRealSnapshot && cls.systemName === winningClassName;
      const act = hasProb ? Math.min(1, Math.max(0.08, prob)) : 0.1;
      return {
        layerIdx: 3,
        layerId: 'L2_OUTPUT',
        nodeIdx: idx,
        x: colXs[3],
        y: outputYs[idx],
        radius: isWinner ? 13 : 11,
        label: cls.label,
        detail: hasProb
          ? `Probabilidade Softmax: ${(prob * 100).toFixed(1)}%`
          : 'Classe não treinada no modelo ativo ou aguardando inferência',
        activation: act,
        rawValue: hasProb ? prob : null,
        color: cls.color,
        isWinner,
        isReal: hasProb,
      };
    });

    const columns = [
      {
        id: 'L0_INPUT',
        x: colXs[0],
        title: 'ENTRADA',
        subtitle: hasRealSnapshot ? '28D → 8 grupos' : 'Canais RGB',
        nodes: inputNodes,
      },
      {
        id: 'L0_EXTRACT',
        x: colXs[1],
        title: 'EXTRAÇÃO',
        subtitle: '6 Feature Maps',
        nodes: extractNodes,
      },
      {
        id: 'L1_HIDDEN',
        x: colXs[2],
        title: 'OCULTA DENSA',
        subtitle: '32U LeakyReLU',
        nodes: hiddenNodes,
      },
      {
        id: 'L2_OUTPUT',
        x: colXs[3],
        title: 'SAÍDA',
        subtitle: '7 Classes',
        nodes: outputNodes,
      },
    ];

    // Conexões entre camadas adjacentes
    const edges: SynapseEdge[] = [];

    // Stage 0: Entrada -> Extração
    for (const a of inputNodes) {
      for (const b of extractNodes) {
        const strength = hasRealSnapshot
          ? Math.min(1, (a.activation * 0.55 + b.activation * 0.45))
          : 0.22;
        edges.push({
          from: a,
          to: b,
          strength,
          stageIdx: 0,
          accentColor: '#38BDF8',
          isPrimaryPath: hasRealSnapshot && strength > 0.52,
        });
      }
    }

    // Stage 1: Extração -> Oculta Densa
    for (const a of extractNodes) {
      for (const b of hiddenNodes) {
        const strength = hasRealSnapshot
          ? Math.min(1, (a.activation * 0.45 + b.activation * 0.55))
          : 0.2;
        edges.push({
          from: a,
          to: b,
          strength,
          stageIdx: 1,
          accentColor: '#22D3EE',
          isPrimaryPath: hasRealSnapshot && strength > 0.5,
        });
      }
    }

    // Stage 2: Oculta Densa -> Saída (usa pesos REAIS w2 do modelo quando disponíveis)
    const weights = activeModel?.weights;
    for (let hIdx = 0; hIdx < hiddenNodes.length; hIdx++) {
      const a = hiddenNodes[hIdx];
      const slice = hiddenSlices[hIdx];
      for (let oIdx = 0; oIdx < outputNodes.length; oIdx++) {
        const b = outputNodes[oIdx];
        const cls = OFFICIAL_OUTPUT_CLASSES[oIdx];
        let weightMag = 0.24;
        if (weights) {
          const modelOutIdx = weights.classIds.indexOf(cls.categoryId);
          if (modelOutIdx >= 0) {
            const offset = modelOutIdx * weights.hiddenSize;
            let sumAbsW = 0;
            for (const u of slice) {
              sumAbsW += Math.abs(weights.w2[offset + u] ?? 0);
            }
            const avgW = sumAbsW / Math.max(1, slice.length);
            weightMag = Math.min(1, avgW * 1.45);
          } else {
            weightMag = 0.08;
          }
        }
        const strength = hasRealSnapshot
          ? Math.min(1, weightMag * 0.45 + a.activation * 0.25 + b.activation * 0.45)
          : Math.max(0.12, weightMag * 0.45);
        edges.push({
          from: a,
          to: b,
          strength,
          stageIdx: 2,
          accentColor: b.isWinner ? b.color : '#22D3EE',
          isPrimaryPath: Boolean(b.isWinner && strength > 0.34),
        });
      }
    }

    return {
      columns,
      allNodes: [...inputNodes, ...extractNodes, ...hiddenNodes, ...outputNodes],
      edges,
      hasRealSnapshot,
      winningClassName,
      highestDefectConf,
    };
  }, [canvasSize, snapshot, activeModel]);

  // Loop leve de renderização em Canvas (suave, responsivo e respeitando Pausar e Efeitos Visuais)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = canvasSize.width * dpr;
    canvas.height = canvasSize.height * dpr;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let rafId = 0;

    const drawFrame = (now: number) => {
      ctx.save();
      ctx.scale(dpr, dpr);

      const {width, height} = canvasSize;
      ctx.clearRect(0, 0, width, height);

      // Fundo técnico escuro com grade sutil calibrada
      ctx.fillStyle = '#05080F';
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = 'rgba(30, 41, 59, 0.26)';
      ctx.lineWidth = 1;
      const gridStep = 32;
      ctx.beginPath();
      for (let gx = gridStep; gx < width; gx += gridStep) {
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, height);
      }
      for (let gy = gridStep; gy < height; gy += gridStep) {
        ctx.moveTo(0, gy);
        ctx.lineTo(width, gy);
      }
      ctx.stroke();

      // Calcula fase atual da onda de propagação (0..1)
      const cycleMs = graph.hasRealSnapshot ? 1650 : 2800;
      let waveProgress = pausedProgressRef.current;
      if (!animationPaused && visualEffectsEnabled && !prefersReducedMotion) {
        const elapsed = now - waveStartRef.current;
        waveProgress = (elapsed % cycleMs) / cycleMs;
        pausedProgressRef.current = waveProgress;
      } else if (!visualEffectsEnabled) {
        waveProgress = 1.0;
      }

      // Estágio ativo atual (0: Entrada, 1: Extração, 2: Oculta, 3: Saída)
      const activeStage =
        !visualEffectsEnabled || (!graph.hasRealSnapshot && !isTraining)
          ? -1
          : Math.min(3, Math.floor(waveProgress * 4));

      if (onPropagationStageChange && activeStage !== lastReportedStageRef.current) {
        lastReportedStageRef.current = activeStage;
        onPropagationStageChange(activeStage);
      }

      // Faixas sutis verticais destacando camada selecionada ou em processamento
      for (let cIdx = 0; cIdx < graph.columns.length; cIdx++) {
        const col = graph.columns[cIdx];
        const isSelected = col.id === selectedLayerId;
        const isProcessingNow = activeStage === cIdx && visualEffectsEnabled;
        const colW = cIdx === 3 ? 165 : 74;
        const colLeft = cIdx === 3 ? col.x - 24 : col.x - colW / 2;

        if (isSelected || isProcessingNow) {
          ctx.fillStyle = isSelected
            ? 'rgba(6, 182, 212, 0.08)'
            : 'rgba(56, 189, 248, 0.05)';
          ctx.strokeStyle = isSelected
            ? 'rgba(34, 211, 238, 0.45)'
            : 'rgba(56, 189, 248, 0.25)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(colLeft, 12, colW, height - 24, 6);
          ctx.fill();
          ctx.stroke();
        }

        // Cabeçalho de cada camada
        ctx.textAlign = cIdx === 3 ? 'left' : 'center';
        const headerX = cIdx === 3 ? col.x - 12 : col.x;
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillStyle = isSelected || isProcessingNow ? '#22D3EE' : '#94A3B8';
        ctx.fillText(col.title, headerX, 27);
        ctx.font = '400 9.5px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = '#64748B';
        ctx.fillText(col.subtitle, headerX, 40);
      }

      // 1. Desenha conexões finas entre neurônios
      for (const edge of graph.edges) {
        const [r, g, b] = hexToRgb(edge.accentColor);
        const stageStart = edge.stageIdx / 3;
        const stageEnd = (edge.stageIdx + 1) / 3;
        const inStage =
          visualEffectsEnabled && waveProgress >= stageStart && waveProgress <= stageEnd;

        const baseAlpha = graph.hasRealSnapshot
          ? 0.06 + edge.strength * (edge.isPrimaryPath ? 0.44 : 0.22)
          : 0.08 + edge.strength * 0.14;
        const boost = inStage && edge.isPrimaryPath ? 0.18 : 0;

        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(0.82, baseAlpha + boost).toFixed(3)})`;
        ctx.lineWidth = edge.isPrimaryPath ? 1.35 : 0.75;
        ctx.beginPath();
        ctx.moveTo(edge.from.x, edge.from.y);
        ctx.lineTo(edge.to.x, edge.to.y);
        ctx.stroke();
      }

      // 2. Desenha sinais luminosos percorrendo as conexões ativas
      if (visualEffectsEnabled && !prefersReducedMotion && (graph.hasRealSnapshot || isTraining)) {
        for (let i = 0; i < graph.edges.length; i++) {
          const edge = graph.edges[i];
          // Filtra conexões de alta energia para manter visual limpo e fluido
          if (!edge.isPrimaryPath && i % 4 !== 0) continue;

          const stageStart = edge.stageIdx / 3;
          const stageSpan = 1 / 3;
          const localT = (waveProgress - stageStart) / stageSpan;
          if (localT < 0 || localT > 1) continue;

          const px = edge.from.x + (edge.to.x - edge.from.x) * localT;
          const py = edge.from.y + (edge.to.y - edge.from.y) * localT;
          const tailT = Math.max(0, localT - 0.12);
          const tx = edge.from.x + (edge.to.x - edge.from.x) * tailT;
          const ty = edge.from.y + (edge.to.y - edge.from.y) * tailT;

          const [r, g, b] = hexToRgb(edge.accentColor);

          // Rastro luminoso suave
          const grad = ctx.createLinearGradient(tx, ty, px, py);
          grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0)`);
          grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, ${(edge.isPrimaryPath ? 0.92 : 0.48).toFixed(2)})`);
          ctx.strokeStyle = grad;
          ctx.lineWidth = edge.isPrimaryPath ? 2.4 : 1.4;
          ctx.beginPath();
          ctx.moveTo(tx, ty);
          ctx.lineTo(px, py);
          ctx.stroke();

          // Núcleo luminoso do pulso
          const pulseRadius = edge.isPrimaryPath ? 3.2 : 2.1;
          const glow = ctx.createRadialGradient(px, py, 0, px, py, pulseRadius * 2.8);
          glow.addColorStop(0, '#FFFFFF');
          glow.addColorStop(0.35, `rgba(${r}, ${g}, ${b}, 0.95)`);
          glow.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(px, py, pulseRadius * 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 3. Desenha neurônios circulares com intensidade luminosa proporcional à ativação real
      for (const node of graph.allNodes) {
        const [r, g, b] = hexToRgb(node.color);
        const isHovered =
          hoveredNode?.layerId === node.layerId && hoveredNode?.nodeIdx === node.nodeIdx;
        const layerWavePeak =
          visualEffectsEnabled && activeStage === node.layerIdx ? 0.25 : 0;
        const energy = Math.min(1, node.activation + layerWavePeak);

        // Halo externo luminoso proporcional à ativação real
        if (visualEffectsEnabled && (energy > 0.22 || node.isWinner || isHovered)) {
          const haloR = node.radius * (node.isWinner ? 2.6 : 1.9 + energy * 0.6);
          const halo = ctx.createRadialGradient(node.x, node.y, node.radius * 0.4, node.x, node.y, haloR);
          halo.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(node.isWinner ? 0.55 : energy * 0.36).toFixed(2)})`);
          halo.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
          ctx.fillStyle = halo;
          ctx.beginPath();
          ctx.arc(node.x, node.y, haloR, 0, Math.PI * 2);
          ctx.fill();
        }

        // Anel pulsante para a classe vencedora efetivamente produzida pela IA
        if (node.isWinner && visualEffectsEnabled && !prefersReducedMotion) {
          const ringPhase = (now % 1400) / 1400;
          const ringR = node.radius + 3 + ringPhase * 9;
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(1 - ringPhase) * 0.7})`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(node.x, node.y, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Corpo circular do neurônio
        ctx.fillStyle = '#070C16';
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.fill();

        // Preenchimento luminoso interno (intensidade real da ativação)
        const innerGrad = ctx.createRadialGradient(
          node.x - node.radius * 0.25,
          node.y - node.radius * 0.25,
          1,
          node.x,
          node.y,
          node.radius,
        );
        const coreAlpha = graph.hasRealSnapshot ? 0.16 + energy * 0.82 : 0.14;
        innerGrad.addColorStop(
          0,
          node.isWinner || energy > 0.72
            ? `rgba(240, 253, 255, ${Math.min(0.95, coreAlpha + 0.15).toFixed(2)})`
            : `rgba(${r}, ${g}, ${b}, ${coreAlpha.toFixed(2)})`,
        );
        innerGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, ${(coreAlpha * 0.42).toFixed(2)})`);
        ctx.fillStyle = innerGrad;
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius - 1, 0, Math.PI * 2);
        ctx.fill();

        // Borda nítida do neurônio
        ctx.strokeStyle =
          isHovered || node.isWinner
            ? '#F8FAFC'
            : `rgba(${r}, ${g}, ${b}, ${(0.35 + energy * 0.65).toFixed(2)})`;
        ctx.lineWidth = node.isWinner || isHovered ? 2 : 1.25;
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.stroke();

        // Rótulos externos dos neurônios de entrada e saída
        if (node.layerIdx === 0) {
          ctx.textAlign = 'right';
          ctx.font = '500 10px "JetBrains Mono", monospace';
          ctx.fillStyle = energy > 0.45 ? '#E2E8F0' : '#94A3B8';
          ctx.fillText(node.label, node.x - node.radius - 8, node.y + 3.5);
        } else if (node.layerIdx === 3) {
          ctx.textAlign = 'left';
          ctx.font = node.isWinner
            ? '700 11px "JetBrains Mono", monospace'
            : '500 10.5px "JetBrains Mono", monospace';
          ctx.fillStyle = node.isWinner ? '#F8FAFC' : '#94A3B8';
          ctx.fillText(node.label, node.x + node.radius + 10, node.y + 3.5);
        }
      }

      // Rodapé discreto indicando direção do fluxo e transparência de dados
      ctx.textAlign = 'left';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#64748B';
      const footerLeft = graph.hasRealSnapshot
        ? 'FLUXO REAL: ENTRADA → EXTRAÇÃO → OCULTA DENSA (32U) → SAÍDA  ·  Clique em uma camada para inspecionar'
        : 'MODO STANDBY: Representação topológica ilustrativa até iniciar a inspeção com modelo treinado';
      ctx.fillText(footerLeft, 14, height - 10);

      ctx.restore();

      if (!animationPaused && visualEffectsEnabled && !prefersReducedMotion) {
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => cancelAnimationFrame(rafId);
  }, [
    canvasSize,
    graph,
    selectedLayerId,
    animationPaused,
    visualEffectsEnabled,
    hoveredNode,
    isTraining,
    onPropagationStageChange,
  ]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let found: NeuronNode | null = null;
    for (const node of graph.allNodes) {
      if (Math.hypot(mx - node.x, my - node.y) <= node.radius + 6) {
        found = node;
        break;
      }
    }
    setHoveredNode(found);
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    // Seleciona a coluna mais próxima do clique
    let closest = graph.columns[0];
    let minDist = Infinity;
    for (const col of graph.columns) {
      const dist = Math.abs(mx - col.x);
      if (dist < minDist) {
        minDist = dist;
        closest = col;
      }
    }
    if (closest) {
      onSelectLayer(closest.id);
    }
  };

  return (
    <div ref={containerRef} className="relative w-full select-none">
      <canvas
        ref={canvasRef}
        style={{width: `${canvasSize.width}px`, height: `${canvasSize.height}px`}}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoveredNode(null)}
        onClick={handleClick}
        className="block w-full rounded-md border border-[#172235] cursor-pointer"
      />

      {hoveredNode && (
        <div
          className="pointer-events-none absolute z-20 px-3 py-2 bg-[#0B111E]/95 border border-cyan-500/40 rounded text-xs shadow-lg"
          style={{
            left: Math.min(canvasSize.width - 240, Math.max(12, hoveredNode.x + 16)),
            top: Math.max(12, hoveredNode.y - 44),
          }}
        >
          <div className="font-mono font-semibold text-cyan-300">{hoveredNode.label}</div>
          <div className="text-[11px] text-slate-300 mt-0.5">{hoveredNode.detail}</div>
          <div className="text-[11px] font-mono text-slate-400 mt-1 tabular-nums">
            {hoveredNode.rawValue !== null
              ? `Ativação real: ${hoveredNode.rawValue.toFixed(3)} · Intensidade ${(hoveredNode.activation * 100).toFixed(0)}%`
              : 'Sem inferência ativa (representação topológica)'}
          </div>
        </div>
      )}
    </div>
  );
};
