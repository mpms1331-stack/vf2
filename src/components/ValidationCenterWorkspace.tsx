import React, {useEffect, useMemo, useRef, useState} from 'react';
import {Check, HelpCircle, ShieldCheck, X} from 'lucide-react';
import {
  CATEGORIES,
  DetectionEvent,
  LEARNING_FOLDERS,
  NormalizedBBox,
  ValidationStatus,
} from '../types';

interface Props {
  events: DetectionEvent[];
  focusedEventId: string | null;
  onClearFocus: () => void;
  onSubmitFeedback: (params: {
    eventId: string;
    decision: 'confirmed' | 'corrected' | 'unsure';
    correctedCategory?: string;
    correctedBBoxNorm?: NormalizedBBox | null;
    operatorNotes?: string;
  }) => Promise<void>;
}

export const ValidationCenterWorkspace: React.FC<Props> = ({
  events,
  focusedEventId,
  onClearFocus,
  onSubmitFeedback,
}) => {
  const [statusFilter, setStatusFilter] = useState<'all' | ValidationStatus>('pending');
  const [categoryFilter, setCategoryFilter] = useState<string>('Todas');
  const [minConfidence, setMinConfidence] = useState<number>(0);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showCorrection, setShowCorrection] = useState<boolean>(false);
  const [correctionCategory, setCorrectionCategory] = useState<string>('Normal');
  const [notes, setNotes] = useState<string>('');
  const [editedBBox, setEditedBBox] = useState<NormalizedBBox | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);

  // Estado de desenho manual de caixa delimitadora sobre a fotografia original
  const imgContainerRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{x: number; y: number} | null>(null);
  const [dragCurr, setDragCurr] = useState<{x: number; y: number} | null>(null);

  // Quando o operador clica em um código de ocorrência na Inspeção ou Histórico
  useEffect(() => {
    if (focusedEventId) {
      const target = events.find((e) => e.id === focusedEventId);
      if (target) {
        setStatusFilter('all');
        setCategoryFilter('Todas');
        setMinConfidence(0);
        setSelectedId(target.id);
        setEditedBBox(target.correctedBBoxNorm ?? target.bboxNorm);
        setNotes(target.operatorNotes || '');
        setShowCorrection(false);
      }
      onClearFocus();
    }
  }, [focusedEventId, events, onClearFocus]);

  const filteredEvents = useMemo(() => {
    return events.filter((e) => {
      if (statusFilter !== 'all' && e.validationStatus !== statusFilter) return false;
      if (categoryFilter !== 'Todas' && e.predictedCategory !== categoryFilter) return false;
      if (e.confidence < minConfidence) return false;
      return true;
    });
  }, [events, statusFilter, categoryFilter, minConfidence]);

  const selectedEvent = useMemo(() => {
    if (selectedId) {
      const found = filteredEvents.find((e) => e.id === selectedId) || events.find((e) => e.id === selectedId);
      if (found) return found;
    }
    return filteredEvents[0] || null;
  }, [selectedId, filteredEvents, events]);

  useEffect(() => {
    if (selectedEvent) {
      setEditedBBox(selectedEvent.correctedBBoxNorm ?? selectedEvent.bboxNorm);
      setNotes(selectedEvent.operatorNotes || '');
      setShowCorrection(false);
    }
  }, [selectedEvent?.id]);

  const pendingCount = useMemo(
    () => events.filter((e) => e.validationStatus === 'pending').length,
    [events],
  );

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!imgContainerRef.current) return;
    const rect = imgContainerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setDragStart({x, y});
    setDragCurr({x, y});
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragStart || !imgContainerRef.current) return;
    const rect = imgContainerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setDragCurr({x, y});
  };

  const handleMouseUp = () => {
    if (!dragStart || !dragCurr) return;
    const x1 = Math.min(dragStart.x, dragCurr.x);
    const y1 = Math.min(dragStart.y, dragCurr.y);
    const x2 = Math.max(dragStart.x, dragCurr.x);
    const y2 = Math.max(dragStart.y, dragCurr.y);
    if (x2 - x1 > 0.03 && y2 - y1 > 0.03) {
      setEditedBBox({
        xCenter: (x1 + x2) / 2,
        yCenter: (y1 + y2) / 2,
        width: x2 - x1,
        height: y2 - y1,
      });
    }
    setDragStart(null);
    setDragCurr(null);
  };

  const submitDecision = async (decision: 'confirmed' | 'corrected' | 'unsure') => {
    if (!selectedEvent || submitting) return;
    setSubmitting(true);
    try {
      await onSubmitFeedback({
        eventId: selectedEvent.id,
        decision,
        correctedCategory: decision === 'corrected' ? correctionCategory : undefined,
        correctedBBoxNorm:
          decision === 'corrected' && correctionCategory === 'Normal' ? null : editedBBox,
        operatorNotes: notes.trim(),
      });
      setShowCorrection(false);
    } finally {
      setSubmitting(false);
    }
  };

  const priorityColor = (level: DetectionEvent['priorityLevel']) => {
    if (level === 'ALTA') return 'text-rose-400';
    if (level === 'AUDITORIA') return 'text-amber-400';
    if (level === 'MÉDIA') return 'text-cyan-400';
    return 'text-slate-400';
  };

  const statusText = (st: ValidationStatus) => {
    if (st === 'pending') return {label: 'PENDENTE', cls: 'text-amber-400'};
    if (st === 'approved') return {label: 'APROVADA', cls: 'text-emerald-400'};
    if (st === 'rejected') return {label: 'REJEITADA (NORMAL)', cls: 'text-rose-400'};
    return {label: 'CORRIGIDA', cls: 'text-cyan-400'};
  };

  const activeBox = editedBBox || selectedEvent?.bboxNorm || null;

  return (
    <div className="p-5 space-y-4">
      {/* Cabeçalho */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E293B] pb-4">
        <div>
          <h1 className="text-lg font-semibold text-slate-100 tracking-tight flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-cyan-400" />
            Central de Validação — Human-in-the-Loop & Active Learning
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Previsões da IA nunca entram automaticamente no treinamento. Valide, corrija ou mantenha em análise sem interromper a inspeção.
          </p>
        </div>

        <div className="flex items-center gap-5 text-xs font-mono tabular-nums">
          <span className="text-amber-400 font-semibold">{pendingCount} pendente(s)</span>
          <span className="text-slate-400">{events.length} evento(s) no total</span>
        </div>
      </div>

      {/* Filtros */}
      <div className="flex flex-wrap items-center gap-3 bg-[#0D121B] border border-[#1E293B] rounded-md px-3.5 py-2.5 text-xs">
        <div className="flex items-center gap-2">
          <span className="text-slate-400">Status:</span>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as 'all' | ValidationStatus)}
            className="bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200"
          >
            <option value="pending">Pendentes</option>
            <option value="approved">Aprovadas (SIM)</option>
            <option value="rejected">Rejeitadas (Normal)</option>
            <option value="corrected">Corrigidas</option>
            <option value="all">Todas</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-slate-400">Categoria prevista:</span>
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200"
          >
            <option value="Todas">Todas</option>
            {CATEGORIES.map((c) => (
              <option key={c.id} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-slate-400">Confiança mínima:</span>
          <input
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={minConfidence}
            onChange={(e) => setMinConfidence(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
            className="w-16 bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200 font-mono tabular-nums"
          />
        </div>
      </div>

      {/* Corpo: Fila Priorizada à Esquerda | Inspeção Ampliada + Ações à Direita */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Fila Priorizada por Active Learning */}
        <div className="xl:col-span-4 bg-[#0D121B] border border-[#1E293B] rounded-md flex flex-col max-h-[680px]">
          <div className="px-3.5 py-2.5 border-b border-[#1E293B] flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Fila Ordenada por LEARNING PRIORITY
            </span>
            <span className="text-[11px] font-mono text-slate-500">{filteredEvents.length} itens</span>
          </div>

          <div className="overflow-y-auto divide-y divide-[#1E293B]/70 flex-1">
            {filteredEvents.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                Nenhuma ocorrência corresponde aos filtros selecionados.
              </div>
            ) : (
              filteredEvents.map((ev) => {
                const isSel = selectedEvent?.id === ev.id;
                const st = statusText(ev.validationStatus);
                return (
                  <button
                    key={ev.id}
                    onClick={() => setSelectedId(ev.id)}
                    className={`w-full text-left px-3.5 py-3 transition-colors ${
                      isSel ? 'bg-cyan-500/12' : 'hover:bg-[#111827]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-mono font-semibold text-slate-100">
                        [{ev.pauseCode}] {ev.predictedCategory}
                      </span>
                      <span className={`font-mono font-semibold tabular-nums ${priorityColor(ev.priorityLevel)}`}>
                        PRIO {ev.learningPriority.toFixed(0)} · {ev.priorityLevel}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mt-1">
                      <span>Confiança {(ev.confidence * 100).toFixed(1)}%</span>
                      <span className={st.cls}>{st.label}</span>
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1 truncate">
                      {ev.priorityReasons[0] || ev.timestamp}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Visualizador Ampliado + Editor Manual de Caixa + Decisão Humana */}
        <div className="xl:col-span-8 bg-[#0D121B] border border-[#1E293B] rounded-md p-4 space-y-4">
          {!selectedEvent ? (
            <div className="h-96 flex items-center justify-center text-xs text-slate-500">
              Selecione uma ocorrência na fila para inspecionar a fotografia original, o recorte e validar.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#1E293B] pb-3">
                <div>
                  <div className="text-sm font-semibold text-slate-100">
                    DEFEITO IDENTIFICADO: {selectedEvent.predictedCategory.toUpperCase()} — A classificação está correta?
                  </div>
                  <div className="text-xs font-mono text-slate-400 mt-1">
                    Código {selectedEvent.pauseCode} · Confiança {(selectedEvent.confidence * 100).toFixed(1)}% · Modelo{' '}
                    {selectedEvent.modelVersion} · {new Date(selectedEvent.timestamp).toLocaleString('pt-BR')}
                  </div>
                  <div className="text-xs text-cyan-400 mt-1">
                    Motivos Active Learning: {selectedEvent.priorityReasons.join(' · ')}
                  </div>
                </div>
                <div className="text-right font-mono text-xs">
                  <div className={statusText(selectedEvent.validationStatus).cls}>
                    {statusText(selectedEvent.validationStatus).label}
                  </div>
                  {selectedEvent.validatedCategory && (
                    <div className="text-slate-300 mt-0.5">
                      Verdade humana: {selectedEvent.validatedCategory}
                    </div>
                  )}
                </div>
              </div>

              {/* Foto Original (arrastável para ajustar caixa) + Recorte Ampliado */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
                <div className="lg:col-span-8 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span>Fotografia Original (arraste sobre a imagem para corrigir a caixa delimitadora)</span>
                    <button
                      onClick={() => setEditedBBox(selectedEvent.bboxNorm)}
                      className="text-cyan-400 hover:underline"
                    >
                      Restaurar caixa da IA
                    </button>
                  </div>
                  <div
                    ref={imgContainerRef}
                    onMouseDown={handleMouseDown}
                    onMouseMove={handleMouseMove}
                    onMouseUp={handleMouseUp}
                    onMouseLeave={handleMouseUp}
                    className="relative w-full aspect-video bg-[#05070B] border border-[#1E293B] rounded overflow-hidden select-none cursor-crosshair"
                  >
                    <img
                      src={selectedEvent.originalImageDataUrl}
                      alt="Fotografia original da ocorrência"
                      draggable={false}
                      className="w-full h-full object-fill"
                    />
                    {activeBox && (
                      <div
                        style={{
                          left: `${(activeBox.xCenter - activeBox.width / 2) * 100}%`,
                          top: `${(activeBox.yCenter - activeBox.height / 2) * 100}%`,
                          width: `${activeBox.width * 100}%`,
                          height: `${activeBox.height * 100}%`,
                        }}
                        className="absolute border-2 border-cyan-400 bg-cyan-400/15 pointer-events-none"
                      />
                    )}
                    {dragStart && dragCurr && (
                      <div
                        style={{
                          left: `${Math.min(dragStart.x, dragCurr.x) * 100}%`,
                          top: `${Math.min(dragStart.y, dragCurr.y) * 100}%`,
                          width: `${Math.abs(dragCurr.x - dragStart.x) * 100}%`,
                          height: `${Math.abs(dragCurr.y - dragStart.y) * 100}%`,
                        }}
                        className="absolute border-2 border-dashed border-amber-400 bg-amber-400/15 pointer-events-none"
                      />
                    )}
                  </div>
                </div>

                <div className="lg:col-span-4 space-y-1.5">
                  <div className="text-[11px] text-slate-400">Recorte Ampliado (Crop do Defeito)</div>
                  <div className="w-full aspect-square bg-[#05070B] border border-[#1E293B] rounded overflow-hidden flex items-center justify-center">
                    <img
                      src={selectedEvent.cropImageDataUrl || selectedEvent.originalImageDataUrl}
                      alt="Recorte do defeito"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
              </div>

              {/* Observação do operador */}
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">
                  Observação técnica do operador (opcional)
                </label>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Ex: Sombra da iluminação gerou falso positivo; ou defeito real na borda..."
                  className="w-full bg-[#080B10] border border-[#1E293B] rounded px-3 py-2 text-xs text-slate-200"
                />
              </div>

              {/* Botões oficiais de validação humana */}
              <div className="flex flex-wrap items-center gap-2.5 pt-1">
                <button
                  disabled={submitting}
                  onClick={() => submitDecision('confirmed')}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold whitespace-nowrap shrink-0 disabled:opacity-50"
                >
                  <Check className="w-4 h-4" />
                  SIM — Classificação Correta
                </button>

                <button
                  disabled={submitting}
                  onClick={() => setShowCorrection((v) => !v)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold whitespace-nowrap shrink-0 disabled:opacity-50"
                >
                  <X className="w-4 h-4" />
                  NÃO — Rejeitar / Corrigir Categoria
                </button>

                <button
                  disabled={submitting}
                  onClick={() => submitDecision('unsure')}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#111827] hover:bg-[#1E293B] border border-[#334155] text-slate-200 text-xs font-medium whitespace-nowrap shrink-0 disabled:opacity-50"
                >
                  <HelpCircle className="w-4 h-4 text-amber-400" />
                  NÃO SEI / PRECISA DE ANÁLISE
                </button>
              </div>

              {/* Painel de correção quando operador clica NÃO */}
              {showCorrection && (
                <div className="bg-[#080B10] border border-rose-500/40 rounded-md p-3.5 space-y-3">
                  <div className="text-xs font-semibold text-rose-300">
                    Selecione a classificação verdadeira (a previsão incorreta será preservada em REJECTED_PREDICTIONS):
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {CATEGORIES.map((cat) => (
                      <button
                        key={cat.id}
                        onClick={() => setCorrectionCategory(cat.name)}
                        className={`px-3 py-1.5 rounded text-xs font-medium border whitespace-nowrap ${
                          correctionCategory === cat.name
                            ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                            : 'bg-[#0D121B] border-[#1E293B] text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        {cat.name}
                        {!cat.isDefect ? ' (Falso Positivo)' : ''}
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center justify-between gap-3 pt-1">
                    <span className="text-[11px] text-slate-400">
                      {correctionCategory === 'Normal'
                        ? 'Imagens corrigidas para Normal serão gravadas sem caixas de defeito em LEARNING_DATABASE/NORMAL.'
                        : `A imagem será encaminhada para LEARNING_DATABASE/${LEARNING_FOLDERS[correctionCategory] || correctionCategory.toUpperCase()} com a caixa ajustada.`}
                    </span>
                    <button
                      disabled={submitting}
                      onClick={() => submitDecision('corrected')}
                      className="px-4 py-1.5 rounded bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold whitespace-nowrap shrink-0"
                    >
                      Confirmar Correção
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
