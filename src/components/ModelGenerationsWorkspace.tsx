import React, {useMemo, useState} from 'react';
import {AlertTriangle, ArrowUpRight, GitBranch, RotateCcw} from 'lucide-react';
import {
  compareModelGenerations,
  evaluateGenerationRegression,
} from '../engine/activeLearning';
import {GenerationStatus, ModelGeneration} from '../types';

interface Props {
  generations: ModelGeneration[];
  onPromoteGeneration: (generationId: string, forceOverride?: boolean) => Promise<void>;
  onRollbackGeneration: (generationId: string) => Promise<void>;
}

export const ModelGenerationsWorkspace: React.FC<Props> = ({
  generations,
  onPromoteGeneration,
  onRollbackGeneration,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [compareA, setCompareA] = useState<string>('');
  const [compareB, setCompareB] = useState<string>('');
  const [feedbackMsg, setFeedbackMsg] = useState<{type: 'ok' | 'warn'; text: string} | null>(null);

  const productionGen = useMemo(
    () => generations.find((g) => g.status === 'production') || null,
    [generations],
  );

  const selectedGen = useMemo(() => {
    if (selectedId) {
      return generations.find((g) => g.id === selectedId) || generations[0] || null;
    }
    return generations[0] || null;
  }, [selectedId, generations]);

  const effectiveA = useMemo(
    () => generations.find((g) => g.id === compareA) || productionGen || generations[1] || generations[0] || null,
    [compareA, generations, productionGen],
  );
  const effectiveB = useMemo(
    () => generations.find((g) => g.id === compareB) || generations[0] || null,
    [compareB, generations],
  );

  const comparison = useMemo(() => {
    if (!effectiveA || !effectiveB) return null;
    return compareModelGenerations(effectiveA, effectiveB);
  }, [effectiveA, effectiveB]);

  const selectedRegReport = useMemo(() => {
    if (!selectedGen) return null;
    return evaluateGenerationRegression(selectedGen, productionGen);
  }, [selectedGen, productionGen]);

  const statusMeta = (st: GenerationStatus) => {
    switch (st) {
      case 'production':
        return {text: 'PRODUÇÃO (ATIVA)', cls: 'text-emerald-400 font-semibold'};
      case 'evaluated':
        return {text: 'Avaliada (Pronta p/ aprovação)', cls: 'text-cyan-400'};
      case 'regression_blocked':
        return {text: 'REGRESSÃO DETECTADA', cls: 'text-rose-400 font-semibold'};
      case 'archived':
        return {text: 'Arquivada (Reversível)', cls: 'text-slate-400'};
      default:
        return {text: 'Candidata', cls: 'text-amber-400'};
    }
  };

  const handlePromote = async (forceOverride = false) => {
    if (!selectedGen) return;
    if (selectedGen.status === 'production') {
      setFeedbackMsg({type: 'ok', text: `${selectedGen.generationName} já está ativa em produção.`});
      return;
    }
    if (selectedRegReport?.hasRegression && !forceOverride) {
      setFeedbackMsg({
        type: 'warn',
        text: `Promoção protegida contra regressão: ${selectedRegReport.regressions.join(' · ')}`,
      });
      return;
    }
    await onPromoteGeneration(selectedGen.id, forceOverride);
    setFeedbackMsg({
      type: 'ok',
      text: `${selectedGen.generationName} promovida manualmente para operação em produção.`,
    });
  };

  const handleRollback = async () => {
    if (!selectedGen) return;
    await onRollbackGeneration(selectedGen.id);
    setFeedbackMsg({
      type: 'ok',
      text: `Rollback concluído: ${selectedGen.generationName} restaurada em produção.`,
    });
  };

  const fmtDelta = (val: number, isPercent = true) => {
    const sign = val > 0 ? '+' : '';
    const txt = isPercent ? `${sign}${(val * 100).toFixed(1)} pp` : `${sign}${val}`;
    const cls =
      (isPercent ? val > 0.001 : val < 0)
        ? 'text-emerald-400'
        : (isPercent ? val < -0.001 : val > 0)
          ? 'text-rose-400'
          : 'text-slate-400';
    return <span className={`font-mono tabular-nums ${cls}`}>{txt}</span>;
  };

  return (
    <div className="p-5 space-y-4">
      {/* Cabeçalho */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E293B] pb-4">
        <div>
          <h1 className="text-lg font-semibold text-slate-100 tracking-tight flex items-center gap-2">
            <GitBranch className="w-5 h-5 text-cyan-400" />
            Gerenciador de Gerações de Modelos (MODEL GENERATIONS)
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Regra MLOps v0.2.0: nenhuma nova geração substitui automaticamente o modelo em operação. Compare em teste independente antes de promover ou reverter.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            disabled={!selectedGen || selectedGen.status === 'production'}
            onClick={() => handlePromote(false)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold whitespace-nowrap shrink-0 disabled:opacity-40"
          >
            <ArrowUpRight className="w-4 h-4" />
            Aprovar e Promover para Produção
          </button>

          <button
            disabled={!selectedGen || selectedGen.status === 'production'}
            onClick={handleRollback}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#111827] hover:bg-[#1E293B] border border-[#334155] text-slate-200 text-xs font-medium whitespace-nowrap shrink-0 disabled:opacity-40"
          >
            <RotateCcw className="w-3.5 h-3.5 text-amber-400" />
            Reverter (Rollback)
          </button>
        </div>
      </div>

      {feedbackMsg && (
        <div
          className={`px-3.5 py-2.5 rounded-md border text-xs flex items-center justify-between ${
            feedbackMsg.type === 'warn'
              ? 'bg-rose-950/40 border-rose-500/50 text-rose-200'
              : 'bg-emerald-950/40 border-emerald-500/50 text-emerald-200'
          }`}
        >
          <span>{feedbackMsg.text}</span>
          <button onClick={() => setFeedbackMsg(null)} className="text-slate-400 hover:text-white ml-4">
            Fechar
          </button>
        </div>
      )}

      {/* Tabela de Gerações */}
      <div className="bg-[#0D121B] border border-[#1E293B] rounded-md p-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
          Gerações Treinadas Localmente ({generations.length})
        </h2>
        {generations.length === 0 ? (
          <div className="text-xs text-slate-500 py-8 text-center border border-[#1E293B] rounded">
            Nenhuma geração criada ainda. Treine um modelo no Laboratório de IA para criar VISION AI GEN 001.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[#1E293B] text-slate-400">
                  <th className="py-2 pr-3 font-medium">Geração</th>
                  <th className="py-2 pr-3 font-medium">Origem</th>
                  <th className="py-2 pr-3 font-medium">Data</th>
                  <th className="py-2 pr-3 font-medium">Imagens</th>
                  <th className="py-2 pr-3 font-medium">Épocas</th>
                  <th className="py-2 pr-3 font-medium">Precision (Teste)</th>
                  <th className="py-2 pr-3 font-medium">Recall (Teste)</th>
                  <th className="py-2 pr-3 font-medium">mAP50 (Teste)</th>
                  <th className="py-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {generations.map((g) => {
                  const st = statusMeta(g.status);
                  const active = selectedGen?.id === g.id;
                  return (
                    <tr
                      key={g.id}
                      onClick={() => setSelectedId(g.id)}
                      className={`border-b border-[#1E293B]/60 cursor-pointer ${
                        active ? 'bg-cyan-500/10' : 'hover:bg-[#111827]'
                      }`}
                    >
                      <td className="py-2.5 pr-3 font-mono font-semibold text-slate-100">
                        {g.generationName}
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">{g.parentModel}</td>
                      <td className="py-2.5 pr-3 font-mono text-slate-400">
                        {new Date(g.trainingDate).toLocaleString('pt-BR')}
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-slate-200">{g.totalImages}</td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-slate-200">{g.epochs}</td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-cyan-300">
                        {(g.testMetrics.precision * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-cyan-300">
                        {(g.testMetrics.recall * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-emerald-400">
                        {(g.testMetrics.map50 * 100).toFixed(1)}%
                      </td>
                      <td className={`py-2.5 font-mono ${st.cls}`}>{st.text}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Diagnóstico de Proteção contra Regressão da Geração Selecionada */}
      {selectedGen && selectedRegReport && (
        <div className="bg-[#0D121B] border border-[#1E293B] rounded-md p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200 flex items-center gap-2">
              {selectedRegReport.hasRegression && <AlertTriangle className="w-4 h-4 text-rose-400" />}
              Avaliação Independente e Proteção contra Regressão — {selectedGen.generationName}
            </h3>
            <span className="text-xs font-mono text-slate-400">
              Distribuição: {Object.entries(selectedGen.classDistribution).map(([k, v]) => `${k}: ${v}`).join(' · ')}
            </span>
          </div>
          <p className={`text-xs ${selectedRegReport.hasRegression ? 'text-rose-300' : 'text-emerald-300'}`}>
            {selectedRegReport.verdict}
          </p>
          {selectedRegReport.regressions.length > 0 && (
            <ul className="text-xs font-mono text-rose-400 space-y-0.5">
              {selectedRegReport.regressions.map((r, i) => (
                <li key={i}>• {r}</li>
              ))}
            </ul>
          )}
          {selectedRegReport.improvements.length > 0 && (
            <ul className="text-xs font-mono text-emerald-400 space-y-0.5">
              {selectedRegReport.improvements.map((imp, i) => (
                <li key={i}>• {imp}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Comparador Lado a Lado entre Duas Gerações */}
      {generations.length > 0 && effectiveA && effectiveB && comparison && (
        <div className="bg-[#0D121B] border border-[#1E293B] rounded-md p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Comparação Lado a Lado entre Gerações (Conjunto de Teste Independente)
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-slate-400">Geração A:</span>
              <select
                value={effectiveA.id}
                onChange={(e) => setCompareA(e.target.value)}
                className="bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200 font-mono"
              >
                {generations.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.generationName}
                  </option>
                ))}
              </select>
              <span className="text-slate-400">vs Geração B:</span>
              <select
                value={effectiveB.id}
                onChange={(e) => setCompareB(e.target.value)}
                className="bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200 font-mono"
              >
                {generations.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.generationName}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5">
            {[
              {
                label: 'Precision',
                a: `${(effectiveA.testMetrics.precision * 100).toFixed(1)}%`,
                b: `${(effectiveB.testMetrics.precision * 100).toFixed(1)}%`,
                delta: fmtDelta(comparison.deltas.precision, true),
              },
              {
                label: 'Recall',
                a: `${(effectiveA.testMetrics.recall * 100).toFixed(1)}%`,
                b: `${(effectiveB.testMetrics.recall * 100).toFixed(1)}%`,
                delta: fmtDelta(comparison.deltas.recall, true),
              },
              {
                label: 'mAP50',
                a: `${(effectiveA.testMetrics.map50 * 100).toFixed(1)}%`,
                b: `${(effectiveB.testMetrics.map50 * 100).toFixed(1)}%`,
                delta: fmtDelta(comparison.deltas.map50, true),
              },
              {
                label: 'Acurácia Teste',
                a: `${(effectiveA.testMetrics.accuracy * 100).toFixed(1)}%`,
                b: `${(effectiveB.testMetrics.accuracy * 100).toFixed(1)}%`,
                delta: fmtDelta(comparison.deltas.accuracy, true),
              },
              {
                label: 'Falsos Positivos',
                a: String(effectiveA.testMetrics.falsePositives),
                b: String(effectiveB.testMetrics.falsePositives),
                delta: fmtDelta(comparison.deltas.falsePositives, false),
              },
              {
                label: 'Falsos Negativos',
                a: String(effectiveA.testMetrics.falseNegatives),
                b: String(effectiveB.testMetrics.falseNegatives),
                delta: fmtDelta(comparison.deltas.falseNegatives, false),
              },
            ].map((m) => (
              <div key={m.label} className="bg-[#080B10] border border-[#1E293B] rounded p-2.5 text-xs">
                <div className="text-[10px] uppercase text-slate-500">{m.label}</div>
                <div className="font-mono text-slate-300 mt-1 tabular-nums">
                  {m.a} → <span className="text-slate-100 font-semibold">{m.b}</span>
                </div>
                <div className="mt-0.5 text-[11px]">{m.delta}</div>
              </div>
            ))}
          </div>

          {comparison.perClass.length > 0 && (
            <div className="border-t border-[#1E293B] pt-3">
              <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-2">
                Desempenho por Categoria (F1 / AP em Teste)
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
                {comparison.perClass.map((row) => (
                  <div key={row.category} className="bg-[#080B10] border border-[#1E293B] rounded px-2.5 py-2 text-xs">
                    <div className="text-slate-300 truncate">{row.category}</div>
                    <div className="font-mono tabular-nums text-slate-100 mt-0.5">
                      {(row.scoreA * 100).toFixed(0)}% → {(row.scoreB * 100).toFixed(0)}%
                    </div>
                    <div className="text-[11px]">{fmtDelta(row.delta, true)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
