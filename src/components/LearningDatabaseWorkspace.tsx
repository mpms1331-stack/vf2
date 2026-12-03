import React, {useMemo, useState} from 'react';
import {Database, Folder, Play} from 'lucide-react';
import {
  CATEGORIES,
  LEARNING_FOLDERS,
  LearningSample,
  LearningStatistics,
} from '../types';

interface Props {
  samples: LearningSample[];
  stats: LearningStatistics;
  onOpenTraining: () => void;
}

export const LearningDatabaseWorkspace: React.FC<Props> = ({
  samples,
  stats,
  onOpenTraining,
}) => {
  const [categoryFilter, setCategoryFilter] = useState<string>('Todas');

  const filteredSamples = useMemo(() => {
    if (categoryFilter === 'Todas') return samples;
    return samples.filter((s) => s.validatedCategory === categoryFilter);
  }, [samples, categoryFilter]);

  const folderOrder = [
    'NORMAL',
    'MANCHA',
    'RASGO',
    'FURO',
    'RISCO',
    'DEFORMACAO',
    'OUTROS',
    'PENDING_REVIEW',
    'REJECTED_PREDICTIONS',
  ];

  // Gráfico SVG da evolução real da taxa de acerto acumulada
  const timelinePath = useMemo(() => {
    const pts = stats.accuracyTimeline;
    if (pts.length === 0) return '';
    const w = 520;
    const h = 130;
    const padL = 36;
    const padR = 12;
    const padT = 14;
    const padB = 20;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    return pts
      .map((p, i) => {
        const x = padL + (pts.length === 1 ? pw / 2 : (i / (pts.length - 1)) * pw);
        const y = padT + (1 - p.cumulativeHitRate) * ph;
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
  }, [stats.accuracyTimeline]);

  return (
    <div className="p-5 space-y-4">
      {/* Cabeçalho */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E293B] pb-4">
        <div>
          <h1 className="text-lg font-semibold text-slate-100 tracking-tight flex items-center gap-2">
            <Database className="w-5 h-5 text-cyan-400" />
            Base de Aprendizagem Contínua (LEARNING_DATABASE)
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Somente amostras validadas ou corrigidas pelo operador entram no treinamento de novas gerações. Previsões pendentes permanecem isoladas.
          </p>
        </div>

        <button
          onClick={onOpenTraining}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold whitespace-nowrap shrink-0"
        >
          <Play className="w-3.5 h-3.5" />
          Treinar Nova Geração com Base Validada
        </button>
      </div>

      {/* Estatísticas reais */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          {label: 'Total Validadas', value: String(stats.totalValidated), cls: 'text-slate-100'},
          {label: 'Acertos da IA', value: String(stats.aiHits), cls: 'text-emerald-400'},
          {label: 'Falsos Positivos', value: String(stats.falsePositives), cls: 'text-rose-400'},
          {label: 'Correções de Classe', value: String(stats.correctionsToOtherClass), cls: 'text-amber-400'},
          {label: 'Taxa de Acerto Real', value: `${(stats.hitRate * 100).toFixed(1)}%`, cls: 'text-cyan-400'},
          {label: 'Pendentes Revisão', value: String(stats.pendingReview), cls: 'text-amber-300'},
        ].map((k) => (
          <div key={k.label} className="bg-[#0D121B] border border-[#1E293B] rounded-md px-3.5 py-2.5">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">{k.label}</div>
            <div className={`text-lg font-mono font-semibold tabular-nums mt-0.5 ${k.cls}`}>
              {k.value}
            </div>
          </div>
        ))}
      </div>

      {/* Estrutura de Pastas LEARNING_DATABASE/ */}
      <div className="bg-[#0D121B] border border-[#1E293B] rounded-md p-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
          Estrutura Automática LEARNING_DATABASE/
        </h2>
        <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-9 gap-2">
          {folderOrder.map((folder) => {
            const count = stats.folderCounts[folder] || 0;
            const isSpecial = folder === 'PENDING_REVIEW' || folder === 'REJECTED_PREDICTIONS';
            return (
              <div
                key={folder}
                className={`border rounded-md p-2.5 ${
                  isSpecial
                    ? 'bg-[#111827] border-amber-500/30'
                    : 'bg-[#080B10] border-[#1E293B]'
                }`}
              >
                <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-300 truncate">
                  <Folder className={`w-3.5 h-3.5 shrink-0 ${isSpecial ? 'text-amber-400' : 'text-cyan-400'}`} />
                  <span className="truncate">{folder}</span>
                </div>
                <div className="text-base font-mono font-semibold tabular-nums text-slate-100 mt-1">
                  {count}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Evolução da Taxa de Acerto + Categorias mais difíceis */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 bg-[#0D121B] border border-[#1E293B] rounded-md p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-2">
            Evolução da Taxa de Acerto Acumulada (Validações Reais)
          </h3>
          {stats.accuracyTimeline.length === 0 ? (
            <div className="h-32 flex items-center justify-center text-xs text-slate-500 border border-[#1E293B] rounded bg-[#06090F]">
              Valide ocorrências na Central de Validação para gerar a curva real de desempenho.
            </div>
          ) : (
            <svg viewBox="0 0 520 130" className="w-full h-36 bg-[#06090F] border border-[#1E293B] rounded">
              {[0, 0.5, 1].map((t) => {
                const y = 14 + t * 96;
                return (
                  <g key={t}>
                    <line x1={36} y1={y} x2={508} y2={y} stroke="#1E293B" strokeWidth="1" />
                    <text x={30} y={y + 3} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="monospace">
                      {((1 - t) * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}
              <path d={timelinePath} fill="none" stroke="#10B981" strokeWidth="2" />
            </svg>
          )}
        </div>

        <div className="lg:col-span-5 bg-[#0D121B] border border-[#1E293B] rounded-md p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-2">
            Categorias com Maior Índice de Correção
          </h3>
          {stats.hardestCategories.length === 0 ? (
            <div className="h-32 flex items-center justify-center text-xs text-slate-500 border border-[#1E293B] rounded bg-[#06090F]">
              Sem estatísticas de erro por categoria ainda.
            </div>
          ) : (
            <div className="space-y-2">
              {stats.hardestCategories.slice(0, 5).map((item) => (
                <div key={item.category} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-200">{item.category}</span>
                    <span className="font-mono tabular-nums text-rose-400">
                      {(item.errorRate * 100).toFixed(0)}% erro ({item.errors}/{item.total})
                    </span>
                  </div>
                  <div className="h-1.5 bg-[#111827] rounded overflow-hidden">
                    <div
                      className="h-full bg-rose-500"
                      style={{width: `${Math.min(100, item.errorRate * 100)}%`}}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Tabela de amostras validadas */}
      <div className="bg-[#0D121B] border border-[#1E293B] rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Registro de Amostras Validadas ({filteredSamples.length})
          </h3>
          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-400">Filtrar categoria final:</span>
            <select
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="bg-[#080B10] border border-[#1E293B] rounded px-2 py-1 text-slate-200"
            >
              <option value="Todas">Todas</option>
              {CATEGORIES.map((c) => (
                <option key={c.id} value={c.name}>
                  {c.name} ({LEARNING_FOLDERS[c.name]})
                </option>
              ))}
            </select>
          </div>
        </div>

        {filteredSamples.length === 0 ? (
          <div className="text-xs text-slate-500 py-8 text-center border border-[#1E293B] rounded">
            Nenhuma amostra validada registrada para o filtro atual.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[#1E293B] text-slate-400">
                  <th className="py-2 pr-3 font-medium">Amostra</th>
                  <th className="py-2 pr-3 font-medium">Pasta</th>
                  <th className="py-2 pr-3 font-medium">Previsto IA</th>
                  <th className="py-2 pr-3 font-medium">Validado (Verdade)</th>
                  <th className="py-2 pr-3 font-medium">Confiança</th>
                  <th className="py-2 pr-3 font-medium">Resultado</th>
                  <th className="py-2 pr-3 font-medium">Modelo</th>
                  <th className="py-2 font-medium">Data</th>
                </tr>
              </thead>
              <tbody>
                {filteredSamples.map((s) => (
                  <tr key={s.id} className="border-b border-[#1E293B]/60 hover:bg-[#111827]">
                    <td className="py-2 pr-3">
                      <img
                        src={s.cropImageDataUrl || s.originalImageDataUrl}
                        alt={s.validatedCategory}
                        className="w-10 h-10 object-cover rounded border border-[#1E293B]"
                      />
                    </td>
                    <td className="py-2 pr-3 font-mono text-cyan-300">{s.learningFolder}</td>
                    <td className="py-2 pr-3 text-slate-300">{s.predictedCategory}</td>
                    <td className="py-2 pr-3 font-semibold text-slate-100">{s.validatedCategory}</td>
                    <td className="py-2 pr-3 font-mono tabular-nums text-slate-300">
                      {(s.originalConfidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pr-3 font-mono">
                      <span
                        className={
                          s.validationResult === 'approved'
                            ? 'text-emerald-400'
                            : s.validationResult === 'rejected'
                              ? 'text-rose-400'
                              : 'text-amber-400'
                        }
                      >
                        {s.validationResult.toUpperCase()}
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-400">{s.modelVersion}</td>
                    <td className="py-2 font-mono text-slate-400">
                      {new Date(s.createdAt).toLocaleString('pt-BR')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
