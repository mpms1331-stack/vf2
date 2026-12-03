import React, {useMemo, useState} from 'react';
import {Download, FileSpreadsheet} from 'lucide-react';
import {CATEGORIES, CATEGORY_BY_NAME, OccurrenceRecord, PAUSE_CODES} from '../types';

interface HistoryWorkspaceProps {
  occurrences: OccurrenceRecord[];
  onOpenOccurrenceDetails: (occurrenceId: string) => void;
}

export const HistoryWorkspace: React.FC<HistoryWorkspaceProps> = ({
  occurrences,
  onOpenOccurrenceDetails,
}) => {
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('Todas');
  const [codeFilter, setCodeFilter] = useState('Todos');
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    return occurrences.filter((rec) => {
      const datePart = rec.timestamp.slice(0, 10);
      if (dateFrom && datePart < dateFrom) return false;
      if (dateTo && datePart > dateTo) return false;
      if (categoryFilter !== 'Todas' && rec.categoryName !== categoryFilter) return false;
      if (codeFilter !== 'Todos' && rec.pauseCode !== codeFilter) return false;
      return true;
    });
  }, [occurrences, dateFrom, dateTo, categoryFilter, codeFilter]);

  const selected = useMemo(
    () => filtered.find((r) => r.id === selectedId) || filtered[0] || null,
    [filtered, selectedId],
  );

  const handleExportCsv = () => {
    const header = [
      'ID',
      'Data_Horario',
      'Codigo_Pausa',
      'Descricao_Pausa',
      'Categoria',
      'Confianca',
      'Modelo',
      'Sinal_Simulado',
    ];
    const rows = filtered.map((r) => [
      r.id,
      r.timestamp,
      r.pauseCode,
      `"${r.pauseDescription}"`,
      r.categoryName,
      r.confidence.toFixed(4),
      r.modelName,
      r.pauseSimulated ? 'SIM' : 'NAO',
    ]);
    const csvContent =
      '\uFEFF' + [header.join(';'), ...rows.map((row) => row.join(';'))].join('\n');
    const blob = new Blob([csvContent], {type: 'text/csv;charset=utf-8;'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `historico_vision_fabric_ai_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-5 p-6 max-w-[1600px] mx-auto w-full">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">
            Histórico de Ocorrências e Códigos de Pausa
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Registros persistidos localmente com filtros por período, categoria e código de evento.
          </p>
        </div>

        <button
          type="button"
          onClick={handleExportCsv}
          disabled={filtered.length === 0}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors disabled:opacity-40 whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5" />
          Exportar CSV ({filtered.length})
        </button>
      </div>

      {/* Filtros */}
      <div className="flex flex-wrap items-center gap-3 p-4 bg-[#0D121B] border border-slate-800 rounded-md text-xs">
        <div className="flex items-center gap-2">
          <label className="text-slate-400">De:</label>
          <input
            type="date"
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-slate-100 font-mono"
          />
        </div>
        <div className="flex items-center gap-2">
          <label className="text-slate-400">Até:</label>
          <input
            type="date"
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-slate-100 font-mono"
          />
        </div>
        <div className="flex items-center gap-2">
          <label className="text-slate-400">Categoria:</label>
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-slate-100"
          >
            <option value="Todas">Todas</option>
            {CATEGORIES.filter((c) => c.isDefect).map((c) => (
              <option key={c.id} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-slate-400">Código:</label>
          <select
            value={codeFilter}
            onChange={(e) => setCodeFilter(e.target.value)}
            className="bg-[#080B10] border border-slate-700 rounded px-2.5 py-1.5 text-slate-100 font-mono"
          >
            <option value="Todos">Todos</option>
            {Object.entries(PAUSE_CODES).map(([code, desc]) => (
              <option key={code} value={code}>
                {code} — {desc}
              </option>
            ))}
          </select>
        </div>
        {(dateFrom || dateTo || categoryFilter !== 'Todas' || codeFilter !== 'Todos') && (
          <button
            type="button"
            onClick={() => {
              setDateFrom('');
              setDateTo('');
              setCategoryFilter('Todas');
              setCodeFilter('Todos');
            }}
            className="text-cyan-400 hover:text-cyan-300 ml-auto"
          >
            Limpar filtros
          </button>
        )}
      </div>

      {/* Tabela + Prévia da evidência */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8 bg-[#0D121B] border border-slate-800 rounded-md overflow-hidden">
          {filtered.length === 0 ? (
            <div className="py-20 text-center text-xs text-slate-500 flex flex-col items-center gap-2">
              <FileSpreadsheet className="w-8 h-8 text-slate-700" />
              <p>Nenhuma ocorrência encontrada para os filtros aplicados.</p>
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[540px] overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#111827] text-slate-400 sticky top-0">
                  <tr>
                    <th className="py-3 px-4 font-medium">Data e Horário</th>
                    <th className="py-3 px-3 font-medium">Código</th>
                    <th className="py-3 px-3 font-medium">Categoria</th>
                    <th className="py-3 px-3 font-medium">Descrição</th>
                    <th className="py-3 px-3 font-medium text-right">Confiança</th>
                    <th className="py-3 px-4 font-medium">Modelo</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filtered.map((rec) => {
                    const cat = CATEGORY_BY_NAME[rec.categoryName];
                    const isSelected = selected?.id === rec.id;
                    return (
                      <tr
                        key={rec.id}
                        onClick={() => setSelectedId(rec.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-cyan-950/35' : 'hover:bg-slate-900/50'
                        }`}
                      >
                        <td className="py-3 px-4 font-mono tabular-nums text-slate-300 whitespace-nowrap">
                          {rec.timestamp}
                        </td>
                        <td className="py-3 px-3 font-mono font-semibold text-red-400">
                          {rec.pauseCode}
                        </td>
                        <td
                          className="py-3 px-3 font-semibold"
                          style={{color: cat?.hexColor || '#FB923C'}}
                        >
                          {rec.categoryName}
                        </td>
                        <td className="py-3 px-3 text-slate-300">{rec.pauseDescription}</td>
                        <td className="py-3 px-3 font-mono tabular-nums text-right text-slate-200">
                          {(rec.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-4 font-mono text-slate-400 truncate max-w-[160px]">
                          {rec.modelName}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="lg:col-span-4 bg-[#0D121B] border border-slate-800 rounded-md p-4 flex flex-col gap-3">
          <h2 className="text-sm font-semibold text-slate-100">Evidência da Ocorrência</h2>
          {selected ? (
            <>
              <div className="aspect-video bg-[#040609] border border-slate-800 rounded overflow-hidden flex items-center justify-center">
                {selected.imageDataUrl ? (
                  <img
                    src={selected.imageDataUrl}
                    alt={`Ocorrência ${selected.pauseCode}`}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <span className="text-xs text-slate-500">Sem captura associada</span>
                )}
              </div>
              <dl className="grid grid-cols-2 gap-y-2 text-xs pt-2 border-t border-slate-800">
                <dt className="text-slate-400">Código de pausa</dt>
                <dd className="font-mono text-right text-red-400 font-semibold">
                  {selected.pauseCode}
                </dd>
                <dt className="text-slate-400">Categoria</dt>
                <dd className="text-right text-slate-200 font-medium">{selected.categoryName}</dd>
                <dt className="text-slate-400">Confiança</dt>
                <dd className="font-mono tabular-nums text-right text-cyan-300">
                  {(selected.confidence * 100).toFixed(1)}%
                </dd>
                <dt className="text-slate-400">Data e hora</dt>
                <dd className="font-mono tabular-nums text-right text-slate-300">
                  {selected.timestamp}
                </dd>
                <dt className="text-slate-400">Sinal de pausa</dt>
                <dd className="text-right text-slate-300">
                  {selected.pauseSimulated ? 'Simulado (v0.2.0)' : 'CLP'}
                </dd>
              </dl>
              <button
                type="button"
                onClick={() => onOpenOccurrenceDetails(selected.id)}
                className="w-full mt-2 py-2 px-3 text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white rounded transition-colors"
              >
                Abrir na Central de Validação
              </button>
            </>
          ) : (
            <p className="py-12 text-center text-xs text-slate-500">
              Selecione uma ocorrência na tabela para inspecionar a imagem registrada.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
