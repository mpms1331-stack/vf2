import React from 'react';
import {RefreshCw} from 'lucide-react';
import {InspectionSettings, PAUSE_CODES} from '../types';

interface SettingsWorkspaceProps {
  settings: InspectionSettings;
  availableCameras: MediaDeviceInfo[];
  onRefreshCameras: () => Promise<void>;
  onChangeSettings: (partial: Partial<InspectionSettings>) => void;
  onReconnectCamera: () => Promise<void>;
}

const RESOLUTIONS = [
  {label: '640 × 480 (VGA)', w: 640, h: 480},
  {label: '1280 × 720 (HD 720p)', w: 1280, h: 720},
  {label: '1920 × 1080 (Full HD)', w: 1920, h: 1080},
];

export const SettingsWorkspace: React.FC<SettingsWorkspaceProps> = ({
  settings,
  availableCameras,
  onRefreshCameras,
  onChangeSettings,
  onReconnectCamera,
}) => {
  return (
    <div className="flex flex-col gap-5 p-6 max-w-[1400px] mx-auto w-full">
      <div className="border-b border-slate-800 pb-4">
        <h1 className="text-xl font-semibold text-slate-100">Configurações de Inspeção</h1>
        <p className="text-xs text-slate-400 mt-1">
          Todas as alterações são salvas automaticamente e mantidas ao fechar e reabrir o sistema.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Sistema de Câmeras */}
        <section className="p-5 bg-[#0D121B] border border-slate-800 rounded-md flex flex-col gap-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-100">
              Sistema de Câmeras (USB / DroidCam / Camo)
            </h2>
            <button
              type="button"
              onClick={onRefreshCameras}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs bg-[#151D2C] hover:bg-[#1C273B] text-slate-200 border border-slate-700 rounded"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Detectar câmeras
            </button>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Dispositivo de vídeo</label>
              <select
                value={settings.cameraDeviceId}
                onChange={(e) => onChangeSettings({cameraDeviceId: e.target.value})}
                className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 text-slate-100"
              >
                <option value="">Padrão do sistema (automático)</option>
                {availableCameras.map((dev, idx) => (
                  <option key={dev.deviceId || idx} value={dev.deviceId}>
                    {dev.label || `Câmera de vídeo #${idx + 1}`}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-slate-400 mb-1">Resolução alvo</label>
                <select
                  value={`${settings.cameraWidth}x${settings.cameraHeight}`}
                  onChange={(e) => {
                    const [w, h] = e.target.value.split('x').map(Number);
                    onChangeSettings({cameraWidth: w, cameraHeight: h});
                  }}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 text-slate-100"
                >
                  {RESOLUTIONS.map((r) => (
                    <option key={r.label} value={`${r.w}x${r.h}`}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-slate-400 mb-1">Taxa de quadros (FPS)</label>
                <select
                  value={settings.cameraFps}
                  onChange={(e) => onChangeSettings({cameraFps: Number(e.target.value)})}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 text-slate-100 font-mono"
                >
                  {[15, 24, 30, 60].map((fps) => (
                    <option key={fps} value={fps}>
                      {fps} FPS
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <button
              type="button"
              onClick={onReconnectCamera}
              className="px-4 py-2 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors"
            >
              Aplicar e reconectar câmera
            </button>
          </div>
        </section>

        {/* Parâmetros de Inspeção e ROI */}
        <section className="p-5 bg-[#0D121B] border border-slate-800 rounded-md flex flex-col gap-4">
          <h2 className="text-sm font-semibold text-slate-100">
            Parâmetros de Detecção e Região de Interesse (ROI)
          </h2>

          <div className="space-y-4 text-xs">
            <div>
              <div className="flex justify-between mb-1">
                <label className="text-slate-400">Confiança mínima para detecção</label>
                <span className="font-mono tabular-nums text-cyan-300">
                  {(settings.confidenceThreshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.95}
                step={0.05}
                value={settings.confidenceThreshold}
                onChange={(e) =>
                  onChangeSettings({confidenceThreshold: Number(e.target.value)})
                }
                className="w-full accent-cyan-400"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-slate-400 mb-1">
                  Detecções consecutivas p/ confirmar
                </label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={settings.consecutiveFrames}
                  onChange={(e) =>
                    onChangeSettings({
                      consecutiveFrames: Math.max(1, Number(e.target.value)),
                    })
                  }
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 font-mono text-slate-100"
                />
              </div>

              <div>
                <label className="block text-slate-400 mb-1">
                  Cooldown anti-repetição (segundos)
                </label>
                <input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  value={settings.dedupCooldownSec}
                  onChange={(e) =>
                    onChangeSettings({
                      dedupCooldownSec: Math.max(0.5, Number(e.target.value)),
                    })
                  }
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 font-mono text-slate-100"
                />
              </div>
            </div>

            <label className="flex items-center gap-2.5 text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={settings.roiEnabled}
                onChange={(e) => onChangeSettings({roiEnabled: e.target.checked})}
                className="accent-cyan-400 w-4 h-4"
              />
              Limitar inferência à Região de Interesse (ROI)
            </label>

            <div className="grid grid-cols-4 gap-2">
              {[
                {label: 'X inicial', key: 'roiX' as const, min: 0, max: 0.9},
                {label: 'Y inicial', key: 'roiY' as const, min: 0, max: 0.9},
                {label: 'Largura', key: 'roiW' as const, min: 0.1, max: 1},
                {label: 'Altura', key: 'roiH' as const, min: 0.1, max: 1},
              ].map((item) => (
                <div key={item.key}>
                  <label className="block text-[11px] text-slate-400 mb-1">{item.label}</label>
                  <input
                    type="number"
                    min={item.min}
                    max={item.max}
                    step={0.05}
                    value={settings[item.key]}
                    onChange={(e) =>
                      onChangeSettings({[item.key]: Number(e.target.value)})
                    }
                    className="w-full bg-[#080B10] border border-slate-700 rounded px-2 py-1.5 font-mono text-slate-100"
                  />
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Neural Observer, Human Feedback & Active Learning (v0.2.0) */}
        <section className="lg:col-span-2 p-5 bg-[#0D121B] border border-slate-800 rounded-md space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Neural Observer, Validação Humana & Active Learning (v0.2.0)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Controle como as ocorrências são validadas durante a inspeção e configure o custo computacional do Neural Observer.
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Modo de validação durante inspeção</label>
              <select
                value={settings.validationMode}
                onChange={(e) =>
                  onChangeSettings({
                    validationMode: e.target.value as 'notification' | 'queue',
                  })
                }
                className="w-full bg-[#080B10] border border-slate-700 rounded px-3 py-2 text-slate-100"
              >
                <option value="notification">Notificação não-bloqueante + Fila</option>
                <option value="queue">Somente fila na Central de Validação</option>
              </select>
            </div>

            <div className="space-y-2">
              <label className="flex items-center gap-2 text-slate-200 cursor-pointer pt-1">
                <input
                  type="checkbox"
                  checked={settings.observerEnabled}
                  onChange={(e) => onChangeSettings({observerEnabled: e.target.checked})}
                  className="accent-cyan-400 w-4 h-4"
                />
                Ativar Neural Observer durante inspeção
              </label>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">Amostrar 1 a cada N quadros:</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={settings.observerSampleEveryN}
                  onChange={(e) =>
                    onChangeSettings({
                      observerSampleEveryN: Math.max(1, Math.min(30, Number(e.target.value) || 4)),
                    })
                  }
                  className="w-16 bg-[#080B10] border border-slate-700 rounded px-2 py-1 font-mono text-slate-100"
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between mb-1">
                <label className="text-slate-400">Auditoria de alta confiança</label>
                <span className="font-mono tabular-nums text-cyan-300">
                  {(settings.highConfAuditRate * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={0.5}
                step={0.05}
                value={settings.highConfAuditRate}
                onChange={(e) =>
                  onChangeSettings({highConfAuditRate: Number(e.target.value)})
                }
                className="w-full accent-cyan-400"
              />
              <p className="text-[11px] text-slate-500 mt-1">
                Probabilidade de priorizar uma detecção de alta confiança (&ge;85%) para auditoria de erros silenciosos.
              </p>
            </div>
          </div>
        </section>

        {/* Tabela de códigos de pausa e prontidão CLP */}
        <section className="lg:col-span-2 p-5 bg-[#0D121B] border border-slate-800 rounded-md grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Tabela Oficial de Códigos de Pausa
            </h2>
            <p className="text-xs text-slate-400 mt-1 mb-3">
              Mapeamento padrão emitido na confirmação de cada categoria de defeito.
            </p>
            <div className="divide-y divide-slate-800/80 border border-slate-800 rounded text-xs">
              {Object.entries(PAUSE_CODES).map(([code, desc]) => (
                <div key={code} className="flex items-center justify-between px-3.5 py-2">
                  <span className="font-mono font-semibold text-cyan-300">{code}</span>
                  <span className="text-slate-300">{desc}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-3">
            <h2 className="text-sm font-semibold text-slate-100">
              Arquitetura de Integração Industrial (CLP)
            </h2>
            <p className="text-xs text-slate-400 leading-relaxed">
              Na versão <strong>0.2.0</strong>, o sinal de pausa atua em modo simulado por software
              sem acionar motores ou relés elétricos. O módulo{' '}
              <code className="font-mono text-slate-200">core/pause_system.py</code> expõe a classe
              abstrata <code className="font-mono text-slate-200">PLCInterface</code> para futura
              conexão via Modbus TCP, OPC-UA ou Siemens S7.
            </p>
            <div className="grid grid-cols-3 gap-3 text-xs pt-2">
              <div>
                <label className="block text-slate-400 mb-1">Modo atual</label>
                <select
                  value={settings.plcProtocol}
                  onChange={(e) => onChangeSettings({plcProtocol: e.target.value})}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-2.5 py-2 text-slate-100"
                >
                  <option value="SIMULATED">SIMULADO (v0.2.0)</option>
                  <option value="MODBUS_TCP">Modbus TCP (Futuro)</option>
                  <option value="OPC_UA">OPC-UA (Futuro)</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-400 mb-1">IP do CLP (reserva)</label>
                <input
                  type="text"
                  value={settings.plcHost}
                  onChange={(e) => onChangeSettings({plcHost: e.target.value})}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="block text-slate-400 mb-1">Porta TCP</label>
                <input
                  type="number"
                  value={settings.plcPort}
                  onChange={(e) => onChangeSettings({plcPort: Number(e.target.value)})}
                  className="w-full bg-[#080B10] border border-slate-700 rounded px-2.5 py-2 font-mono text-slate-100"
                />
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
