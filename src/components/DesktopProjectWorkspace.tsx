import React, {useEffect, useState} from 'react';
import {Download, FileCode2, FolderTree, Smartphone, Terminal} from 'lucide-react';

interface DesktopFileEntry {
  path: string;
  size: number;
  lines: number;
  category: string;
}

export const DesktopProjectWorkspace: React.FC = () => {
  const [files, setFiles] = useState<DesktopFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('main.py');
  const [fileContent, setFileContent] = useState<string>('');
  const [loadingFiles, setLoadingFiles] = useState(true);
  const [loadingContent, setLoadingContent] = useState(false);

  useEffect(() => {
    fetch('/api/desktop/files')
      .then((res) => res.json())
      .then((data) => {
        const list: DesktopFileEntry[] = (data.files || []).filter(
          (f: DesktopFileEntry) => !f.path.endsWith('.gitkeep'),
        );
        setFiles(list);
        if (list.length > 0 && !list.some((f) => f.path === 'main.py')) {
          setSelectedPath(list[0].path);
        }
      })
      .catch(() => setFiles([]))
      .finally(() => setLoadingFiles(false));
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    setLoadingContent(true);
    fetch(`/api/desktop/file?path=${encodeURIComponent(selectedPath)}`)
      .then((res) => res.json())
      .then((data) => setFileContent(data.content || ''))
      .catch(() => setFileContent('Não foi possível carregar o arquivo selecionado.'))
      .finally(() => setLoadingContent(false));
  }, [selectedPath]);

  return (
    <div className="flex flex-col gap-5 p-6 max-w-[1600px] mx-auto w-full">
      {/* Cabeçalho com download direto do pacote Windows completo */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">
            Código-Fonte Desktop Windows — VISION FABRIC AI v2.2.0 (Two-Class Inspection)
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Aplicação nativa em Python 3.10+, PySide6, OpenCV, PyTorch, Ultralytics YOLO (nc=2: Rasgo e Deformação), SQLite e NumPy — com Neural Observer de 3 saídas, fotos da Central de Validação no Laboratório de IA e limpeza segura de dados.
          </p>
        </div>

        <a
          href="/api/desktop/download"
          download="VISION_FABRIC_AI_v2.2.0_Windows.zip"
          className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-4 h-4" />
          Baixar Projeto Windows v2.2.0 (.ZIP)
        </a>
      </div>

      {/* Guia prático em 3 blocos: Instalação, Execução e Celular via USB */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
        <div className="p-4 bg-[#0D121B] border border-slate-800 rounded-md space-y-2">
          <div className="flex items-center gap-2 text-slate-100 font-semibold">
            <Terminal className="w-4 h-4 text-cyan-400" />
            1. Instalação no Windows 10/11
          </div>
          <p className="text-slate-400 leading-relaxed">
            Instale o Python 3.10 ou 3.11 marcando <strong className="text-slate-200">Add Python to PATH</strong>, extraia o ZIP em{' '}
            <code className="font-mono text-slate-200">C:\VISION_FABRIC_AI</code> e dê duplo clique em{' '}
            <code className="font-mono text-cyan-300">scripts\install.bat</code>.
          </p>
        </div>

        <div className="p-4 bg-[#0D121B] border border-slate-800 rounded-md space-y-2">
          <div className="flex items-center gap-2 text-slate-100 font-semibold">
            <FolderTree className="w-4 h-4 text-cyan-400" />
            2. Execução e Empacotamento
          </div>
          <p className="text-slate-400 leading-relaxed">
            Inicie o software com duplo clique em{' '}
            <code className="font-mono text-cyan-300">scripts\start.bat</code>. Para gerar um executável standalone para distribuição industrial, execute{' '}
            <code className="font-mono text-slate-200">scripts\build_exe.bat</code> (PyInstaller).
          </p>
        </div>

        <div className="p-4 bg-[#0D121B] border border-slate-800 rounded-md space-y-2">
          <div className="flex items-center gap-2 text-slate-100 font-semibold">
            <Smartphone className="w-4 h-4 text-cyan-400" />
            3. Smartphone como Câmera USB
          </div>
          <p className="text-slate-400 leading-relaxed">
            Conecte o celular via USB com <strong className="text-slate-200">DroidCam</strong> ou{' '}
            <strong className="text-slate-200">Camo Studio</strong>. O módulo{' '}
            <code className="font-mono text-slate-200">core/camera.py</code> usa DirectShow{' '}
            (<code className="font-mono text-slate-200">CAP_DSHOW</code>) para detecção estável de webcams virtuais.
          </p>
        </div>
      </div>

      {/* Explorador e visualizador de código real */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-4 bg-[#0D121B] border border-slate-800 rounded-md p-3">
          <div className="flex items-center justify-between px-2 pb-2.5 border-b border-slate-800 text-xs">
            <span className="font-semibold text-slate-200">Estrutura VISION_FABRIC_AI/</span>
            <span className="font-mono text-slate-400 tabular-nums">{files.length} arquivos</span>
          </div>

          {loadingFiles ? (
            <p className="p-4 text-xs text-slate-500">Carregando árvore do projeto...</p>
          ) : (
            <ul className="mt-2 space-y-0.5 max-h-[540px] overflow-y-auto">
              {files.map((file) => {
                const active = file.path === selectedPath;
                return (
                  <li key={file.path}>
                    <button
                      type="button"
                      onClick={() => setSelectedPath(file.path)}
                      className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded text-left text-xs transition-colors ${
                        active
                          ? 'bg-cyan-950/50 text-cyan-200 font-medium'
                          : 'text-slate-300 hover:bg-slate-900/70'
                      }`}
                    >
                      <span className="inline-flex items-center gap-2 truncate font-mono">
                        <FileCode2 className="w-3.5 h-3.5 shrink-0 text-slate-500" />
                        <span className="truncate">{file.path}</span>
                      </span>
                      <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
                        {file.lines}L
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="lg:col-span-8 bg-[#0D121B] border border-slate-800 rounded-md overflow-hidden">
          <div className="flex items-center justify-between px-4 py-2.5 bg-[#111827] border-b border-slate-800 text-xs">
            <span className="font-mono text-cyan-300">VISION_FABRIC_AI/{selectedPath}</span>
            <span className="font-mono text-slate-400 tabular-nums">
              {fileContent ? `${fileContent.split('\n').length} linhas` : ''}
            </span>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-200 overflow-auto max-h-[560px] leading-relaxed bg-[#06090E]">
            {loadingContent ? 'Carregando código-fonte...' : fileContent}
          </pre>
        </div>
      </div>
    </div>
  );
};
