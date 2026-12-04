import express from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import JSZip from 'jszip';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DESKTOP_ROOT = path.resolve(__dirname, 'VISION_FABRIC_AI');
const PORT = Number(process.env.PORT) || 3000;

interface DesktopFileEntry {
  path: string;
  size: number;
  lines: number;
  category: string;
}

function collectDesktopFiles(dir: string, baseDir: string = dir): DesktopFileEntry[] {
  if (!fs.existsSync(dir)) return [];
  const entries = fs.readdirSync(dir, {withFileTypes: true});
  const results: DesktopFileEntry[] = [];

  for (const entry of entries) {
    if (entry.name === '__pycache__' || entry.name === '.venv' || entry.name.endsWith('.pyc')) continue;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectDesktopFiles(fullPath, baseDir));
    } else if (entry.isFile()) {
      const relPath = path.relative(baseDir, fullPath).split(path.sep).join('/');
      const stat = fs.statSync(fullPath);
      let lines = 0;
      if (entry.name !== '.gitkeep') {
        try {
          const text = fs.readFileSync(fullPath, 'utf-8');
          lines = text.split('\n').length;
        } catch {
          lines = 0;
        }
      }
      const topFolder = relPath.includes('/') ? relPath.split('/')[0] : 'raiz';
      results.push({
        path: relPath,
        size: stat.size,
        lines,
        category: topFolder,
      });
    }
  }

  return results.sort((a, b) => a.path.localeCompare(b.path));
}

async function startServer() {
  const app = express();
  app.use(express.json({limit: '20mb'}));

  // Lista todos os arquivos reais do projeto Windows Desktop (VISION_FABRIC_AI/)
  app.get('/api/desktop/files', (_req, res) => {
    try {
      const files = collectDesktopFiles(DESKTOP_ROOT);
      res.json({
        project: 'VISION_FABRIC_AI',
        version: '2.2.0',
        totalFiles: files.filter((f) => !f.path.endsWith('.gitkeep')).length,
        files,
      });
    } catch {
      res.status(500).json({error: 'Falha ao listar arquivos do projeto desktop.'});
    }
  });

  // Leitura segura de um arquivo individual do projeto desktop
  app.get('/api/desktop/file', (req, res) => {
    const requested = typeof req.query.path === 'string' ? req.query.path : '';
    if (!requested || requested.includes('\0')) {
      res.status(400).json({error: 'Caminho de arquivo inválido.'});
      return;
    }

    const resolved = path.resolve(DESKTOP_ROOT, requested);
    if (!resolved.startsWith(DESKTOP_ROOT + path.sep)) {
      res.status(403).json({error: 'Acesso negado fora do diretório do projeto.'});
      return;
    }

    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      res.status(404).json({error: 'Arquivo não encontrado.'});
      return;
    }

    try {
      const content = fs.readFileSync(resolved, 'utf-8');
      res.json({path: requested, content});
    } catch {
      res.status(500).json({error: 'Não foi possível ler o arquivo solicitado.'});
    }
  });

  // Empacota e envia todo o projeto Windows Desktop VISION_FABRIC_AI/ como arquivo ZIP
  app.get('/api/desktop/download', async (_req, res) => {
    try {
      const zip = new JSZip();
      const rootFolder = zip.folder('VISION_FABRIC_AI');
      if (!rootFolder) {
        res.status(500).json({error: 'Falha ao inicializar pacote ZIP.'});
        return;
      }

      const files = collectDesktopFiles(DESKTOP_ROOT);
      for (const file of files) {
        const fullPath = path.resolve(DESKTOP_ROOT, file.path);
        const content = fs.readFileSync(fullPath);
        rootFolder.file(file.path, content);
      }

      const buffer = await zip.generateAsync({
        type: 'nodebuffer',
        compression: 'DEFLATE',
        compressionOptions: {level: 6},
      });

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="VISION_FABRIC_AI_v2.2.0_Windows.zip"',
      );
      res.send(buffer);
    } catch {
      res.status(500).json({error: 'Erro ao gerar pacote ZIP do projeto desktop.'});
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`VISION FABRIC AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
