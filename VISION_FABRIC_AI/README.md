# VISION FABRIC AI — v0.2.0
## Neural Observer & Continuous Learning System

Software desktop industrial 100% local (Windows 10 / Windows 11) para inspeção automática de materiais contínuos (papel na etapa demonstrativa, pronto para tecidos e elásticos em movimento), combinando visão computacional com **Ultralytics YOLO + PyTorch**, **observação interna real da rede neural (Neural Observer)**, **validação humana em circuito fechado (Human-in-the-Loop)**, **Active Learning** e **controle MLOps local de gerações de modelos**.

> **Execução 100% Local e Offline:** Nenhuma API em nuvem (como Gemini) é usada na inspeção ou treinamento. Todos os modelos (`.pt`), imagens, ativações, banco SQLite e histórico permanecem no computador local.

---

## Novidades da Versão 0.2.0 (Evolução Incremental sobre a v0.1.0)

Todas as funcionalidades da v0.1.0 (captura OpenCV/DroidCam/Camo, Laboratório de IA, anotação manual, ROI, códigos de pausa simulados, histórico com CSV e banco SQLite) foram preservadas e evoluídas com migração não-destrutiva:

1. **NEURAL OBSERVER (5 painéis reais):**
   - **A) Visão de Entrada:** original da câmera, recorte da ROI, redimensionada para entrada da rede e visualização pré-processada.
   - **B) Visualização da Rede Neural:** grafo real de estágios PyTorch (`Backbone`, `Neck`, `Head`) sem neurônios fictícios + extração opcional e configurável (1 a cada *N* quadros) de **feature maps reais** via `register_forward_hook` com seletor de camada convolucional.
   - **C) Detecção e Mapa de Ativação:** caixas delimitadoras, tabela de probabilidades por classe e mapa de ativação espacial sobreposto à ROI.
   - **D) Telemetria Real:** FPS, tempo de pré-processamento, latência de inferência, tempo total, RAM do processo, memória GPU (quando CUDA disponível) e quadros analisados.
   - **E) Modo de Treinamento:** época atual, progresso, `Train Loss`, `Val Loss`, `Precision`, `Recall`, `mAP50`, `mAP50-95`, gráfico de evolução e histórico clicável de treinamentos.

2. **HUMAN FEEDBACK (Validação Humana Não-Bloqueante):**
   - Toda ocorrência confirmada salva automaticamente a **fotografia original**, o **recorte (crop) do defeito**, coordenadas, classe prevista, confiança, timestamp e versão do modelo.
   - Durante a inspeção, a câmera continua operando sem congelar; o operador pode responder imediatamente (`SIM`, `NÃO` + seleção da classe correta, ou `NÃO SEI / ANÁLISE`) ou deixar para a fila da Central de Validação.

3. **CENTRAL DE VALIDAÇÃO + ACTIVE LEARNING (`LEARNING PRIORITY`):**
   - Fila priorizada automaticamente por pontuação real `0–100` baseada em baixa confiança, conflito entre classes, novidade visual (`dHash`), escassez de amostras da classe, taxa histórica de erro e amostragem de auditoria de alta confiança.
   - Visualização ampliada (foto original + recorte), edição manual de bounding box, filtros (Pendentes, Aprovadas, Rejeitadas, Corrigidas, Categoria, Confiança) e abertura direta clicando em qualquer código de ocorrência na Inspeção ou Histórico.

4. **BASE DE APRENDIZAGEM CONTÍNUA (`LEARNING_DATABASE/`):**
   - Estrutura física automática: `NORMAL/`, `MANCHA/`, `RASGO/`, `FURO/`, `RISCO/`, `DEFORMACAO/`, `OUTROS/`, `PENDING_REVIEW/` e `REJECTED_PREDICTIONS/`.
   - **Regra de integridade:** previsões não validadas pela IA **nunca** entram no treinamento automaticamente. Correções para `Normal` removem caixas de defeito e preservam o erro original em `REJECTED_PREDICTIONS/`.
   - Painel de estatísticas reais: total validado, acertos da IA, falsos positivos, falsos negativos, taxa real de acerto e categorias mais difíceis.

5. **GERAÇÕES DE MODELOS (`MODEL GENERATIONS`) COM PROTEÇÃO CONTRA REGRESSÃO:**
   - Versionamento sequencial (`VISION AI GEN 001`, `GEN 002`, ...) com rastreamento de origem, distribuição de classes, épocas, métricas em validação/teste independente e caminho dos pesos.
   - **Regra de segurança:** uma nova geração **nunca** substitui automaticamente o modelo em produção. O sistema compara contra a geração ativa, sinaliza/bloqueia regressões de desempenho e exige promoção explícita do operador, com suporte total a **rollback** para qualquer geração anterior.

---

## Estrutura de Pastas

```text
VISION_FABRIC_AI/
├── main.py                         # Ponto de entrada desktop PySide6
├── requirements.txt                # Dependências Python (PySide6, OpenCV, PyTorch, Ultralytics)
├── README.md
├── config/
│   ├── constants.py                # Categorias, códigos de pausa, pastas v0.2.0
│   └── settings.json               # Configurações persistidas automaticamente
├── core/
│   ├── camera.py                   # Captura OpenCV (USB / DroidCam / Camo) com reconexão
│   ├── database.py                 # SQLite com migrações não-destrutivas (v0.1.0 -> v0.2.0)
│   ├── dataset_manager.py          # Fusão Laboratório + LEARNING_DATABASE (70/20/10, anti-duplicata dHash)
│   ├── detection.py                # Inferência local YOLO + hooks Neural Observer + deduplicação IoU
│   ├── image_processing.py         # ROI, overlays coloridos, cálculo de dHash
│   ├── neural_observer.py          # Hooks PyTorch, feature maps reais, mapa espacial, telemetria RAM/GPU
│   ├── active_learning.py          # Cálculo real de LEARNING PRIORITY (0–100) e auditoria
│   ├── continuous_learning.py      # Gestão física LEARNING_DATABASE/ e fluxo Human Feedback
│   ├── model_generations.py        # Gerações VISION AI GEN XXX, comparador, guarda de regressão e rollback
│   ├── pause_system.py             # Códigos de pausa simulados (000..006) preparados para CLP
│   └── training.py                 # Treinamento local YOLO + avaliação independente + gerações
├── interface/
│   ├── main_window.py              # Estação industrial com 8 módulos e barra não-bloqueante de feedback
│   ├── camera_view.py              # Visor OpenCV com desenho interativo de ROI
│   ├── neural_observer.py          # Painéis A, B, C, D e E do Neural Observer
│   ├── ai_lab.py                   # Laboratório de IA (anotação manual e treinamento YOLO)
│   ├── validation_center.py        # Central de Validação (fila Active Learning + editor de bbox)
│   ├── learning_database.py        # Base de Aprendizagem e estatísticas reais Humano-IA
│   ├── model_generations.py        # Comparador de gerações, promoção manual e rollback
│   ├── history.py                  # Histórico de ocorrências com CSV e link direto p/ Validação
│   ├── settings.py                 # Configurações de câmera, ROI, CLP, Observer e Active Learning
│   └── styles.py                   # Identidade visual industrial escura
├── LEARNING_DATABASE/              # Criada automaticamente (NORMAL, MANCHA, ..., PENDING_REVIEW, REJECTED_PREDICTIONS)
├── database/                       # Banco SQLite local (vision_fabric_ai.db)
├── dataset/                        # Dataset YOLO preparado (train / val / test)
├── models/                         # Pesos treinados (.pt) preservados por geração
├── logs/                           # Logs locais de execução
└── tests/
    └── test_v020_pipeline.py       # Suíte automatizada de verificação da v0.2.0
```

---

## Instalação e Execução (Windows 10 / 11)

1. Instale **Python 3.10 ou 3.11** (64-bit).
2. Abra o PowerShell dentro da pasta `VISION_FABRIC_AI/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

3. Execute o software:

```powershell
python main.py
```

4. Para rodar a verificação automatizada do banco, migrações, Active Learning, Continuous Learning e Gerações de Modelos:

```powershell
python tests/test_v020_pipeline.py
```
