"""
NEURAL OBSERVER — Extração real de ativações, arquitetura e telemetria da rede neural.

Regras fundamentais:
- Utiliza PyTorch `register_forward_hook` sobre as camadas reais do modelo Ultralytics YOLO.
- NUNCA inventa ativações, pesos, métricas ou neurônios fictícios.
- A extração de feature maps e mapas de ativação é opcional e amostrada a cada N quadros
  para não comprometer o FPS da inspeção industrial.
"""

from __future__ import annotations

import os
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class LayerDescriptor:
    """Descrição real de uma camada/estágio do grafo PyTorch do modelo carregado."""

    index: int
    name: str
    module_type: str
    stage: str  # Backbone | Neck | Head
    has_conv: bool
    out_channels: Optional[int] = None


@dataclass
class NeuralObserverSnapshot:
    """Fotografia completa de uma inferência real para o painel NEURAL OBSERVER."""

    timestamp: float
    # A) Visão de entrada
    original_bgr: Optional[np.ndarray] = None
    roi_bgr: Optional[np.ndarray] = None
    resized_bgr: Optional[np.ndarray] = None
    preprocessed_bgr: Optional[np.ndarray] = None
    input_resolution: str = "--"
    input_channels: str = "RGB (3 canais)"
    # B) Arquitetura e ativações reais
    architecture_layers: List[LayerDescriptor] = field(default_factory=list)
    selected_layer_name: str = ""
    feature_map_grid_bgr: Optional[np.ndarray] = None
    feature_map_shape: Tuple[int, ...] = ()
    layer_mean_activation: float = 0.0
    stage_activations: Dict[str, List[float]] = field(default_factory=dict)
    # C) Detecção e mapa de ativação espacial
    detection_overlay_bgr: Optional[np.ndarray] = None
    activation_heatmap_bgr: Optional[np.ndarray] = None
    detections: List[Dict[str, Any]] = field(default_factory=list)
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    # D) Telemetria real
    fps: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    total_ms: float = 0.0
    cpu_percent: Optional[float] = None
    memory_mb: float = 0.0
    gpu_memory_mb: Optional[float] = None
    gpu_name: str = "CPU (GPU não disponível)"
    frames_processed: int = 0
    neural_state: str = "PROCESSANDO"


def get_process_memory_mb() -> float:
    """Retorna uso real de memória do processo Python em MB."""
    try:
        import psutil  # opcional se instalado

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
        current, _peak = tracemalloc.get_traced_memory()
        return current / (1024 * 1024)


def get_cpu_percent() -> Optional[float]:
    """Retorna uso real de CPU (%) via psutil quando disponível, sem inventar valores."""
    try:
        import psutil

        return round(float(psutil.cpu_percent(interval=None)), 1)
    except Exception:
        return None


def get_gpu_telemetry() -> Tuple[Optional[float], str]:
    """Consulta memória alocada e nome real da GPU CUDA via PyTorch, quando disponível."""
    try:
        import torch

        if torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
            return round(mem_mb, 2), torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None, "CPU (GPU CUDA indisponível)"


def render_feature_map_grid(
    tensor_chw: np.ndarray,
    max_channels: int = 16,
    tile_size: int = 96,
) -> Optional[np.ndarray]:
    """
    Converte um tensor real de ativação (C, H, W) em um mosaico colorido (BGR)
    dos mapas de características (feature maps) mais ativos.
    """
    if tensor_chw is None or tensor_chw.ndim != 3:
        return None
    channels, h, w = tensor_chw.shape
    if channels == 0 or h == 0 or w == 0:
        return None

    # Seleciona os canais com maior energia média real de ativação
    energies = np.mean(np.abs(tensor_chw), axis=(1, 2))
    top_indices = np.argsort(energies)[::-1][: min(max_channels, channels)]

    cols = 4
    rows = int(np.ceil(len(top_indices) / cols))
    grid = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)

    for pos, ch_idx in enumerate(top_indices):
        fmap = tensor_chw[ch_idx].astype(np.float32)
        f_min = float(fmap.min())
        f_max = float(fmap.max())
        if f_max - f_min > 1e-6:
            norm = ((fmap - f_min) / (f_max - f_min) * 255.0).astype(np.uint8)
        else:
            norm = np.zeros_like(fmap, dtype=np.uint8)

        resized = cv2.resize(norm, (tile_size - 4, tile_size - 4), interpolation=cv2.INTER_NEAREST)
        colored = cv2.applyColorMap(resized, cv2.COLORMAP_TURBO)
        cv2.putText(
            colored,
            f"C{int(ch_idx)}",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        r = pos // cols
        c = pos % cols
        y0 = r * tile_size + 2
        x0 = c * tile_size + 2
        grid[y0 : y0 + tile_size - 4, x0 : x0 + tile_size - 4] = colored

    return grid


def render_activation_heatmap(
    base_bgr: np.ndarray,
    tensor_chw: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """
    Gera um mapa de ativação espacial real (estilo CAM/energia convolucional)
    sobreposto à imagem da ROI analisada.
    """
    if base_bgr is None or base_bgr.size == 0 or tensor_chw is None or tensor_chw.ndim != 3:
        return None

    # Energia espacial positiva (ReLU/SiLU) agregada ao longo dos canais reais
    spatial = np.mean(np.maximum(tensor_chw, 0.0), axis=0).astype(np.float32)
    s_min, s_max = float(spatial.min()), float(spatial.max())
    if s_max - s_min <= 1e-6:
        return base_bgr.copy()

    norm = ((spatial - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
    h, w = base_bgr.shape[:2]
    heat_resized = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_color = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
    return cv2.addWeighted(base_bgr, 0.58, heat_color, 0.42, 0)


def _summarize_channel_energies(tensor_chw: np.ndarray, bins: int) -> List[float]:
    """Agrupa de forma honesta e determinística a energia real dos canais em `bins` nós visuais."""
    if tensor_chw is None or tensor_chw.ndim != 3 or tensor_chw.shape[0] == 0:
        return [0.0] * bins
    ch_energy = np.mean(np.abs(tensor_chw), axis=(1, 2)).astype(np.float32)
    max_e = float(ch_energy.max()) if ch_energy.size > 0 else 0.0
    if max_e <= 1e-6:
        return [0.0] * bins
    norm = ch_energy / max_e
    groups = np.array_split(norm, bins)
    return [round(float(g.mean()), 4) if g.size > 0 else 0.0 for g in groups]


class NeuralObserverHookManager:
    """
    Gerencia hooks PyTorch em modelos Ultralytics YOLO para inspecionar camadas reais
    e capturar ativações intermediárias sob demanda, sem impacto quando desativado.
    """

    def __init__(self) -> None:
        self._handles: List[Any] = []
        self._captured_activations: Dict[str, np.ndarray] = {}
        self._stage_samples: Dict[str, List[float]] = {}
        self._layers: List[LayerDescriptor] = []
        self._selected_layer: str = ""
        self._enabled: bool = False

    @property
    def layers(self) -> List[LayerDescriptor]:
        return list(self._layers)

    @property
    def selected_layer(self) -> str:
        return self._selected_layer

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._captured_activations.clear()
            self._stage_samples.clear()

    def select_layer(self, layer_name: str) -> None:
        self._selected_layer = layer_name

    def detach_all(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self._captured_activations.clear()
        self._stage_samples.clear()
        self._layers.clear()

    def attach_yolo_model(self, yolo_wrapper: Any) -> List[LayerDescriptor]:
        """Inspeciona o grafo real de camadas do modelo Ultralytics YOLO e registra hooks."""
        self.detach_all()
        if yolo_wrapper is None:
            return []

        nn_model = getattr(yolo_wrapper, "model", None)
        seq = getattr(nn_model, "model", None)
        if seq is None:
            return []

        total = len(seq)
        backbone_cut = max(1, int(total * 0.45))
        neck_cut = max(backbone_cut + 1, total - 1)

        for idx, module in enumerate(seq):
            mod_type = type(module).__name__
            layer_name = f"L{idx:02d}_{mod_type}"
            stage = "Backbone" if idx < backbone_cut else ("Neck" if idx < neck_cut else "Head")

            # Verifica se contém convoluções reais
            has_conv = any(
                "Conv" in type(sub).__name__ for sub in module.modules()
            )
            out_ch = None
            for sub in module.modules():
                if hasattr(sub, "out_channels") and isinstance(sub.out_channels, int):
                    out_ch = sub.out_channels

            desc = LayerDescriptor(
                index=idx,
                name=layer_name,
                module_type=mod_type,
                stage=stage,
                has_conv=has_conv,
                out_channels=out_ch,
            )
            self._layers.append(desc)

            if has_conv:
                handle = module.register_forward_hook(self._make_hook(layer_name, stage))
                self._handles.append(handle)

        # Seleciona automaticamente uma camada convolucional intermediária rica em semântica
        conv_layers = [l for l in self._layers if l.has_conv]
        if conv_layers and (not self._selected_layer or not any(l.name == self._selected_layer for l in conv_layers)):
            mid_idx = min(len(conv_layers) - 1, max(0, len(conv_layers) // 2))
            self._selected_layer = conv_layers[mid_idx].name

        return list(self._layers)

    def _make_hook(self, layer_name: str, stage: str):
        def _hook(_module, _inputs, output):
            if not self._enabled:
                return
            target = output[0] if isinstance(output, (tuple, list)) else output
            if hasattr(target, "detach") and getattr(target, "ndim", 0) == 4:
                if layer_name == self._selected_layer or layer_name == self._last_conv_layer_name():
                    arr = target[0].detach().float().cpu().numpy()
                    self._captured_activations[layer_name] = arr
                    if stage in ("Backbone", "Neck"):
                        bins = 8 if stage == "Backbone" else 10
                        self._stage_samples[stage] = _summarize_channel_energies(arr, bins)
                elif stage in ("Backbone", "Neck") and stage not in self._stage_samples:
                    # Resumo leve de energia média por canal sem armazenar tensor 4D completo
                    arr_small = target[0].detach().abs().mean(dim=(1, 2)).float().cpu().numpy()
                    max_e = float(arr_small.max()) if arr_small.size > 0 else 0.0
                    bins = 8 if stage == "Backbone" else 10
                    if max_e > 1e-6:
                        groups = np.array_split(arr_small / max_e, bins)
                        self._stage_samples[stage] = [
                            round(float(g.mean()), 4) if g.size > 0 else 0.0 for g in groups
                        ]

        return _hook

    def _last_conv_layer_name(self) -> str:
        conv_layers = [l for l in self._layers if l.has_conv and l.stage != "Head"]
        return conv_layers[-1].name if conv_layers else self._selected_layer

    def clear_step(self) -> None:
        self._captured_activations.clear()
        self._stage_samples.clear()

    def build_snapshot(
        self,
        original_bgr: np.ndarray,
        roi_bgr: np.ndarray,
        detection_overlay_bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        class_probabilities: Dict[str, float],
        fps: float,
        preprocess_ms: float,
        inference_ms: float,
        total_ms: float,
        frames_processed: int,
        input_size: int = 640,
    ) -> NeuralObserverSnapshot:
        """Monta o snapshot completo com entradas, feature maps reais, heatmap e telemetria."""
        resized_bgr = cv2.resize(roi_bgr, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        # Visualização fiel do pré-processamento (normalização + realce de contraste de entrada)
        norm_float = resized_bgr.astype(np.float32) / 255.0
        preprocessed_bgr = np.clip(
            (norm_float - norm_float.mean()) / (norm_float.std() + 1e-5) * 64 + 128,
            0,
            255,
        ).astype(np.uint8)

        selected_tensor = self._captured_activations.get(self._selected_layer)
        spatial_tensor = self._captured_activations.get(self._last_conv_layer_name(), selected_tensor)

        fmap_grid = render_feature_map_grid(selected_tensor) if selected_tensor is not None else None
        heatmap = render_activation_heatmap(roi_bgr, spatial_tensor) if spatial_tensor is not None else None
        layer_mean = (
            round(float(np.mean(np.abs(selected_tensor))), 4)
            if selected_tensor is not None and selected_tensor.size > 0
            else 0.0
        )

        # Energia real de entrada por canal/região da imagem pré-processada (6 nós)
        ch_means = [float(norm_float[:, :, c].mean()) for c in (2, 1, 0)]  # R, G, B
        ch_stds = [min(1.0, float(norm_float[:, :, c].std()) * 2.5) for c in (2, 1, 0)]
        stage_acts: Dict[str, List[float]] = {
            "Input": [round(v, 4) for v in (ch_means + ch_stds)],
        }
        if "Backbone" in self._stage_samples:
            stage_acts["Backbone"] = list(self._stage_samples["Backbone"])
        elif selected_tensor is not None:
            stage_acts["Backbone"] = _summarize_channel_energies(selected_tensor, 8)
        if "Neck" in self._stage_samples:
            stage_acts["Neck"] = list(self._stage_samples["Neck"])
        elif spatial_tensor is not None:
            stage_acts["Neck"] = _summarize_channel_energies(spatial_tensor, 10)

        h_orig, w_orig = original_bgr.shape[:2]
        h_roi, w_roi = roi_bgr.shape[:2]
        channels = original_bgr.shape[2] if original_bgr.ndim == 3 else 1

        gpu_mb, gpu_name = get_gpu_telemetry()

        return NeuralObserverSnapshot(
            timestamp=time.time(),
            original_bgr=original_bgr.copy(),
            roi_bgr=roi_bgr.copy(),
            resized_bgr=resized_bgr,
            preprocessed_bgr=preprocessed_bgr,
            input_resolution=f"{w_orig} × {h_orig} px (ROI {w_roi} × {h_roi})",
            input_channels=f"BGR→RGB ({channels} canais) · Tensor {input_size}×{input_size}",
            architecture_layers=list(self._layers),
            selected_layer_name=self._selected_layer,
            feature_map_grid_bgr=fmap_grid,
            feature_map_shape=tuple(selected_tensor.shape) if selected_tensor is not None else (),
            layer_mean_activation=layer_mean,
            stage_activations=stage_acts,
            detection_overlay_bgr=detection_overlay_bgr.copy(),
            activation_heatmap_bgr=heatmap,
            detections=list(detections),
            class_probabilities=dict(class_probabilities),
            fps=fps,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            total_ms=total_ms,
            cpu_percent=get_cpu_percent(),
            memory_mb=round(get_process_memory_mb(), 1),
            gpu_memory_mb=gpu_mb,
            gpu_name=gpu_name,
            frames_processed=frames_processed,
            neural_state="PROCESSANDO",
        )
