"""Utilitaires pour les modèles de fondation (Palier 4) — *Stress on the Wrist*.

Ce module encapsule les 3 modèles de fondation évalués sur GPU (RTX) dans
`notebooks/06_foundation_models.ipynb`, en réutilisant strictement les mêmes
fenêtres (`W = 60 s`, `step = 30 s`), les mêmes labels et le même socle LOSO
15 folds (`src/evaluation.py`) :

1. **TabPFN v2** (`Prior-Labs/TabPFN-v2-clf`, ~29 Mo) : modèle de fondation
   tabulaire (*in-context learning* sans tuning d'hyperparamètres) évalué
   directement sur les features extraites (`chest`, `wrist`, `chest+wrist`).
2. **PaPaGei-S** (`Nokia-Bell-Labs/papagei-foundation-model`, `ResNet1DMoE`,
   ~22 Mo, pré-entraîné sur 57 000 h de PPG) : extraction d'embeddings figés
   (`512` dim.) sur le `BVP` brut poignet (6 sous-segments de 10 s à 125 Hz)
   + *linear probe* en LOSO.
3. **Mantis-8M** (`paris-noah/Mantis-8M`, ViT temporel 8,1 M params, ~31 Mo) :
   extraction d'embeddings figés (`256` dim. par canal) sur les signaux bruts
   multimodaux (`chest` 8 canaux, `wrist` 6 canaux, `chest+wrist` 14 canaux)
   + *linear probe* en LOSO.

Attributions des architectures :
- `ResNet1DMoE` (PaPaGei-S) adapté de Nokia Bell Labs (`papagei-foundation-model`,
  licence BSD-3-Clause-Clear, © 2024 Nokia).
- `Mantis8M` adapté de Huawei Paris Noah's Ark Lab (`mantis-tsfm`, licence MIT /
  Apache-2.0).
"""

from __future__ import annotations

import gc
import json
import math
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, repeat, unpack
from safetensors.torch import load_file as load_safetensors
from scipy import signal as scipy_signal

from src.evaluation import (
    CLASS_NAMES_3CLASS,
    CLASS_NAMES_4CLASS,
    CLASS_NAMES_BINARY,
    DEFAULT_SEED,
    DatasetSplit,
    LOSOResult,
    META_COLUMNS,
    ModalityName,
    TASK_3CLASS,
    TASK_4CLASS,
    TASK_BINARY,
    TaskName,
)

# Constantes WESAD alignées sur 02_feature_extraction.ipynb
FS_CHEST = 700
FS_WRIST: dict[str, int] = {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4}
WRIST_ACC_SCALE = 64.0

# Canaux bruts extraits pour Mantis-8M (ordre canonique)
MANTIS_CHEST_CHANNELS: tuple[str, ...] = (
    "chest_acc_x",
    "chest_acc_y",
    "chest_acc_z",
    "chest_ecg",
    "chest_emg",
    "chest_eda",
    "chest_temp",
    "chest_resp",
)
MANTIS_WRIST_CHANNELS: tuple[str, ...] = (
    "wrist_acc_x",
    "wrist_acc_y",
    "wrist_acc_z",
    "wrist_bvp",
    "wrist_eda",
    "wrist_temp",
)

# Mapping canal -> capteur (cohérent avec infer_sensors de src/evaluation.py)
CHANNEL_TO_SENSOR: dict[str, str] = {
    "chest_acc_x": "chest_acc",
    "chest_acc_y": "chest_acc",
    "chest_acc_z": "chest_acc",
    "chest_ecg": "chest_ecg",
    "chest_emg": "chest_emg",
    "chest_eda": "chest_eda",
    "chest_temp": "chest_temp",
    "chest_resp": "chest_resp",
    "wrist_acc_x": "wrist_acc",
    "wrist_acc_y": "wrist_acc",
    "wrist_acc_z": "wrist_acc",
    "wrist_bvp": "wrist_bvp",
    "wrist_eda": "wrist_eda",
    "wrist_temp": "wrist_temp",
}

TABPFN_V2_FILENAME = "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"


# ---------------------------------------------------------------------------
# Configuration environnement & caches locaux
# ---------------------------------------------------------------------------

def configure_local_caches(project_root: Path) -> dict[str, Path]:
    """Configure les variables d'environnement de cache dans `outputs/models/`."""
    models_dir = project_root / "outputs" / "models"
    tabpfn_dir = models_dir / "tabpfn"
    papagei_dir = models_dir / "papagei"
    mantis_dir = models_dir / "mantis"
    hf_dir = models_dir / "hf"
    emb_dir = project_root / "outputs" / "embeddings"
    skrub_dir = Path("/tmp/skrub_data")

    for d in (tabpfn_dir, papagei_dir, mantis_dir, hf_dir, emb_dir, skrub_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SKRUB_DATA_DIRECTORY", str(skrub_dir))
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(tabpfn_dir))
    os.environ.setdefault("HF_HOME", str(hf_dir))

    return {
        "models_dir": models_dir,
        "tabpfn_dir": tabpfn_dir,
        "papagei_dir": papagei_dir,
        "mantis_dir": mantis_dir,
        "hf_dir": hf_dir,
        "embeddings_dir": emb_dir,
    }


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Retourne le device PyTorch (`cuda` si RTX disponible, sinon `cpu`)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    """Retourne le nombre total de paramètres d'un module PyTorch."""
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------
# 1. TabPFN v2 (modèle de fondation tabulaire)
# ---------------------------------------------------------------------------

def get_tabpfn_v2_classifier(
    project_root: Path,
    *,
    device: str = "cuda",
    random_state: int = DEFAULT_SEED,
    n_estimators: int = 8,
) -> Any:
    """Instancie `TabPFNClassifier` (v2) en utilisant le checkpoint local s'il existe.

    Parameters
    ----------
    project_root : Path
        Racine du dépôt.
    device : str
        `"cuda"` (RTX) ou `"cpu"`.
    random_state : int
        Graine aléatoire pour la reproductibilité.
    n_estimators : int
        Nombre de configurations d'ensemble TabPFN v2 (défaut officiel v2 : 8).
    """
    paths = configure_local_caches(project_root)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    local_ckpt = paths["tabpfn_dir"] / TABPFN_V2_FILENAME
    if local_ckpt.exists():
        return TabPFNClassifier(
            model_path=str(local_ckpt.resolve()),
            device=device,
            random_state=random_state,
            n_estimators=n_estimators,
        )
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=device,
        random_state=random_state,
        n_estimators=n_estimators,
    )


def get_tabpfn_v2_weight_size_kb(project_root: Path) -> float:
    """Retourne la taille du checkpoint TabPFN v2 sur disque (en Ko)."""
    local_ckpt = project_root / "outputs" / "models" / "tabpfn" / TABPFN_V2_FILENAME
    if local_ckpt.exists():
        return local_ckpt.stat().st_size / 1024.0
    return 0.0


def benchmark_tabpfn_cpu_latency(
    dataset: DatasetSplit,
    project_root: Path,
    *,
    subject: str = "S2",
    n_test_windows: int = 10,
    random_state: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Mesure la latence CPU d'un fold TabPFN v2 (pour comparaison directe GPU vs CPU)."""
    test_mask = dataset.subjects == subject
    X_train_df = dataset.X.loc[~test_mask]
    medians = X_train_df.median()
    X_train = X_train_df.fillna(medians).to_numpy(dtype=np.float32)
    y_train = dataset.y[~test_mask]
    X_test = dataset.X.loc[test_mask].fillna(medians).to_numpy(dtype=np.float32)[:n_test_windows]

    clf_cpu = get_tabpfn_v2_classifier(
        project_root, device="cpu", random_state=random_state
    )
    t0 = time.perf_counter()
    clf_cpu.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    _ = clf_cpu.predict(X_test)
    pred_ms_per_window = (time.perf_counter() - t1) * 1000.0 / len(X_test)
    return {
        "cpu_fit_s": fit_s,
        "cpu_ms_per_window": pred_ms_per_window,
        "n_test_windows": float(len(X_test)),
    }


# ---------------------------------------------------------------------------
# 2. PaPaGei-S (ResNet1DMoE — PPG / BVP Foundation Model, Nokia Bell Labs)
# ---------------------------------------------------------------------------

class _MyConv1dPadSame(nn.Module):
    """Conv1d avec padding SAME fidèle à l'implémentation PaPaGei."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, groups: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = p // 2
        pad_right = p - pad_left
        return self.conv(F.pad(x, (pad_left, pad_right), "constant", 0))


class _MyMaxPool1dPadSame(nn.Module):
    """MaxPool1d avec padding SAME fidèle à l'implémentation PaPaGei."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = 1
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = p // 2
        pad_right = p - pad_left
        return self.max_pool(F.pad(x, (pad_left, pad_right), "constant", 0))


class _ResNetBasicBlock(nn.Module):
    """Bloc résiduel 1D de PaPaGei-S."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        use_bn: bool,
        use_do: bool,
        is_first_block: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride if downsample else 1
        self.groups = groups
        self.downsample = downsample
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        self.use_do = use_do

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.relu1 = nn.ReLU()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = _MyConv1dPadSame(in_channels, out_channels, kernel_size, self.stride, groups)

        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = _MyConv1dPadSame(out_channels, out_channels, kernel_size, 1, groups)

        self.max_pool = _MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x
        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.relu1(out)
            if self.use_do:
                out = self.do1(out)
        out = self.conv1(out)

        if self.use_bn:
            out = self.bn2(out)
        out = self.relu2(out)
        if self.use_do:
            out = self.do2(out)
        out = self.conv2(out)

        if self.downsample:
            identity = self.max_pool(identity)

        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            ch1 = (self.out_channels - self.in_channels) // 2
            ch2 = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0)
            identity = identity.transpose(-1, -2)

        return out + identity


class ResNet1DMoE(nn.Module):
    """Architecture PaPaGei-S (ResNet1D + Mixture of Experts, Nokia Bell Labs)."""

    def __init__(
        self,
        in_channels: int = 1,
        base_filters: int = 32,
        kernel_size: int = 3,
        stride: int = 2,
        groups: int = 1,
        n_block: int = 18,
        n_classes: int = 512,
        n_experts: int = 3,
        downsample_gap: int = 2,
        increasefilter_gap: int = 4,
        use_bn: bool = True,
        use_do: bool = True,
    ):
        super().__init__()
        self.n_block = n_block
        self.use_bn = use_bn
        self.n_experts = n_experts

        self.first_block_conv = _MyConv1dPadSame(in_channels, base_filters, kernel_size, stride=1)
        self.first_block_bn = nn.BatchNorm1d(base_filters)
        self.first_block_relu = nn.ReLU()

        self.basicblock_list = nn.ModuleList()
        out_channels = base_filters
        for i_block in range(n_block):
            is_first_block = i_block == 0
            downsample = i_block % downsample_gap == 1
            block_in = (
                base_filters
                if is_first_block
                else int(base_filters * 2 ** ((i_block - 1) // increasefilter_gap))
            )
            block_out = (
                block_in * 2
                if (i_block % increasefilter_gap == 0 and i_block != 0)
                else block_in
            )
            self.basicblock_list.append(
                _ResNetBasicBlock(
                    in_channels=block_in,
                    out_channels=block_out,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=groups,
                    downsample=downsample,
                    use_bn=use_bn,
                    use_do=use_do,
                    is_first_block=is_first_block,
                )
            )
            out_channels = block_out

        self.final_bn = nn.BatchNorm1d(out_channels)
        self.final_relu = nn.ReLU(inplace=True)
        self.dense = nn.Linear(out_channels, n_classes)

        self.expert_layers_1 = nn.ModuleList([
            nn.Sequential(
                nn.Linear(out_channels, out_channels // 2),
                nn.ReLU(),
                nn.Linear(out_channels // 2, 1),
            )
            for _ in range(n_experts)
        ])
        self.gating_network_1 = nn.Sequential(
            nn.Linear(out_channels, n_experts),
            nn.Softmax(dim=1),
        )
        self.expert_layers_2 = nn.ModuleList([
            nn.Sequential(
                nn.Linear(out_channels, out_channels // 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(out_channels // 2, 1),
            )
            for _ in range(n_experts)
        ])
        self.gating_network_2 = nn.Sequential(
            nn.Linear(out_channels, n_experts),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.first_block_conv(x)
        if self.use_bn:
            out = self.first_block_bn(out)
        out = self.first_block_relu(out)

        for block in self.basicblock_list:
            out = block(out)

        if self.use_bn:
            out = self.final_bn(out)
        out = self.final_relu(out)
        out = out.mean(-1)

        out_class = self.dense(out)

        expert_1 = torch.stack([e(out) for e in self.expert_layers_1], dim=1)
        gate_1 = self.gating_network_1(out)
        out_moe1 = torch.sum(gate_1.unsqueeze(2) * expert_1, dim=1)

        expert_2 = torch.stack([e(out) for e in self.expert_layers_2], dim=1)
        gate_2 = self.gating_network_2(out)
        out_moe2 = torch.sum(gate_2.unsqueeze(2) * expert_2, dim=1)

        return out_class, out_moe1, out_moe2, out


def load_papagei_s(weights_path: Path, device: torch.device) -> ResNet1DMoE:
    """Charge le modèle pré-entraîné PaPaGei-S (poids Zenodo `papagei_s.pt`)."""
    model = ResNet1DMoE(
        in_channels=1,
        base_filters=32,
        kernel_size=3,
        stride=2,
        groups=1,
        n_block=18,
        n_classes=512,
        n_experts=3,
    )
    raw_state = torch.load(weights_path, map_location="cpu", weights_only=False)
    clean_state = {
        (k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()
    }
    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()
    return model


def preprocess_bvp_window_for_papagei(
    bvp_window: np.ndarray,
    *,
    fs_in: int = 64,
    fs_target: int = 125,
    seg_sec: int = 10,
) -> np.ndarray:
    """Prétraite une fenêtre BVP brute (60 s à 64 Hz) au format PaPaGei-S.

    Étapes alignées sur le protocole officiel PaPaGei :
    1. Filtre passe-bande Chebyshev type II d'ordre 4 (`0,5–12 Hz`, phase nulle).
    2. Rééchantillonnage à `125 Hz` (`60 s -> 7 500` échantillons).
    3. Découpage en `6` sous-segments consécutifs de `10 s` (`1 250` points).
    4. Normalisation Z-score par sous-segment.

    Returns
    -------
    np.ndarray
        Tableau de forme `(n_segments, 1250)` en `float32`.
    """
    sig = np.asarray(bvp_window, dtype=np.float64).reshape(-1)
    sos = scipy_signal.cheby2(4, 20, [0.5, 12.0], btype="bandpass", fs=fs_in, output="sos")
    filtered = scipy_signal.sosfiltfilt(sos, sig)

    duration_sec = int(round(len(filtered) / fs_in))
    n_target = duration_sec * fs_target
    resampled = scipy_signal.resample(filtered, n_target)

    seg_len = seg_sec * fs_target
    n_segs = n_target // seg_len
    segments = resampled[: n_segs * seg_len].reshape(n_segs, seg_len)

    means = segments.mean(axis=1, keepdims=True)
    stds = segments.std(axis=1, keepdims=True)
    segments = (segments - means) / (stds + 1e-8)
    return segments.astype(np.float32)


@dataclass
class EmbeddingExtractionBundle:
    """Embeddings figés alignés 1-à-1 avec `features_w60_s30.csv` et coûts mesurés."""

    embeddings: np.ndarray  # shape: (n_windows, emb_dim) ou (n_windows, n_channels, emb_dim)
    meta: pd.DataFrame
    feature_names: list[str]
    model_name: str
    n_params: int
    weight_size_kb: float
    gpu_ms_per_window: float
    cpu_ms_per_window: float
    peak_vram_mb: float
    extra_info: dict[str, Any]


def extract_papagei_embeddings(
    features_df: pd.DataFrame,
    data_dir: Path,
    weights_path: Path,
    *,
    device: torch.device,
    batch_size: int = 64,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> EmbeddingExtractionBundle:
    """Extrait les embeddings PaPaGei-S (`512` dim.) pour toutes les fenêtres WESAD.

    Les fenêtres `(subject, t_start, t_end)` sont lues directement depuis `features_df`
    pour garantir un alignement exact 1-à-1 avec les features tabulaires et les folds LOSO.
    """
    if cache_path is not None and cache_path.exists() and not force_recompute:
        cached = np.load(cache_path, allow_pickle=False)
        info = json.loads(str(cached["info_json"]))
        meta_cols = [c for c in META_COLUMNS if c in features_df.columns]
        return EmbeddingExtractionBundle(
            embeddings=cached["embeddings"].astype(np.float32),
            meta=features_df[meta_cols].reset_index(drop=True),
            feature_names=[f"wrist_bvp_papagei_{i:03d}" for i in range(cached["embeddings"].shape[1])],
            model_name="PaPaGei-S",
            n_params=int(info["n_params"]),
            weight_size_kb=float(info["weight_size_kb"]),
            gpu_ms_per_window=float(info["gpu_ms_per_window"]),
            cpu_ms_per_window=float(info["cpu_ms_per_window"]),
            peak_vram_mb=float(info["peak_vram_mb"]),
            extra_info=info,
        )

    model = load_papagei_s(weights_path, device)
    n_params = count_parameters(model)
    weight_size_kb = weights_path.stat().st_size / 1024.0

    n_windows = len(features_df)
    fs_bvp = FS_WRIST["BVP"]

    # 1. Extraction et prétraitement des segments BVP (6 × 1250 par fenêtre de 60 s)
    # Le chronomètre exclut la lecture disque des Sx.pkl (~17 Go) pour mesurer
    # uniquement le coût réel de prétraitement du signal en streaming.
    prep_time_s = 0.0
    all_segments = np.zeros((n_windows, 6, 1250), dtype=np.float32)

    for subject, grp in features_df.groupby("subject", sort=False):
        pkl_path = data_dir / str(subject) / f"{subject}.pkl"
        with open(pkl_path, "rb") as f:
            subj_data = pickle.load(f, encoding="latin1")
        bvp = np.asarray(subj_data["signal"]["wrist"]["BVP"], dtype=np.float64).reshape(-1)
        t_p0 = time.perf_counter()
        for idx, row in grp.iterrows():
            s0 = int(row["t_start"]) * fs_bvp
            s1 = int(row["t_end"]) * fs_bvp
            all_segments[int(idx)] = preprocess_bvp_window_for_papagei(bvp[s0:s1], fs_in=fs_bvp)
        prep_time_s += time.perf_counter() - t_p0
        del subj_data
        gc.collect()
    prep_ms_per_window = prep_time_s * 1000.0 / n_windows

    # 2. Inférence GPU par batchs (avec synchronisation CUDA et suivi VRAM)
    flat_segs = all_segments.reshape(n_windows * 6, 1, 1250)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        # Warm-up
        with torch.inference_mode():
            _ = model(torch.from_numpy(flat_segs[:12]).to(device))
        torch.cuda.synchronize(device)

    embs_flat: list[np.ndarray] = []
    t_gpu0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(flat_segs), batch_size):
            batch = torch.from_numpy(flat_segs[start : start + batch_size]).to(device)
            out_class, _, _, _ = model(batch)
            embs_flat.append(out_class.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_vram_mb = 0.0
    gpu_forward_ms_per_window = (time.perf_counter() - t_gpu0) * 1000.0 / n_windows
    gpu_ms_per_window = prep_ms_per_window + gpu_forward_ms_per_window

    # Moyenne des 6 sous-segments de 10 s -> 1 vecteur 512-d par fenêtre de 60 s
    embs_all = np.concatenate(embs_flat, axis=0).reshape(n_windows, 6, 512)
    window_embs = embs_all.mean(axis=1).astype(np.float32)

    # 3. Benchmark latence CPU (sur 10 fenêtres = 60 segments de 10 s, réaliste pour edge/mobile)
    model_cpu = model.to(torch.device("cpu"))
    bench_x = torch.from_numpy(flat_segs[:60])  # 10 fenêtres de 60 s
    with torch.inference_mode():
        _ = model_cpu(bench_x[:6])  # warm-up
        t_cpu0 = time.perf_counter()
        _ = model_cpu(bench_x)
    cpu_forward_ms_per_window = (time.perf_counter() - t_cpu0) * 1000.0 / 10.0
    cpu_ms_per_window = prep_ms_per_window + cpu_forward_ms_per_window
    del model_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "n_params": n_params,
        "weight_size_kb": weight_size_kb,
        "prep_ms_per_window": prep_ms_per_window,
        "gpu_forward_ms_per_window": gpu_forward_ms_per_window,
        "gpu_ms_per_window": gpu_ms_per_window,
        "cpu_forward_ms_per_window": cpu_forward_ms_per_window,
        "cpu_ms_per_window": cpu_ms_per_window,
        "peak_vram_mb": peak_vram_mb,
        "n_subsegments": 6,
        "subsegment_sec": 10,
        "target_fs_hz": 125,
        "embedding_dim": 512,
        "device": str(device),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            embeddings=window_embs,
            info_json=np.array(json.dumps(info)),
        )

    meta_cols = [c for c in META_COLUMNS if c in features_df.columns]
    return EmbeddingExtractionBundle(
        embeddings=window_embs,
        meta=features_df[meta_cols].reset_index(drop=True),
        feature_names=[f"wrist_bvp_papagei_{i:03d}" for i in range(512)],
        model_name="PaPaGei-S",
        n_params=n_params,
        weight_size_kb=weight_size_kb,
        gpu_ms_per_window=gpu_ms_per_window,
        cpu_ms_per_window=cpu_ms_per_window,
        peak_vram_mb=peak_vram_mb,
        extra_info=info,
    )


# ---------------------------------------------------------------------------
# 3. Mantis-8M (ViT temporel pré-entraîné, Huawei Paris Noah's Ark Lab)
# ---------------------------------------------------------------------------

class _MantisConvolution(nn.Module):
    def __init__(self, kernel_size: int, out_channels: int, dilation: int = 1):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=1,
            padding=padding,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).transpose(1, 2)


class _MantisLinearEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.layer_norm = nn.LayerNorm(normalized_shape=output_dim, eps=1e-15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(self.linear(x))


class _MantisScalarEncoder(nn.Module):
    def __init__(self, k: float, hidden_dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.rand((1, hidden_dim), dtype=torch.float))
        self.b = nn.Parameter(torch.rand((1, hidden_dim), dtype=torch.float))
        self.k = k
        self.layer_norm = nn.LayerNorm(normalized_shape=hidden_dim, eps=1e-15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(x * self.w + self.k * self.b)


class _MantisMultiScaledScalarEncoder(nn.Module):
    def __init__(self, scales: list[float], hidden_dim: int, epsilon: float):
        super().__init__()
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float), persistent=False)
        self.epsilon = epsilon
        self.encoders = nn.ModuleList([_MantisScalarEncoder(k, hidden_dim) for k in scales])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.abs(
            1.0 / torch.log(torch.matmul(torch.abs(x), 1.0 / self.scales.reshape(1, -1)) + self.epsilon)
        )
        alpha = alpha / torch.sum(alpha, dim=-1, keepdim=True)
        alpha = torch.unsqueeze(alpha, dim=-1)
        y = torch.stack([enc(x) for enc in self.encoders], dim=-2)
        return torch.sum(y * alpha, dim=-2)


class _MantisTokenGeneratorUnit(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_patches: int,
        patch_window_size: int,
        scalar_scales: list[float] | None,
        hidden_dim_scalar_enc: int,
        epsilon_scalar_enc: float,
    ):
        super().__init__()
        self.num_patches = num_patches
        num_ts_feats = 2
        kernel_size = patch_window_size + 1 if patch_window_size % 2 == 0 else patch_window_size
        self.convs = nn.ModuleList([
            _MantisConvolution(kernel_size=kernel_size, out_channels=hidden_dim, dilation=1)
            for _ in range(num_ts_feats)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(normalized_shape=hidden_dim, eps=1e-5)
            for _ in range(num_ts_feats)
        ])

        if scalar_scales is None:
            scalar_scales = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]
        self.scalar_encoders = nn.ModuleList([
            _MantisMultiScaledScalarEncoder(scalar_scales, hidden_dim_scalar_enc, epsilon_scalar_enc)
            for _ in range(2)
        ])
        self.linear_encoder = _MantisLinearEncoder(
            hidden_dim_scalar_enc * 2 + hidden_dim * num_ts_feats,
            hidden_dim,
        )

    @staticmethod
    def _ts_scaler(x: torch.Tensor) -> torch.Tensor:
        return (x - torch.mean(x, dim=2, keepdim=True)) / (torch.std(x, dim=2, keepdim=True) + 1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_patched = x.reshape(x.shape[0], self.num_patches, -1)
            mean_patched = torch.mean(x_patched, dim=-1, keepdim=True)
            std_patched = torch.std(x_patched, dim=-1, keepdim=True)
            statistics = [mean_patched, std_patched]

        scalar_embeddings = [self.scalar_encoders[i](statistics[i]) for i in range(2)]

        with torch.no_grad():
            diff_x = F.pad(torch.diff(x, n=1, dim=2), (0, 1))

        ts_var_embeddings = [
            self.convs[0](self._ts_scaler(diff_x)),
            self.convs[1](self._ts_scaler(x)),
        ]

        patched = []
        for i, emb in enumerate(ts_var_embeddings):
            emb = self.layer_norms[i](emb)
            emb = emb.reshape(emb.shape[0], self.num_patches, -1, emb.shape[2]).mean(dim=2)
            patched.append(emb)

        x_embeddings = torch.cat([torch.cat(patched, dim=-1), torch.cat(scalar_embeddings, dim=-1)], dim=-1)
        return self.linear_encoder(x_embeddings)


class _MantisPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[: x.size(0)])


class _MantisPreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class _MantisFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _MantisAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = rearrange(torch.matmul(attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class _MantisTransformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _MantisPreNorm(dim, _MantisAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                _MantisPreNorm(dim, _MantisFeedForward(dim, mlp_dim, dropout=dropout)),
            ])
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class _MantisViTUnit(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_patches: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int,
        dropout: float,
    ):
        super().__init__()
        self.pos_encoder = _MantisPositionalEncoding(d_model=hidden_dim, dropout=dropout, max_len=num_patches + 1)
        self.cls_token = nn.Parameter(torch.randn(hidden_dim))
        self.transformer = _MantisTransformer(hidden_dim, depth, heads, dim_head, mlp_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        cls_tokens = repeat(self.cls_token, "d -> b d", b=b)
        x_embeddings, ps = pack([cls_tokens, x], "b * d")
        x_embeddings = self.pos_encoder(x_embeddings.transpose(0, 1)).transpose(0, 1)
        x_embeddings = self.transformer(x_embeddings)
        cls_tokens, _ = unpack(x_embeddings, ps, "b * d")
        return cls_tokens.reshape(b, -1)


class Mantis8M(nn.Module):
    """Architecture fidèle à `paris-noah/Mantis-8M` (poids `model.safetensors`)."""

    def __init__(
        self,
        seq_len: int = 512,
        hidden_dim: int = 256,
        num_patches: int = 32,
        scalar_scales: list[float] | None = None,
        hidden_dim_scalar_enc: int = 32,
        epsilon_scalar_enc: float = 1.1,
        transf_depth: int = 6,
        transf_num_heads: int = 8,
        transf_mlp_dim: int = 512,
        transf_dim_head: int = 128,
        transf_dropout: float = 0.1,
        pre_training: bool = False,
    ):
        super().__init__()
        if seq_len % num_patches != 0:
            raise ValueError("seq_len doit être un multiple de num_patches.")
        patch_window_size = seq_len // num_patches
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.pre_training = pre_training

        self.tokgen_unit = _MantisTokenGeneratorUnit(
            hidden_dim=hidden_dim,
            num_patches=num_patches,
            patch_window_size=patch_window_size,
            scalar_scales=scalar_scales,
            hidden_dim_scalar_enc=hidden_dim_scalar_enc,
            epsilon_scalar_enc=epsilon_scalar_enc,
        )
        self.vit_unit = _MantisViTUnit(
            hidden_dim=hidden_dim,
            num_patches=num_patches,
            depth=transf_depth,
            heads=transf_num_heads,
            mlp_dim=transf_mlp_dim,
            dim_head=transf_dim_head,
            dropout=transf_dropout,
        )
        self.prj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_emb = self.tokgen_unit(x)
        vit_out = self.vit_unit(x_emb)
        if self.pre_training:
            return self.prj(vit_out)
        return vit_out


def load_mantis_8m(model_dir: Path, device: torch.device) -> Mantis8M:
    """Charge `Mantis-8M` depuis `config.json` et `model.safetensors`."""
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model = Mantis8M(
        seq_len=cfg.get("seq_len", 512),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_patches=cfg.get("num_patches", 32),
        scalar_scales=cfg.get("scalar_scales", None),
        hidden_dim_scalar_enc=cfg.get("hidden_dim_scalar_enc", 32),
        epsilon_scalar_enc=cfg.get("epsilon_scalar_enc", 1.1),
        transf_depth=cfg.get("transf_depth", 6),
        transf_num_heads=cfg.get("transf_num_heads", 8),
        transf_mlp_dim=cfg.get("transf_mlp_dim", 512),
        transf_dim_head=cfg.get("transf_dim_head", 128),
        transf_dropout=cfg.get("transf_dropout", 0.1),
        pre_training=False,
    )
    state_dict = load_safetensors(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _resize_1d_to_512(sig: np.ndarray, target_len: int = 512) -> np.ndarray:
    """Redimensionne un signal 1D vers 512 échantillons (anti-aliasing si sous-échantillonnage)."""
    arr = np.asarray(sig, dtype=np.float64).reshape(-1)
    if len(arr) == target_len:
        return arr.astype(np.float32)
    if len(arr) > target_len:
        # Sous-échantillonnage spectral (filtre anti-repliement implicite)
        return scipy_signal.resample(arr, target_len).astype(np.float32)
    # Sur-échantillonnage linéaire pour signaux lents (EDA/TEMP à 4 Hz : 240 -> 512)
    x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def extract_mantis_embeddings(
    features_df: pd.DataFrame,
    data_dir: Path,
    model_dir: Path,
    *,
    device: torch.device,
    batch_size: int = 256,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> EmbeddingExtractionBundle:
    """Extrait les embeddings Mantis-8M (`256` dim. × 14 canaux) sur toutes les fenêtres WESAD.

    Canaux (ordre canonique) :
    - `chest` (8) : `acc_x, acc_y, acc_z, ecg, emg, eda, temp, resp`
    - `wrist` (6) : `acc_x, acc_y, acc_z, bvp, eda, temp`

    Les features générées sont nommées `<device>_<sensor>_mantis_<ch>_<dim>` afin de
    respecter strictement la convention de préfixes (`chest_*`, `wrist_*`) de `src/evaluation.py`.
    """
    all_channels = MANTIS_CHEST_CHANNELS + MANTIS_WRIST_CHANNELS
    n_channels = len(all_channels)

    def _make_feature_names(emb_dim: int = 256) -> list[str]:
        names: list[str] = []
        for ch in all_channels:
            sensor = CHANNEL_TO_SENSOR[ch]
            short_ch = ch.replace(f"{sensor}_", "") if ch.startswith(f"{sensor}_") else ch.split("_")[-1]
            for d in range(emb_dim):
                names.append(f"{sensor}_mantis_{short_ch}_{d:03d}")
        return names

    if cache_path is not None and cache_path.exists() and not force_recompute:
        cached = np.load(cache_path, allow_pickle=False)
        info = json.loads(str(cached["info_json"]))
        meta_cols = [c for c in META_COLUMNS if c in features_df.columns]
        embs = cached["embeddings"].astype(np.float32)  # (n_windows, 14 * 256)
        return EmbeddingExtractionBundle(
            embeddings=embs,
            meta=features_df[meta_cols].reset_index(drop=True),
            feature_names=_make_feature_names(256),
            model_name="Mantis-8M",
            n_params=int(info["n_params"]),
            weight_size_kb=float(info["weight_size_kb"]),
            gpu_ms_per_window=float(info["gpu_ms_per_channel"]),
            cpu_ms_per_window=float(info["cpu_ms_per_channel"]),
            peak_vram_mb=float(info["peak_vram_mb"]),
            extra_info=info,
        )

    model = load_mantis_8m(model_dir, device)
    n_params = count_parameters(model)
    weight_size_kb = (model_dir / "model.safetensors").stat().st_size / 1024.0

    n_windows = len(features_df)
    all_series = np.zeros((n_windows, n_channels, 512), dtype=np.float32)

    prep_time_s = 0.0
    for subject, grp in features_df.groupby("subject", sort=False):
        pkl_path = data_dir / str(subject) / f"{subject}.pkl"
        with open(pkl_path, "rb") as f:
            subj_data = pickle.load(f, encoding="latin1")
        chest = subj_data["signal"]["chest"]
        wrist = subj_data["signal"]["wrist"]

        chest_acc = np.asarray(chest["ACC"], dtype=np.float64)
        chest_ecg = np.asarray(chest["ECG"], dtype=np.float64).reshape(-1)
        chest_emg = np.asarray(chest["EMG"], dtype=np.float64).reshape(-1)
        chest_eda = np.asarray(chest["EDA"], dtype=np.float64).reshape(-1)
        chest_temp = np.asarray(chest["Temp"], dtype=np.float64).reshape(-1)
        chest_resp = np.asarray(chest["Resp"], dtype=np.float64).reshape(-1)

        wrist_acc = np.asarray(wrist["ACC"], dtype=np.float64) / WRIST_ACC_SCALE
        wrist_bvp = np.asarray(wrist["BVP"], dtype=np.float64).reshape(-1)
        wrist_eda = np.asarray(wrist["EDA"], dtype=np.float64).reshape(-1)
        wrist_temp = np.asarray(wrist["TEMP"], dtype=np.float64).reshape(-1)

        t_p0 = time.perf_counter()
        for idx, row in grp.iterrows():
            t0, t1 = int(row["t_start"]), int(row["t_end"])
            i = int(idx)
            c0, c1 = t0 * FS_CHEST, t1 * FS_CHEST
            wa0, wa1 = t0 * FS_WRIST["ACC"], t1 * FS_WRIST["ACC"]
            wb0, wb1 = t0 * FS_WRIST["BVP"], t1 * FS_WRIST["BVP"]
            we0, we1 = t0 * FS_WRIST["EDA"], t1 * FS_WRIST["EDA"]
            wt0, wt1 = t0 * FS_WRIST["TEMP"], t1 * FS_WRIST["TEMP"]

            # 8 canaux poitrine
            all_series[i, 0] = _resize_1d_to_512(chest_acc[c0:c1, 0])
            all_series[i, 1] = _resize_1d_to_512(chest_acc[c0:c1, 1])
            all_series[i, 2] = _resize_1d_to_512(chest_acc[c0:c1, 2])
            all_series[i, 3] = _resize_1d_to_512(chest_ecg[c0:c1])
            all_series[i, 4] = _resize_1d_to_512(chest_emg[c0:c1])
            all_series[i, 5] = _resize_1d_to_512(chest_eda[c0:c1])
            all_series[i, 6] = _resize_1d_to_512(chest_temp[c0:c1])
            all_series[i, 7] = _resize_1d_to_512(chest_resp[c0:c1])

            # 6 canaux poignet
            all_series[i, 8] = _resize_1d_to_512(wrist_acc[wa0:wa1, 0])
            all_series[i, 9] = _resize_1d_to_512(wrist_acc[wa0:wa1, 1])
            all_series[i, 10] = _resize_1d_to_512(wrist_acc[wa0:wa1, 2])
            all_series[i, 11] = _resize_1d_to_512(wrist_bvp[wb0:wb1])
            all_series[i, 12] = _resize_1d_to_512(wrist_eda[we0:we1])
            all_series[i, 13] = _resize_1d_to_512(wrist_temp[wt0:wt1])
        prep_time_s += time.perf_counter() - t_p0

        del subj_data
        gc.collect()
    prep_ms_per_channel = prep_time_s * 1000.0 / (n_windows * n_channels)

    # Inférence GPU sur tous les canaux aplatis (n_windows * 14, 1, 512)
    flat_series = all_series.reshape(n_windows * n_channels, 1, 512)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            _ = model(torch.from_numpy(flat_series[:16]).to(device))
        torch.cuda.synchronize(device)

    embs_flat: list[np.ndarray] = []
    t_gpu0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(flat_series), batch_size):
            batch = torch.from_numpy(flat_series[start : start + batch_size]).to(device)
            embs_flat.append(model(batch).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_vram_mb = 0.0
    gpu_forward_ms_per_channel = (time.perf_counter() - t_gpu0) * 1000.0 / len(flat_series)
    gpu_ms_per_channel = prep_ms_per_channel + gpu_forward_ms_per_channel

    embs_reshaped = np.concatenate(embs_flat, axis=0).reshape(n_windows, n_channels * 256).astype(np.float32)

    # Benchmark CPU sur 60 canaux (équivalent 10 fenêtres poignet)
    model_cpu = model.to(torch.device("cpu"))
    bench_x = torch.from_numpy(flat_series[:60])
    with torch.inference_mode():
        _ = model_cpu(bench_x[:6])
        t_cpu0 = time.perf_counter()
        _ = model_cpu(bench_x)
    cpu_forward_ms_per_channel = (time.perf_counter() - t_cpu0) * 1000.0 / 60.0
    cpu_ms_per_channel = prep_ms_per_channel + cpu_forward_ms_per_channel
    del model_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "n_params": n_params,
        "weight_size_kb": weight_size_kb,
        "prep_ms_per_channel": prep_ms_per_channel,
        "gpu_forward_ms_per_channel": gpu_forward_ms_per_channel,
        "gpu_ms_per_channel": gpu_ms_per_channel,
        "cpu_forward_ms_per_channel": cpu_forward_ms_per_channel,
        "cpu_ms_per_channel": cpu_ms_per_channel,
        "gpu_ms_per_window_chest": gpu_ms_per_channel * len(MANTIS_CHEST_CHANNELS),
        "gpu_ms_per_window_wrist": gpu_ms_per_channel * len(MANTIS_WRIST_CHANNELS),
        "gpu_ms_per_window_both": gpu_ms_per_channel * n_channels,
        "cpu_ms_per_window_chest": cpu_ms_per_channel * len(MANTIS_CHEST_CHANNELS),
        "cpu_ms_per_window_wrist": cpu_ms_per_channel * len(MANTIS_WRIST_CHANNELS),
        "cpu_ms_per_window_both": cpu_ms_per_channel * n_channels,
        "peak_vram_mb": peak_vram_mb,
        "seq_len": 512,
        "embedding_dim_per_channel": 256,
        "n_channels_chest": len(MANTIS_CHEST_CHANNELS),
        "n_channels_wrist": len(MANTIS_WRIST_CHANNELS),
        "device": str(device),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            embeddings=embs_reshaped,
            info_json=np.array(json.dumps(info)),
        )

    meta_cols = [c for c in META_COLUMNS if c in features_df.columns]
    return EmbeddingExtractionBundle(
        embeddings=embs_reshaped,
        meta=features_df[meta_cols].reset_index(drop=True),
        feature_names=_make_feature_names(256),
        model_name="Mantis-8M",
        n_params=n_params,
        weight_size_kb=weight_size_kb,
        gpu_ms_per_window=gpu_ms_per_channel,
        cpu_ms_per_window=cpu_ms_per_channel,
        peak_vram_mb=peak_vram_mb,
        extra_info=info,
    )


# ---------------------------------------------------------------------------
# Helpers d'intégration avec src/evaluation.py (alignement + coût bout-en-bout)
# ---------------------------------------------------------------------------

def build_embedding_dataframe(
    bundle: EmbeddingExtractionBundle,
) -> pd.DataFrame:
    """Construit un DataFrame compatible avec `load_dataset(df=...)` de `src/evaluation.py`."""
    emb_df = pd.DataFrame(bundle.embeddings, columns=bundle.feature_names)
    return pd.concat([bundle.meta.reset_index(drop=True), emb_df], axis=1)


def add_encoder_cost_to_result(
    result: LOSOResult,
    *,
    encoder_ms_per_window: float,
    encoder_size_kb: float,
    encoder_cpu_ms_per_window: float | None = None,
    n_params: int | None = None,
    peak_vram_mb: float | None = None,
) -> LOSOResult:
    """Ajoute le coût réel de l'encodeur figé au `LOSOResult` du *linear probe*.

    Cela garantit que `inference_ms_per_window` et `model_size_kb` dans
    `outputs/results/palier4_*_summary.csv` reflètent le coût complet de déploiement
    (encodeur de fondation + sonde linéaire), pour une comparaison honnête sur le
    front de Pareto avec les Paliers 1 à 3.
    """
    probe_ms = result.inference_ms_per_window_mean
    probe_kb = result.model_size_kb_mean

    result.inference_ms_per_window_mean = probe_ms + encoder_ms_per_window
    result.model_size_kb_mean = probe_kb + encoder_size_kb
    result.per_subject["inference_ms_per_window"] = (
        result.per_subject["inference_ms_per_window"] + encoder_ms_per_window
    )
    result.per_subject["model_size_kb"] = (
        result.per_subject["model_size_kb"] + encoder_size_kb
    )
    result.extra_metadata.update({
        "probe_ms_per_window": probe_ms,
        "encoder_gpu_ms_per_window": encoder_ms_per_window,
        "encoder_cpu_ms_per_window": encoder_cpu_ms_per_window,
        "probe_size_kb": probe_kb,
        "encoder_size_kb": encoder_size_kb,
        "n_params": n_params,
        "peak_vram_mb": peak_vram_mb,
    })
    return result


# Ré-exports XAI, nested linear probe & traçabilité (définis dans src/foundation_xai.py)
from src.foundation_xai import (  # noqa: E402, F401
    NestedGroupLogisticRegression,
    compute_loso_lr_ante_hoc_importance,
    compute_loso_permutation_importance,
    compute_mantis_channel_probe_norms,
    feature_to_sensor,
    get_nested_probe_coefs,
    get_nested_probe_history,
    make_nested_linear_probe,
    save_figure_multiformat,
    save_hyperparams_traceability,
    summarize_nested_probe_stability,
)

