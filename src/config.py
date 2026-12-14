"""Centralized scientific configuration, paths, and determinism rules."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# Single source of truth for all randomness and thread count.
PRIMARY_SEED: int = 0
SEEDS: tuple[int, ...] = (0, 1, 2)
NUM_THREADS: int = 4

# Canonical repository and immutable reference artifact paths.
NEXTGEN_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = NEXTGEN_ROOT.parent
DATA_ROOT: Path = Path(os.environ.get("NEXTGEN_DATA_ROOT", str(WORKSPACE_ROOT / "data")))
NEXTGEN_MANIFEST_DIR: Path = NEXTGEN_ROOT / "data_manifests"
REFERENCE_REPO_ROOT: Path = Path(os.environ.get("NEXTGEN_REF_REPO", str(WORKSPACE_ROOT / "ACD-CLIP-Plus")))
HUB_DIR: Path = Path(os.environ.get("NEXTGEN_HUB_DIR", str(REFERENCE_REPO_ROOT / "dataset" / "hub")))
CLIP_CKPT_PATH: Path = Path(
    os.environ.get("NEXTGEN_CLIP_CKPT", str(WORKSPACE_ROOT / "thesis-v1.0.2" / "model" / "ViT-L-14-336px.pt"))
)
CLIP_SHA256: str = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"

# Exact image_path entries inspected in scripts/run_phase1a_forensics.py (44 exploratory images).
# Confirmatory Medical-6 evaluation reports BOTH Full Protocol (N=9,005) AND Holdout excluding these IDs (N=8,961).
PHASE1A_EXPLORATORY_IMAGE_IDS: dict[str, tuple[str, ...]] = {
    "Liver": (
        "good/img/10_365.png",
        "good/img/3_331.png",
        "good/img/3_380.png",
        "good/img/5_403.png",
        "good/img/6_411.png",
        "good/img/8_437.png",
        "ungood/img/6_381.png",
        "ungood/img/7_373.png",
        "ungood/img/7_389.png",
        "ungood/img/8_367.png",
        "ungood/img/9_394.png",
        "ungood/img/9_482.png",
    ),
    "Retina": (
        "good/img/10_22.png",
        "good/img/13_6.png",
        "good/img/14_14.png",
        "good/img/1_107.png",
        "good/img/2_6.png",
        "good/img/7_125.png",
        "ungood/img/3_76.png",
        "ungood/img/4_84.png",
        "ungood/img/5_108.png",
        "ungood/img/5_89.png",
        "ungood/img/8_94.png",
        "ungood/img/9_73.png",
    ),
    "Brain": (
        "good/img/00026_99.png",
        "good/img/00485_99.png",
        "good/img/00524_99.png",
        "good/img/00806_62.png",
        "good/img/01094_60.png",
        "good/img/01382_97.png",
        "Ungood/img/01070_68.png",
        "Ungood/img/01195_84.png",
        "Ungood/img/01223_92.png",
        "Ungood/img/01338_76.png",
        "Ungood/img/01565_76.png",
        "Ungood/img/01639_84.png",
    ),
    "Colon_colonDB": (
        "images/104.png",
        "images/112.png",
        "images/124.png",
        "images/190.png",
        "images/203.png",
        "images/271.png",
        "images/313.png",
        "images/42.png",
    ),
}

# Dataset role partitions (Zero-Data-Loss Cross-Industrial Dev + Locked Medical-6 Test).
SOURCE_DATASETS: tuple[str, ...] = ("VisA", "MVTec")
CROSS_INDUSTRIAL_DEV: dict[str, str] = {
    "VisA": "MVTec",
    "MVTec": "VisA",
}
MEDICAL_6_LOCKED_TEST: tuple[str, ...] = (
    "Brain",
    "Liver",
    "Retina",
    "Colon_clinicDB",
    "Colon_colonDB",
    "Colon_Kvasir",
)
MEDICAL_3_IMAGE_TEST: tuple[str, ...] = ("Brain", "Liver", "Retina")
INDUSTRIAL_EXTRA_TEST: tuple[str, ...] = ("BTAD", "MPDD", "RSDD")

# Locked architectural & evaluation defaults.
IMG_SIZE: int = 518
PATCH_GRID: int = 37
NUM_PATCHES: int = PATCH_GRID * PATCH_GRID  # 1369
E_STAR_DEFAULT: int = 15
EVALUATOR_MODE: str = "benchmark_exact"
METRIC_THRESHOLDS = None
PIXEL_STRIDE: int = 1
BOOTSTRAP_RESAMPLES: int = 2000
DEFAULT_PRUNING_LAYERS: tuple[int, int] = (16, 20)
DEFAULT_KEEP_RATIOS: tuple[float, float] = (1.0, 1.0)
TTA_START_EPOCH_DEFAULT: int = 11
SINK_RATIO_THRESHOLD: float = 4.5
SINK_NEIGHBOR_RATIO_THRESHOLD: float = 1.8
SINK_MAX_COS_INCOHERENCE: float = 0.45
SINK_MAX_NBR_COS_INCOHERENCE: float = 0.65
SINK_EXTREME_NORM_RATIO: float = 10.0
DEFAULT_N_BG_CLUSTERS: int = 4
DEFAULT_BG_CLUSTER_MODE: str = "spherical_kmeans"
SINK_MAX_COUNT: int = 24
PARAM_REDUCTION_MIN_X: float = 5.0
PRE_REGISTERED_ABLATION_ARMS: tuple[str, ...] = (
    "A1_subspace",
    "A2_protocops",
    "A3a_sink_sparse_noprop",
    "A3_sink_sparse",
    "A4_dual_kernel",
    "A5a_patch_ms",
    "A5_full",
)


def seed_everything(seed: int = PRIMARY_SEED, num_threads: int = NUM_THREADS) -> None:
    """Apply deterministic seed and thread configuration across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.set_num_threads(int(num_threads))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def native_bf16_supported(device: torch.device | str | None = None) -> bool:
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(dev)[0] < 8:
        return False
    if dev.index is None or dev.index == torch.cuda.current_device():
        return torch.cuda.is_bf16_supported()
    with torch.cuda.device(dev):
        return torch.cuda.is_bf16_supported()


def configure_cuda_precision(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
