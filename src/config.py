"""Centralized project configuration, paths, and compute device utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


# Resolve project root relative to src/config.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Core project directories matching the required project layout
INPUT_DIR = PROJECT_ROOT / "input_documents"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WORD_CROPS_DIR = PROJECT_ROOT / "word_crops"

DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_RAW_DIR = DATASET_DIR / "raw"
DATASET_TRAIN_DIR = DATASET_DIR / "train"
DATASET_VAL_DIR = DATASET_DIR / "val"

GROUND_TRUTH_DIR = PROJECT_ROOT / "ground_truth"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DETECTION_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "detection"
RECOGNITION_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "recognition"

DEMO_DIR = PROJECT_ROOT / "demo"
TESTS_DIR = PROJECT_ROOT / "tests"
REPORTS_DIR = PROJECT_ROOT / "reports"

REQUIRED_DIRECTORIES = (
    INPUT_DIR,
    OUTPUT_DIR,
    WORD_CROPS_DIR,
    DATASET_RAW_DIR,
    DATASET_TRAIN_DIR,
    DATASET_VAL_DIR,
    GROUND_TRUTH_DIR,
    DETECTION_CHECKPOINTS_DIR,
    RECOGNITION_CHECKPOINTS_DIR,
    DEMO_DIR,
    TESTS_DIR,
    REPORTS_DIR,
)


@dataclass(frozen=True)
class ComputeDeviceInfo:
    """Summary of the selected PyTorch compute device."""

    device_type: str
    device_name: str
    cuda_available: bool
    vram_gb: float | None = None


def ensure_project_directories() -> list[Path]:
    """Create all expected project directories if they do not already exist."""
    for directory in REQUIRED_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
    return list(REQUIRED_DIRECTORIES)


def get_compute_device(prefer_gpu: bool = True) -> ComputeDeviceInfo:
    """Select GPU when available and requested, otherwise fall back cleanly to CPU."""
    import torch

    cuda_available = torch.cuda.is_available()
    if prefer_gpu and cuda_available:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        return ComputeDeviceInfo(
            device_type="cuda",
            device_name=props.name,
            cuda_available=True,
            vram_gb=vram_gb,
        )

    return ComputeDeviceInfo(
        device_type="cpu",
        device_name="CPU",
        cuda_available=cuda_available,
        vram_gb=None,
    )


def get_project_paths() -> Dict[str, Path]:
    """Return a dictionary of all named project directories."""
    return {
        "project_root": PROJECT_ROOT,
        "input_documents": INPUT_DIR,
        "outputs": OUTPUT_DIR,
        "word_crops": WORD_CROPS_DIR,
        "dataset_raw": DATASET_RAW_DIR,
        "dataset_train": DATASET_TRAIN_DIR,
        "dataset_val": DATASET_VAL_DIR,
        "ground_truth": GROUND_TRUTH_DIR,
        "checkpoints_detection": DETECTION_CHECKPOINTS_DIR,
        "checkpoints_recognition": RECOGNITION_CHECKPOINTS_DIR,
        "demo": DEMO_DIR,
        "tests": TESTS_DIR,
        "reports": REPORTS_DIR,
    }
