"""PyTorch + docTR DBNet (db_resnet50) fine-tuning module for Week 8."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from doctr import transforms as T
from doctr.datasets import DetectionDataset
from doctr.models import db_resnet50, detection_predictor
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2 as TV2

from src.config import (
    DATASET_DIR,
    DETECTION_CHECKPOINTS_DIR,
    OUTPUT_DIR,
    ComputeDeviceInfo,
    ensure_project_directories,
    get_compute_device,
)
from src.logger import get_logger
from src.metrics import compute_f1, compute_precision, compute_recall, match_detection_boxes
from src.preprocessing import load_image


logger = get_logger("train_detection")


@dataclass
class DetectionTrainingConfig:
    """Hyperparameters and dataset paths for fine-tuning DBNet (db_resnet50)."""

    train_img_dir: Path = DATASET_DIR / "det_train_data" / "train" / "images"
    train_label_path: Path = DATASET_DIR / "det_train_data" / "train" / "labels.json"
    val_img_dir: Path = DATASET_DIR / "det_train_data" / "val" / "images"
    val_label_path: Path = DATASET_DIR / "det_train_data" / "val" / "labels.json"
    checkpoint_dir: Path = DETECTION_CHECKPOINTS_DIR
    batch_size: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 6
    input_size: Tuple[int, int] = (1024, 1024)
    grad_clip_norm: float = 5.0
    freeze_bn: bool = True
    prefer_gpu: bool = True
    num_workers: int = 0
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    seed: int = 42


@dataclass(frozen=True)
class EpochMetrics:
    """Recorded losses for one training + validation epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    learning_rate: float


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cpu_reduced_config(base_cfg: DetectionTrainingConfig) -> DetectionTrainingConfig:
    """Return a CPU-friendly reduced training configuration when GPU is unavailable."""
    return DetectionTrainingConfig(
        train_img_dir=base_cfg.train_img_dir,
        train_label_path=base_cfg.train_label_path,
        val_img_dir=base_cfg.val_img_dir,
        val_label_path=base_cfg.val_label_path,
        checkpoint_dir=base_cfg.checkpoint_dir,
        batch_size=2,
        learning_rate=base_cfg.learning_rate,
        weight_decay=base_cfg.weight_decay,
        epochs=min(base_cfg.epochs, 2),
        input_size=(512, 512),
        grad_clip_norm=base_cfg.grad_clip_norm,
        prefer_gpu=False,
        num_workers=0,
        max_train_samples=base_cfg.max_train_samples or 24,
        max_val_samples=base_cfg.max_val_samples or 8,
        seed=base_cfg.seed,
    )


def build_detection_dataloaders(
    cfg: DetectionTrainingConfig,
    model_mean: Tuple[float, float, float],
    model_std: Tuple[float, float, float],
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Create docTR DetectionDataset loaders with aspect-preserving resize & normalization."""
    train_transforms = T.SampleCompose(
        [
            T.Resize(cfg.input_size, preserve_aspect_ratio=True, symmetric_pad=True),
            T.ImageTorchvisionTransform(TV2.ColorJitter(brightness=0.12, contrast=0.12)),
            T.ImageTorchvisionTransform(TV2.Normalize(mean=model_mean, std=model_std)),
        ]
    )
    val_transforms = T.SampleCompose(
        [
            T.Resize(cfg.input_size, preserve_aspect_ratio=True, symmetric_pad=True),
            T.ImageTorchvisionTransform(TV2.Normalize(mean=model_mean, std=model_std)),
        ]
    )

    full_train_ds = DetectionDataset(
        img_folder=str(cfg.train_img_dir),
        label_path=str(cfg.train_label_path),
        sample_transforms=train_transforms,
    )
    full_val_ds = DetectionDataset(
        img_folder=str(cfg.val_img_dir),
        label_path=str(cfg.val_label_path),
        sample_transforms=val_transforms,
    )

    train_ds: Any = (
        Subset(full_train_ds, list(range(min(cfg.max_train_samples, len(full_train_ds)))))
        if cfg.max_train_samples is not None
        else full_train_ds
    )
    val_ds: Any = (
        Subset(full_val_ds, list(range(min(cfg.max_val_samples, len(full_val_ds)))))
        if cfg.max_val_samples is not None
        else full_val_ds
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=full_train_ds.collate_fn,
        pin_memory=(cfg.prefer_gpu and torch.cuda.is_available()),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=full_val_ds.collate_fn,
        pin_memory=(cfg.prefer_gpu and torch.cuda.is_available()),
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float = 5.0,
    freeze_bn: bool = True,
) -> float:
    """Run one DBNet training epoch and return mean batch loss."""
    model.train()
    if freeze_bn:
        # Keep pretrained BatchNorm running statistics stable under small batch sizes
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
    total_loss = 0.0
    valid_batches = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(images, targets)
        loss = out["loss"]
        if not torch.isfinite(loss):
            logger.warning("Encountered non-finite training loss (%s); skipping batch step.", loss.item())
            continue

        loss.backward()
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        total_loss += float(loss.detach().item())
        valid_batches += 1

    return total_loss / max(1, valid_batches)


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute DBNet validation loss across loader without updating weights."""
    model.eval()
    total_loss = 0.0
    valid_batches = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        out = model(images, targets)
        loss = out["loss"]
        if torch.isfinite(loss):
            total_loss += float(loss.detach().item())
            valid_batches += 1

    return total_loss / max(1, valid_batches)


def detect_overfitting(history: Sequence[EpochMetrics]) -> Dict[str, Any]:
    """Inspect training vs validation loss trajectories to diagnose overfitting."""
    if not history:
        return {
            "status": "no_history",
            "overfitting_detected": False,
            "best_epoch": 0,
            "best_val_loss": 0.0,
            "final_train_loss": 0.0,
            "final_val_loss": 0.0,
            "generalization_gap": 0.0,
            "val_loss_rebound": 0.0,
        }

    best_entry = min(history, key=lambda e: e.val_loss)
    first_entry = history[0]
    last_entry = history[-1]

    gap = last_entry.val_loss - last_entry.train_loss
    val_rebound = last_entry.val_loss - best_entry.val_loss
    train_improved = last_entry.train_loss < first_entry.train_loss

    if len(history) >= 2 and train_improved and val_rebound > 0.08 and gap > 0.15:
        status = "overfitting_detected"
        overfit_flag = True
    elif len(history) >= 2 and train_improved and val_rebound > 0.02:
        status = "mild_overfitting"
        overfit_flag = False
    else:
        status = "no_overfitting"
        overfit_flag = False

    return {
        "status": status,
        "overfitting_detected": overfit_flag,
        "best_epoch": best_entry.epoch,
        "best_val_loss": round(best_entry.val_loss, 4),
        "final_train_loss": round(last_entry.train_loss, 4),
        "final_val_loss": round(last_entry.val_loss, 4),
        "generalization_gap": round(gap, 4),
        "val_loss_rebound": round(val_rebound, 4),
    }


def save_detection_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    cfg: DetectionTrainingConfig,
) -> Path:
    """Save DBNet model weights and training metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "db_resnet50",
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "learning_rate": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "input_size": list(cfg.input_size),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )
    return path


def train_dbnet(
    cfg: DetectionTrainingConfig,
    run_name: str = "db_resnet50_finetune",
    save_best_as: Optional[str] = None,
) -> Dict[str, Any]:
    """Fine-tune pretrained db_resnet50 on Week 7 dataset and save checkpoints."""
    ensure_project_directories()
    set_reproducible_seed(cfg.seed)

    device_info: ComputeDeviceInfo = get_compute_device(prefer_gpu=cfg.prefer_gpu)
    effective_cfg = cfg
    cpu_fallback_used = False
    if device_info.device_type == "cpu" and cfg.prefer_gpu:
        logger.warning(
            "CUDA GPU unavailable; falling back to CPU with reduced input size/sample limits."
        )
        effective_cfg = get_cpu_reduced_config(cfg)
        cpu_fallback_used = True

    device = torch.device(device_info.device_type)
    model = db_resnet50(pretrained=True).to(device)
    model_mean = tuple(float(v) for v in model.cfg["mean"])
    model_std = tuple(float(v) for v in model.cfg["std"])

    train_loader, val_loader, n_train, n_val = build_detection_dataloaders(
        effective_cfg,
        model_mean=model_mean,
        model_std=model_std,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=effective_cfg.learning_rate,
        weight_decay=effective_cfg.weight_decay,
    )

    history: List[EpochMetrics] = []
    best_val_loss = float("inf")
    best_ckpt_name = save_best_as or f"best_{run_name}.pt"
    best_ckpt_path = effective_cfg.checkpoint_dir / best_ckpt_name
    last_ckpt_path = effective_cfg.checkpoint_dir / f"last_{run_name}.pt"

    logger.info(
        "Starting DBNet run '%s' on %s | train=%d, val=%d, batch=%d, lr=%g, epochs=%d",
        run_name,
        device_info.device_name,
        n_train,
        n_val,
        effective_cfg.batch_size,
        effective_cfg.learning_rate,
        effective_cfg.epochs,
    )

    for epoch in range(1, effective_cfg.epochs + 1):
        tr_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            grad_clip_norm=effective_cfg.grad_clip_norm,
            freeze_bn=effective_cfg.freeze_bn,
        )
        va_loss = validate_one_epoch(model, val_loader, device=device)
        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=round(tr_loss, 4),
            val_loss=round(va_loss, 4),
            learning_rate=effective_cfg.learning_rate,
        )
        history.append(metrics)

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f",
            run_name,
            epoch,
            effective_cfg.epochs,
            tr_loss,
            va_loss,
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            save_detection_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=tr_loss,
                val_loss=va_loss,
                cfg=effective_cfg,
            )

    if history:
        save_detection_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=history[-1].epoch,
            train_loss=history[-1].train_loss,
            val_loss=history[-1].val_loss,
            cfg=effective_cfg,
        )

    overfit_report = detect_overfitting(history)
    return {
        "run_name": run_name,
        "device": device_info.device_name,
        "device_type": device_info.device_type,
        "cpu_fallback_used": cpu_fallback_used,
        "train_samples": n_train,
        "val_samples": n_val,
        "config": {
            "batch_size": effective_cfg.batch_size,
            "learning_rate": effective_cfg.learning_rate,
            "epochs": effective_cfg.epochs,
            "input_size": list(effective_cfg.input_size),
        },
        "history": [asdict(h) for h in history],
        "overfitting_analysis": overfit_report,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
    }


def evaluate_detector_f1(
    checkpoint_path: Optional[Path],
    val_img_dir: Path = DATASET_DIR / "det_train_data" / "val" / "images",
    val_label_path: Path = DATASET_DIR / "det_train_data" / "val" / "labels.json",
    iou_threshold: float = 0.5,
    box_confidence_threshold: float = 0.3,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Evaluate pretrained or fine-tuned db_resnet50 using Week 6 IoU>=0.5 F1 metric."""
    device_info = get_compute_device(prefer_gpu=prefer_gpu)
    device = torch.device(device_info.device_type)

    if checkpoint_path is None:
        predictor = detection_predictor(arch="db_resnet50", pretrained=True)
        model_label = "pretrained_db_resnet50"
    else:
        predictor = detection_predictor(arch="db_resnet50", pretrained=False)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        predictor.model.load_state_dict(ckpt["model_state_dict"])
        model_label = f"finetuned ({Path(checkpoint_path).name})"

    predictor = predictor.to(device)
    predictor.eval()

    labels = json.loads(val_label_path.read_text(encoding="utf-8"))
    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious: List[float] = []
    per_doc: List[Dict[str, Any]] = []

    for img_name, meta in sorted(labels.items()):
        img_path = val_img_dir / img_name
        rgb = load_image(img_path)
        height, width = rgb.shape[:2]

        # Convert GT 4-point polygons (pixel-space in docTR labels.json, or normalized if <=1)
        gt_boxes: List[List[int]] = []
        polys = meta.get("polygons", [])
        is_normalized = bool(polys) and max(
            max(float(pt[0]), float(pt[1])) for poly in polys for pt in poly
        ) <= 1.0
        for poly in polys:
            xs = [pt[0] * width if is_normalized else pt[0] for pt in poly]
            ys = [pt[1] * height if is_normalized else pt[1] for pt in poly]
            gt_boxes.append([int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))])

        raw_out = predictor([rgb])[0]["words"]
        pred_boxes: List[List[int]] = []
        for row in raw_out:
            x1_n, y1_n, x2_n, y2_n, conf = (float(v) for v in row[:5])
            if conf < box_confidence_threshold:
                continue
            pred_boxes.append(
                [
                    int(round(max(0.0, min(1.0, x1_n)) * width)),
                    int(round(max(0.0, min(1.0, y1_n)) * height)),
                    int(round(max(0.0, min(1.0, x2_n)) * width)),
                    int(round(max(0.0, min(1.0, y2_n)) * height)),
                ]
            )

        match = match_detection_boxes(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        total_tp += match.tp
        total_fp += match.fp
        total_fn += match.fn
        matched_ious.extend(iou for _, _, iou in match.matched_pairs)
        per_doc.append(
            {
                "image_filename": img_name,
                "tp": match.tp,
                "fp": match.fp,
                "fn": match.fn,
                "precision": round(match.precision, 4),
                "recall": round(match.recall, 4),
                "f1": round(match.f1, 4),
            }
        )

    micro_p = compute_precision(total_tp, total_fp)
    micro_r = compute_recall(total_tp, total_fn)
    micro_f1 = compute_f1(micro_p, micro_r)
    mean_iou = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0

    return {
        "model": model_label,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "documents_evaluated": len(per_doc),
        "iou_threshold": iou_threshold,
        "box_confidence_threshold": box_confidence_threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(micro_p, 4),
        "recall": round(micro_r, 4),
        "f1": round(micro_f1, 4),
        "mean_matched_iou": round(mean_iou, 4),
        "per_document": per_doc,
    }
