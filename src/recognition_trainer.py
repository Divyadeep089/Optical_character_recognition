"""Dataset validation and resumable PyTorch + docTR CRNN fine-tuning (Week 9)."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from doctr import transforms as T
from doctr.datasets import RecognitionDataset
from doctr.models import crnn_vgg16_bn
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2 as TV2

from src.config import (
    DATASET_DIR,
    RECOGNITION_CHECKPOINTS_DIR,
    ComputeDeviceInfo,
    ensure_project_directories,
    get_compute_device,
)
from src.logger import get_logger


logger = get_logger("recognition_trainer")


@dataclass
class CRNNTrainingConfig:
    """Hyperparameters and time-budget configuration for fine-tuning crnn_vgg16_bn."""

    train_img_dir: Path = DATASET_DIR / "reco_train_data" / "train" / "images"
    train_label_path: Path = DATASET_DIR / "reco_train_data" / "train" / "labels.json"
    val_img_dir: Path = DATASET_DIR / "reco_train_data" / "val" / "images"
    val_label_path: Path = DATASET_DIR / "reco_train_data" / "val" / "labels.json"
    checkpoint_dir: Path = RECOGNITION_CHECKPOINTS_DIR
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 2
    grad_clip_norm: float = 5.0
    prefer_gpu: bool = True
    num_workers: int = 0
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    time_budget_seconds: float = 420.0
    resume: bool = False
    seed: int = 42


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_gpu_environment(prefer_gpu: bool = True) -> ComputeDeviceInfo:
    """Verify CUDA availability and log the active compute device."""
    info = get_compute_device(prefer_gpu=prefer_gpu)
    if info.cuda_available and info.device_type == "cuda":
        logger.info("CUDA GPU detected: %s (%.2f GB VRAM)", info.device_name, info.vram_gb or 0.0)
    else:
        logger.warning("CUDA GPU unavailable or disabled; running on %s.", info.device_name)
    return info


def validate_recognition_dataset(
    train_img_dir: Path = DATASET_DIR / "reco_train_data" / "train" / "images",
    train_label_path: Path = DATASET_DIR / "reco_train_data" / "train" / "labels.json",
    val_img_dir: Path = DATASET_DIR / "reco_train_data" / "val" / "images",
    val_label_path: Path = DATASET_DIR / "reco_train_data" / "val" / "labels.json",
    model_vocab: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate image-text pairs, corruption, and character vocabulary coverage."""
    if model_vocab is None:
        ref_model = crnn_vgg16_bn(pretrained=False, pretrained_backbone=False)
        model_vocab = str(ref_model.vocab)

    split_reports: Dict[str, Any] = {}
    char_sets: Dict[str, set[str]] = {"train": set(), "val": set()}

    for split_name, img_dir, lbl_path in (
        ("train", train_img_dir, train_label_path),
        ("val", val_img_dir, val_label_path),
    ):
        if not lbl_path.exists():
            raise FileNotFoundError(f"Labels JSON missing for {split_name}: {lbl_path}")
        labels: Dict[str, str] = json.loads(lbl_path.read_text(encoding="utf-8"))

        missing_images: List[str] = []
        corrupted_images: List[str] = []
        empty_labels: List[str] = []
        oov_chars: set[str] = set()
        valid_pairs = 0

        for img_name, text in labels.items():
            img_path = img_dir / img_name
            if not img_path.exists():
                missing_images.append(img_name)
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception:
                corrupted_images.append(img_name)
                continue

            text_str = str(text)
            if not text_str.strip():
                empty_labels.append(img_name)
                continue

            for ch in text_str:
                char_sets[split_name].add(ch)
                if ch not in model_vocab:
                    oov_chars.add(ch)
            valid_pairs += 1

        split_reports[split_name] = {
            "total_labels": len(labels),
            "valid_pairs": valid_pairs,
            "missing_images_count": len(missing_images),
            "corrupted_images_count": len(corrupted_images),
            "empty_labels_count": len(empty_labels),
            "unique_chars_count": len(char_sets[split_name]),
            "oov_chars_vs_crnn_vocab": sorted(oov_chars),
        }

    unseen_val_chars = sorted(char_sets["val"] - char_sets["train"])
    is_valid = (
        split_reports["train"]["valid_pairs"] > 0
        and split_reports["val"]["valid_pairs"] > 0
        and split_reports["train"]["missing_images_count"] == 0
        and split_reports["val"]["missing_images_count"] == 0
        and split_reports["train"]["corrupted_images_count"] == 0
        and split_reports["val"]["corrupted_images_count"] == 0
        and len(split_reports["train"]["oov_chars_vs_crnn_vocab"]) == 0
        and len(split_reports["val"]["oov_chars_vs_crnn_vocab"]) == 0
    )

    report = {
        "dataset_valid": is_valid,
        "crnn_vocab_size": len(model_vocab),
        "train": split_reports["train"],
        "val": split_reports["val"],
        "val_chars_missing_from_train": unseen_val_chars,
        "all_val_chars_covered_by_train": len(unseen_val_chars) == 0,
    }
    logger.info(
        "Dataset validation: valid=%s | train=%d, val=%d | val_chars_unseen_in_train=%s",
        is_valid,
        split_reports["train"]["valid_pairs"],
        split_reports["val"]["valid_pairs"],
        unseen_val_chars,
    )
    return report


def build_recognition_dataloaders(
    cfg: CRNNTrainingConfig,
    input_hw: Tuple[int, int],
    model_mean: Tuple[float, float, float],
    model_std: Tuple[float, float, float],
    batch_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Create train and validation RecognitionDataset loaders matching crnn_vgg16_bn."""
    bs = batch_size or cfg.batch_size
    train_transforms = T.SampleCompose(
        [
            T.Resize(input_hw, preserve_aspect_ratio=True, symmetric_pad=False),
            T.ImageTorchvisionTransform(TV2.ColorJitter(brightness=0.10, contrast=0.10)),
            T.ImageTorchvisionTransform(TV2.Normalize(mean=model_mean, std=model_std)),
        ]
    )
    val_transforms = T.SampleCompose(
        [
            T.Resize(input_hw, preserve_aspect_ratio=True, symmetric_pad=False),
            T.ImageTorchvisionTransform(TV2.Normalize(mean=model_mean, std=model_std)),
        ]
    )

    full_train = RecognitionDataset(
        img_folder=str(cfg.train_img_dir),
        labels_path=str(cfg.train_label_path),
        sample_transforms=train_transforms,
    )
    full_val = RecognitionDataset(
        img_folder=str(cfg.val_img_dir),
        labels_path=str(cfg.val_label_path),
        sample_transforms=val_transforms,
    )

    train_ds: Any = (
        Subset(full_train, list(range(min(cfg.max_train_samples, len(full_train)))))
        if cfg.max_train_samples is not None
        else full_train
    )
    val_ds: Any = (
        Subset(full_val, list(range(min(cfg.max_val_samples, len(full_val)))))
        if cfg.max_val_samples is not None
        else full_val
    )

    use_pin = cfg.prefer_gpu and torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=full_train.collate_fn,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=full_val.collate_fn,
        pin_memory=use_pin,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def _save_crnn_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    history: List[Dict[str, Any]],
    cfg: CRNNTrainingConfig,
) -> Path:
    """Persist CRNN weights, optimizer state, epoch, and history to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "crnn_vgg16_bn",
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "learning_rate": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )
    return path


@torch.no_grad()
def evaluate_crnn_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute mean CTC validation loss without updating model parameters."""
    model.eval()
    total_loss = 0.0
    valid_batches = 0
    for imgs, targets in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs, targets)
        loss = out["loss"]
        if torch.isfinite(loss):
            total_loss += float(loss.detach().item())
            valid_batches += 1
    return total_loss / max(1, valid_batches)


def train_crnn_model(
    cfg: CRNNTrainingConfig,
    run_name: str = "crnn_vgg16_bn",
) -> Dict[str, Any]:
    """Fine-tune pretrained crnn_vgg16_bn with epoch checkpoints and time-budget guard."""
    ensure_project_directories()
    set_seed(cfg.seed)
    device_info = check_gpu_environment(prefer_gpu=cfg.prefer_gpu)
    device = torch.device(device_info.device_type)

    model = crnn_vgg16_bn(pretrained=True).to(device)
    input_hw = (int(model.cfg["input_shape"][1]), int(model.cfg["input_shape"][2]))
    mean = tuple(float(v) for v in model.cfg["mean"])
    std = tuple(float(v) for v in model.cfg["std"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    latest_ckpt = cfg.checkpoint_dir / f"latest_{run_name}.pt"
    best_ckpt = cfg.checkpoint_dir / f"best_{run_name}.pt"
    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    if cfg.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        logger.info("Resumed '%s' from epoch %d (%s)", run_name, start_epoch - 1, latest_ckpt)

    active_batch_size = cfg.batch_size
    train_loader, val_loader, n_train, n_val = build_recognition_dataloaders(
        cfg, input_hw=input_hw, model_mean=mean, model_std=std, batch_size=active_batch_size
    )

    # Record epoch 0 baseline validation loss before weight updates when starting fresh
    initial_val_loss = evaluate_crnn_loss(model, val_loader, device) if start_epoch == 1 else None
    if initial_val_loss is not None:
        logger.info("[%s] Pretrained initial val_loss=%.4f", run_name, initial_val_loss)

    start_time = time.monotonic()
    interrupted_by_time_budget = False
    completed_epochs = start_epoch - 1

    for epoch in range(start_epoch, cfg.epochs + 1):
        elapsed = time.monotonic() - start_time
        if cfg.time_budget_seconds > 0 and elapsed >= cfg.time_budget_seconds:
            logger.warning(
                "[%s] Time budget (%.1fs) reached before epoch %d; stopping safely.",
                run_name,
                cfg.time_budget_seconds,
                epoch,
            )
            interrupted_by_time_budget = True
            break

        epoch_start = time.monotonic()
        # Automatic batch size backoff on CUDA OOM
        while True:
            try:
                model.train()
                running_loss = 0.0
                valid_batches = 0
                budget_hit_mid_epoch = False

                for imgs, targets in train_loader:
                    if cfg.time_budget_seconds > 0 and (time.monotonic() - start_time) >= cfg.time_budget_seconds:
                        budget_hit_mid_epoch = True
                        break

                    imgs = imgs.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    out = model(imgs, targets)
                    loss = out["loss"]
                    if not torch.isfinite(loss):
                        continue
                    loss.backward()
                    if cfg.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
                    optimizer.step()
                    running_loss += float(loss.detach().item())
                    valid_batches += 1

                if budget_hit_mid_epoch:
                    interrupted_by_time_budget = True
                    logger.warning(
                        "[%s] Time budget reached mid-epoch %d after %d batches; preserving previous completed checkpoints.",
                        run_name,
                        epoch,
                        valid_batches,
                    )
                    break

                tr_loss = running_loss / max(1, valid_batches)
                va_loss = evaluate_crnn_loss(model, val_loader, device)
                epoch_sec = time.monotonic() - epoch_start
                break

            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if active_batch_size <= 4:
                    raise
                active_batch_size = max(4, active_batch_size // 2)
                logger.warning("CUDA OOM encountered; reducing batch_size to %d.", active_batch_size)
                train_loader, val_loader, n_train, n_val = build_recognition_dataloaders(
                    cfg, input_hw=input_hw, model_mean=mean, model_std=std, batch_size=active_batch_size
                )

        if interrupted_by_time_budget:
            break

        completed_epochs = epoch
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "learning_rate": cfg.learning_rate,
                "batch_size": active_batch_size,
                "epoch_seconds": round(epoch_sec, 2),
            }
        )
        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | %.1fs",
            run_name,
            epoch,
            cfg.epochs,
            tr_loss,
            va_loss,
            epoch_sec,
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            _save_crnn_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=tr_loss,
                val_loss=va_loss,
                best_val_loss=best_val_loss,
                history=history,
                cfg=cfg,
            )

        # Save per-epoch archive (never delete previous checkpoints) + latest resumable checkpoint
        epoch_ckpt = cfg.checkpoint_dir / f"epoch_{epoch:02d}_{run_name}.pt"
        for ckpt_target in (epoch_ckpt, latest_ckpt):
            _save_crnn_checkpoint(
                ckpt_target,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=tr_loss,
                val_loss=va_loss,
                best_val_loss=best_val_loss,
                history=history,
                cfg=cfg,
            )

    total_elapsed = round(time.monotonic() - start_time, 2)
    return {
        "run_name": run_name,
        "arch": "crnn_vgg16_bn",
        "device": device_info.device_name,
        "device_type": device_info.device_type,
        "train_samples": n_train,
        "val_samples": n_val,
        "requested_epochs": cfg.epochs,
        "completed_epochs": completed_epochs,
        "completed_full_schedule": (completed_epochs == cfg.epochs) and not interrupted_by_time_budget,
        "interrupted_by_time_budget": interrupted_by_time_budget,
        "elapsed_seconds": total_elapsed,
        "initial_val_loss": round(initial_val_loss, 4) if initial_val_loss is not None else None,
        "best_val_loss": round(best_val_loss, 4) if best_val_loss < float("inf") else None,
        "final_batch_size": active_batch_size,
        "learning_rate": cfg.learning_rate,
        "history": history,
        "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
        "latest_checkpoint": str(latest_ckpt) if latest_ckpt.exists() else None,
    }
