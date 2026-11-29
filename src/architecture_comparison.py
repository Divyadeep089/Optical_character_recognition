"""Alternative architecture benchmark & CSV comparison table generator (Week 9)."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config import DATASET_DIR, GROUND_TRUTH_DIR
from src.logger import get_logger
from src.recognition_evaluator import (
    evaluate_on_week4_benchmark,
    evaluate_recognizer_on_dataset,
    load_recognition_predictor_for_eval,
)


logger = get_logger("architecture_comparison")


def evaluate_alternative_architecture(
    candidates: Sequence[str] = ("vitstr_small", "parseq"),
    val_img_dir: Path = DATASET_DIR / "reco_train_data" / "val" / "images",
    val_label_path: Path = DATASET_DIR / "reco_train_data" / "val" / "labels.json",
    week4_gt_path: Path = GROUND_TRUTH_DIR / "week4_30word_gt.json",
    prefer_gpu: bool = True,
) -> Optional[Dict[str, Any]]:
    """Try evaluating one pretrained alternative recognition architecture (ViTSTR-Small or PARSeq)."""
    for arch in candidates:
        try:
            logger.info("Loading pretrained alternative architecture: %s ...", arch)
            predictor, meta = load_recognition_predictor_for_eval(
                arch=arch,
                checkpoint_path=None,
                batch_size=64,
                prefer_gpu=prefer_gpu,
            )
            val_eval = evaluate_recognizer_on_dataset(
                predictor=predictor,
                model_name=f"pretrained_{arch}",
                model_meta=meta,
                img_dir=val_img_dir,
                labels_path=val_label_path,
            )
            w4_eval = evaluate_on_week4_benchmark(
                predictor=predictor,
                model_name=f"pretrained_{arch}",
                model_meta=meta,
                gt_manifest_path=week4_gt_path,
            )
            return {
                "arch": arch,
                "val_eval": val_eval,
                "week4_eval": w4_eval,
            }
        except Exception as exc:
            logger.warning("Alternative architecture '%s' unavailable: %s", arch, exc)
    return None


def export_recognition_comparison_csv(
    rows: Sequence[Dict[str, Any]],
    csv_path: Path,
) -> Path:
    """Save recognition comparison metrics across models & benchmarks into CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_name",
        "dataset",
        "samples_evaluated",
        "cer",
        "wer",
        "recognition_accuracy",
        "exact_matches",
        "mean_confidence",
        "avg_inference_ms_per_crop",
        "model_size_mb",
        "total_parameters",
    ]
    cleaned_rows: List[Dict[str, Any]] = []
    for r in rows:
        cleaned_rows.append({k: r.get(k, "") for k in fieldnames})

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    logger.info("Saved recognition comparison CSV to %s", csv_path)
    return csv_path
