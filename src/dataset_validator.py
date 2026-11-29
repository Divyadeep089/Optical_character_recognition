"""Comprehensive dataset and pseudo-label consistency validator (Week 5)."""

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image

from src.dataset_downloader import SUPPORTED_IMAGE_EXTS
from src.logger import get_logger


logger = get_logger("dataset_validator")


def validate_dataset_and_pseudo_labels(
    raw_dir: Path,
    inventory_result: Dict[str, Any],
    per_image_annotations: Sequence[Dict[str, Any]],
    failed_images: Sequence[Dict[str, Any]],
    by_image_dir: Path,
    confidence_report: Dict[str, Any],
    validation_report_path: Path,
    questionable_csv_path: Path,
) -> Dict[str, Any]:
    """Validate raw images, per-image JSONs, boxes, text, confidences, and consistency."""
    raw_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    raw_names = {p.name for p in raw_files}
    raw_by_stem = {p.stem: p for p in raw_files}

    missing_json_files: List[str] = []
    for p in raw_files:
        expected_json = by_image_dir / f"{p.stem}.json"
        if not expected_json.exists():
            missing_json_files.append(p.name)

    json_files = sorted(by_image_dir.glob("*.json")) if by_image_dir.exists() else []
    missing_image_files: List[str] = []
    for jf in json_files:
        if jf.stem not in raw_by_stem:
            missing_image_files.append(jf.name)

    invalid_bounding_boxes: List[Dict[str, Any]] = []
    invalid_confidence_scores: List[Dict[str, Any]] = []
    empty_recognized_text: List[Dict[str, Any]] = []
    consistency_errors: List[Dict[str, Any]] = []
    recognized_words_count = 0

    for doc in per_image_annotations:
        img_name = str(doc.get("image", ""))
        raw_path = raw_dir / img_name
        if img_name not in raw_names or not raw_path.exists():
            consistency_errors.append({"image": img_name, "error": "missing_raw_image"})
            continue

        with Image.open(raw_path) as im:
            actual_w, actual_h = im.size

        json_w = int(doc.get("image_width", -1))
        json_h = int(doc.get("image_height", -1))
        if json_w != actual_w or json_h != actual_h:
            consistency_errors.append(
                {
                    "image": img_name,
                    "error": "dimension_mismatch",
                    "raw_dims": [actual_w, actual_h],
                    "json_dims": [json_w, json_h],
                }
            )

        for idx, word in enumerate(doc.get("words", [])):
            recognized_words_count += 1
            text = str(word.get("text", ""))
            if not text.strip():
                empty_recognized_text.append({"image": img_name, "word_index": idx})

            conf = float(word.get("confidence", -1.0))
            if math.isnan(conf) or not (0.0 <= conf <= 1.0):
                invalid_confidence_scores.append(
                    {"image": img_name, "word_index": idx, "confidence": conf}
                )

            px_box = word.get("bbox_pixel", [])
            norm_box = word.get("bbox_normalized", [])
            px_valid = (
                isinstance(px_box, list)
                and len(px_box) == 4
                and 0 <= px_box[0] < px_box[2] <= actual_w
                and 0 <= px_box[1] < px_box[3] <= actual_h
            )
            norm_valid = (
                isinstance(norm_box, list)
                and len(norm_box) == 4
                and all(not math.isnan(float(v)) for v in norm_box)
                and 0.0 <= float(norm_box[0]) <= float(norm_box[2]) <= 1.0
                and 0.0 <= float(norm_box[1]) <= float(norm_box[3]) <= 1.0
            )
            if not (px_valid and norm_valid):
                invalid_bounding_boxes.append(
                    {
                        "image": img_name,
                        "word_index": idx,
                        "bbox_pixel": px_box,
                        "bbox_normalized": norm_box,
                    }
                )

    duplicate_images = list(inventory_result.get("duplicate_files", []))
    corrupt_images = list(inventory_result.get("invalid_images", []))

    validation_passed = (
        len(raw_files) > 0
        and len(failed_images) == 0
        and len(corrupt_images) == 0
        and len(missing_json_files) == 0
        and len(missing_image_files) == 0
        and len(invalid_bounding_boxes) == 0
        and len(invalid_confidence_scores) == 0
        and len(consistency_errors) == 0
    )

    report = {
        "validation_passed": validation_passed,
        "downloaded_images_count": len(raw_files),
        "valid_raw_images_count": int(inventory_result.get("valid_images", len(raw_files))),
        "corrupt_images_count": len(corrupt_images),
        "processed_images_count": len(per_image_annotations),
        "failed_images_count": len(failed_images),
        "recognized_words_count": recognized_words_count,
        "missing_json_files_count": len(missing_json_files),
        "missing_json_files": missing_json_files,
        "missing_image_files_count": len(missing_image_files),
        "missing_image_files": missing_image_files,
        "invalid_bounding_boxes_count": len(invalid_bounding_boxes),
        "invalid_bounding_boxes": invalid_bounding_boxes[:50],
        "empty_recognized_text_count": len(empty_recognized_text),
        "invalid_confidence_scores_count": len(invalid_confidence_scores),
        "duplicate_images_count": len(duplicate_images),
        "duplicate_images": duplicate_images,
        "image_annotation_consistency_errors_count": len(consistency_errors),
        "image_annotation_consistency_errors": consistency_errors,
        "failed_images": list(failed_images),
    }

    validation_report_path.parent.mkdir(parents=True, exist_ok=True)
    validation_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export CSV of failed or questionable documents for manual triage
    csv_rows: List[Dict[str, Any]] = []
    for fail in failed_images:
        csv_rows.append(
            {
                "image_filename": fail["image_filename"],
                "status": "failed",
                "word_count": 0,
                "mean_confidence": 0.0,
                "low_confidence_words": 0,
                "empty_text_words": 0,
                "reasons": fail.get("error", "ocr_failed"),
            }
        )
    for q in confidence_report.get("questionable_documents", []):
        csv_rows.append(
            {
                "image_filename": q["image_filename"],
                "status": "questionable",
                "word_count": q["word_count"],
                "mean_confidence": q["mean_confidence"],
                "low_confidence_words": q["low_confidence_words"],
                "empty_text_words": q["empty_text_words"],
                "reasons": "; ".join(q["reasons"]),
            }
        )

    questionable_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_filename",
        "status",
        "word_count",
        "mean_confidence",
        "low_confidence_words",
        "empty_text_words",
        "reasons",
    ]
    with questionable_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    logger.info(
        "Validation %s | downloaded=%d processed=%d failed=%d words=%d questionable_csv=%d",
        "PASSED" if validation_passed else "ISSUES_FOUND",
        len(raw_files),
        len(per_image_annotations),
        len(failed_images),
        recognized_words_count,
        len(csv_rows),
    )
    return report
