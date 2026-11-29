"""Stage Week 5 80:20 split and load real human-annotated FUNSD validation ground truth."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import zipfile

from PIL import Image

from src.config import (
    DATASET_DIR,
    DATASET_RAW_DIR,
    DATASET_TRAIN_DIR,
    DATASET_VAL_DIR,
    GROUND_TRUTH_DIR,
)
from src.dataset_downloader import RAW_METADATA_FILENAME
from src.dataset_prep import discover_raw_images, split_train_val_documents
from src.logger import get_logger


logger = get_logger("ground_truth_loader")


def _sort_words_reading_order(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order GT words top-to-bottom into horizontal lines, then left-to-right."""
    if not words:
        return []

    def y_center(w: Dict[str, Any]) -> float:
        b = w["bbox_pixel"]
        return (b[1] + b[3]) / 2.0

    heights = [max(1, w["bbox_pixel"][3] - w["bbox_pixel"][1]) for w in words]
    median_h = sorted(heights)[len(heights) // 2]
    line_tol = max(6.0, median_h * 0.6)

    sorted_y = sorted(words, key=lambda w: (y_center(w), w["bbox_pixel"][0]))
    lines: List[List[Dict[str, Any]]] = []
    for w in sorted_y:
        yc = y_center(w)
        if not lines:
            lines.append([w])
            continue
        prev_line_y = sum(y_center(item) for item in lines[-1]) / len(lines[-1])
        if abs(yc - prev_line_y) <= line_tol:
            lines[-1].append(w)
        else:
            lines.append([w])

    ordered: List[Dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda w: w["bbox_pixel"][0])
        ordered.extend(line)
    return ordered


def _extract_funsd_gt_for_member(
    zf: zipfile.ZipFile,
    source_reference: str,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Extract official FUNSD human-annotated word boxes & text from zip archive."""
    if "#" not in source_reference:
        return []
    img_member = source_reference.split("#", 1)[1]
    ann_member = img_member.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".json"
    if ann_member not in zf.namelist():
        return []

    payload = json.loads(zf.read(ann_member).decode("utf-8"))
    words: List[Dict[str, Any]] = []
    for entity in payload.get("form", []):
        for w in entity.get("words", []):
            text = str(w.get("text", "")).strip()
            box = w.get("box", [])
            if not text or len(box) != 4:
                continue
            x1 = max(0, min(width, int(box[0])))
            y1 = max(0, min(height, int(box[1])))
            x2 = max(0, min(width, int(box[2])))
            y2 = max(0, min(height, int(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            words.append(
                {
                    "text": text,
                    "bbox_pixel": [x1, y1, x2, y2],
                    "bbox_normalized": [
                        round(x1 / width, 4),
                        round(y1 / height, 4),
                        round(x2 / width, 4),
                        round(y2 / height, 4),
                    ],
                }
            )
    return _sort_words_reading_order(words)


def prepare_week5_validation_ground_truth(
    raw_dir: Path = DATASET_RAW_DIR,
    train_dir: Path = DATASET_TRAIN_DIR,
    val_dir: Path = DATASET_VAL_DIR,
    metadata_path: Path = DATASET_DIR / RAW_METADATA_FILENAME,
    funsd_zip_path: Path = DATASET_DIR / ".download_cache" / "funsd_dataset.zip",
    gt_dir: Path = GROUND_TRUTH_DIR,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Ensure 80:20 split is populated and extract official FUNSD ground truth for val."""
    raw_images = discover_raw_images(raw_dir)
    if not raw_images:
        raise FileNotFoundError(f"No raw images found in {raw_dir}")

    split_info = split_train_val_documents(
        raw_images,
        train_dir=train_dir,
        val_dir=val_dir,
        train_ratio=train_ratio,
        seed=seed,
        copy_files=True,
    )

    meta_lookup: Dict[str, Dict[str, Any]] = {}
    if metadata_path.exists():
        meta_lookup = json.loads(metadata_path.read_text(encoding="utf-8"))

    if not funsd_zip_path.exists():
        raise FileNotFoundError(f"FUNSD archive not found at {funsd_zip_path}")

    val_ground_truth: Dict[str, Any] = {}
    doctr_det_val: Dict[str, Any] = {}
    skipped_without_word_gt: List[str] = []

    with zipfile.ZipFile(funsd_zip_path, "r") as zf:
        for img_name in split_info["val_images"]:
            meta = meta_lookup.get(img_name, {})
            if meta.get("source_dataset") != "FUNSD":
                # Invoices dataset provides Donut key-value JSON without word bounding boxes
                skipped_without_word_gt.append(img_name)
                continue

            val_img_path = val_dir / img_name
            with Image.open(val_img_path) as im:
                width, height = im.size

            words = _extract_funsd_gt_for_member(
                zf=zf,
                source_reference=meta.get("source_reference", ""),
                width=width,
                height=height,
            )
            full_text = " ".join(w["text"] for w in words)

            val_ground_truth[img_name] = {
                "image_filename": img_name,
                "image_path": str(val_img_path),
                "source_dataset": "FUNSD",
                "width": width,
                "height": height,
                "word_count": len(words),
                "full_text": full_text,
                "words": words,
            }

            doctr_det_val[img_name] = {
                "img_dimensions": [height, width],
                "img_hash": meta.get("sha256", ""),
                "polygons": [
                    [
                        [w["bbox_normalized"][0], w["bbox_normalized"][1]],
                        [w["bbox_normalized"][2], w["bbox_normalized"][1]],
                        [w["bbox_normalized"][2], w["bbox_normalized"][3]],
                        [w["bbox_normalized"][0], w["bbox_normalized"][3]],
                    ]
                    for w in words
                ],
            }

    gt_dir.mkdir(parents=True, exist_ok=True)
    val_gt_path = gt_dir / "week6_val_ground_truth.json"
    val_gt_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "split_seed": seed,
                    "train_ratio": train_ratio,
                    "total_raw_images": split_info["total_images"],
                    "train_images_count": len(split_info["train_images"]),
                    "val_images_count": len(split_info["val_images"]),
                    "val_images_with_word_gt": len(val_ground_truth),
                    "val_images_without_word_gt": skipped_without_word_gt,
                    "ground_truth_source": "Official FUNSD human annotations (ICDAR 2019)",
                },
                "documents": val_ground_truth,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    det_val_path = gt_dir / "doctr_detection_val.json"
    det_val_path.write_text(json.dumps(doctr_det_val, indent=2), encoding="utf-8")

    logger.info(
        "Staged 80:20 split (%d train, %d val); extracted official FUNSD GT for %d val docs (%d skipped without word boxes).",
        len(split_info["train_images"]),
        len(split_info["val_images"]),
        len(val_ground_truth),
        len(skipped_without_word_gt),
    )

    return {
        "split_info": split_info,
        "val_gt_path": val_gt_path,
        "det_val_path": det_val_path,
        "val_ground_truth": val_ground_truth,
        "skipped_without_word_gt": skipped_without_word_gt,
    }


def prepare_corrected_ground_truth(
    raw_dir: Path = DATASET_RAW_DIR,
    train_dir: Path = DATASET_TRAIN_DIR,
    val_dir: Path = DATASET_VAL_DIR,
    metadata_path: Path = DATASET_DIR / RAW_METADATA_FILENAME,
    funsd_zip_path: Path = DATASET_DIR / ".download_cache" / "funsd_dataset.zip",
    output_path: Path = GROUND_TRUTH_DIR / "corrected_ground_truth.json",
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Path:
    """Export official human-annotated FUNSD ground truth for both train and val splits."""
    raw_images = discover_raw_images(raw_dir)
    if not raw_images:
        raise FileNotFoundError(f"No raw images found in {raw_dir}")

    split_info = split_train_val_documents(
        raw_images,
        train_dir=train_dir,
        val_dir=val_dir,
        train_ratio=train_ratio,
        seed=seed,
        copy_files=True,
    )

    meta_lookup: Dict[str, Dict[str, Any]] = {}
    if metadata_path.exists():
        meta_lookup = json.loads(metadata_path.read_text(encoding="utf-8"))

    if not funsd_zip_path.exists():
        raise FileNotFoundError(f"FUNSD archive not found at {funsd_zip_path}")

    documents: Dict[str, Any] = {}
    skipped_docs: List[str] = []

    with zipfile.ZipFile(funsd_zip_path, "r") as zf:
        for split_name, img_list, split_folder in (
            ("train", split_info["train_images"], train_dir),
            ("val", split_info["val_images"], val_dir),
        ):
            for img_name in img_list:
                meta = meta_lookup.get(img_name, {})
                if meta.get("source_dataset") != "FUNSD":
                    skipped_docs.append(img_name)
                    continue

                img_path = split_folder / img_name
                with Image.open(img_path) as im:
                    width, height = im.size

                words = _extract_funsd_gt_for_member(
                    zf=zf,
                    source_reference=meta.get("source_reference", ""),
                    width=width,
                    height=height,
                )
                documents[img_name] = {
                    "image_filename": img_name,
                    "image_path": str(img_path),
                    "split": split_name,
                    "annotation_status": "verified",
                    "source_dataset": "FUNSD",
                    "sha256": meta.get("sha256", ""),
                    "width": width,
                    "height": height,
                    "word_count": len(words),
                    "full_text": " ".join(w["text"] for w in words),
                    "words": words,
                }

    train_count = sum(1 for d in documents.values() if d["split"] == "train")
    val_count = sum(1 for d in documents.values() if d["split"] == "val")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "ground_truth_source": "Official FUNSD human annotations (ICDAR 2019)",
                    "annotation_status": "verified",
                    "split_seed": seed,
                    "train_ratio": train_ratio,
                    "total_documents": len(documents),
                    "train_documents": train_count,
                    "val_documents": val_count,
                    "skipped_without_word_gt": skipped_docs,
                },
                "documents": documents,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Exported corrected ground truth (%d train, %d val FUNSD docs) -> %s",
        train_count,
        val_count,
        output_path,
    )
    return output_path
