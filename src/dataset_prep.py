"""Dataset preparation, document-level 80:20 splitting, and pseudo-labeling (Week 5)."""

import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from typing import Any, Dict, List, Sequence

from PIL import Image

from src.config import (
    DATASET_RAW_DIR,
    DATASET_TRAIN_DIR,
    DATASET_VAL_DIR,
    GROUND_TRUTH_DIR,
    ensure_project_directories,
)
from src.logger import get_logger
from src.ocr_baseline import extract_word_records, load_document, load_ocr_model


logger = get_logger("dataset_prep")

SUPPORTED_DATASET_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
_PAGE_SUFFIX_PATTERN = re.compile(r"(?:[_\-\s]+(?:page|pg|p)\d+)$", re.IGNORECASE)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a file to verify originals remain unchanged."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_raw_images(raw_dir: Path = DATASET_RAW_DIR) -> List[Path]:
    """Return sorted image files in dataset/raw/ without modifying them."""
    if not raw_dir.exists():
        return []
    images = [
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_DATASET_IMAGE_EXTS
    ]
    return sorted(images, key=lambda p: p.name.lower())


def import_document_images(
    source_dir: str | Path,
    raw_dir: Path = DATASET_RAW_DIR,
    max_images: int | None = 300,
    min_recommended: int = 150,
) -> Dict[str, Any]:
    """Copy printed document images from source_dir into dataset/raw/ unchanged.

    Source files are copied with metadata preserved (`shutil.copy2`) and never
    overwritten or modified in place.
    """
    src = Path(source_dir)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Import source directory not found: {src}")

    ensure_project_directories()
    raw_dir.mkdir(parents=True, exist_ok=True)

    candidates = sorted(
        (
            p
            for p in src.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_DATASET_IMAGE_EXTS
        ),
        key=lambda p: p.name.lower(),
    )
    if max_images is not None and len(candidates) > max_images:
        logger.warning(
            "Found %d images in %s; importing first %d (max_images=%d).",
            len(candidates),
            src,
            max_images,
            max_images,
        )
        candidates = candidates[:max_images]

    existing_hashes = {
        compute_file_sha256(p): p.name for p in discover_raw_images(raw_dir)
    }
    imported: List[str] = []
    skipped_duplicates: List[str] = []

    for img_path in candidates:
        file_hash = compute_file_sha256(img_path)
        if file_hash in existing_hashes:
            skipped_duplicates.append(img_path.name)
            continue

        dest = raw_dir / img_path.name
        if dest.exists():
            # Avoid overwriting an existing different file sharing the same name
            dest = raw_dir / f"{img_path.stem}_{file_hash[:8]}{img_path.suffix}"

        shutil.copy2(img_path, dest)
        existing_hashes[file_hash] = dest.name
        imported.append(dest.name)

    total_raw = len(discover_raw_images(raw_dir))
    if total_raw < min_recommended:
        logger.warning(
            "dataset/raw currently contains %d image(s), below recommended %d-300 images.",
            total_raw,
            min_recommended,
        )

    return {
        "source_dir": str(src),
        "raw_dir": str(raw_dir),
        "imported_count": len(imported),
        "skipped_duplicates": len(skipped_duplicates),
        "total_raw_images": total_raw,
        "meets_150_300_target": 150 <= total_raw <= 300,
    }


def infer_document_group_id(image_path: Path) -> str:
    """Group multi-page image filenames (e.g., doc1_page1, doc1_page2 -> doc1)."""
    stem = image_path.stem
    grouped = _PAGE_SUFFIX_PATTERN.sub("", stem)
    return grouped or stem


def split_train_val_documents(
    image_paths: Sequence[Path],
    train_dir: Path = DATASET_TRAIN_DIR,
    val_dir: Path = DATASET_VAL_DIR,
    train_ratio: float = 0.8,
    seed: int = 42,
    copy_files: bool = True,
) -> Dict[str, Any]:
    """Perform an 80:20 document-level train/val split without modifying raw originals."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Group pages by document ID so pages of the same document stay together
    groups: Dict[str, List[Path]] = {}
    for path in sorted(image_paths, key=lambda p: p.name.lower()):
        doc_id = infer_document_group_id(path)
        groups.setdefault(doc_id, []).append(path)

    doc_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_docs = len(doc_ids)
    if n_docs == 0:
        return {
            "total_documents": 0,
            "total_images": 0,
            "train_documents": [],
            "val_documents": [],
            "train_images": [],
            "val_images": [],
            "split_map": {},
        }

    if n_docs == 1:
        n_train_docs = 1
    else:
        n_train_docs = max(1, min(n_docs - 1, int(round(n_docs * train_ratio))))

    train_doc_ids = sorted(doc_ids[:n_train_docs])
    val_doc_ids = sorted(doc_ids[n_train_docs:])

    train_images: List[str] = []
    val_images: List[str] = []
    split_map: Dict[str, str] = {}

    if copy_files:
        # Clear stale split files only inside train/val (never touch dataset/raw/)
        for folder in (train_dir, val_dir):
            for existing in folder.iterdir():
                if existing.is_file() and existing.suffix.lower() in SUPPORTED_DATASET_IMAGE_EXTS:
                    existing.unlink()

    for doc_id in train_doc_ids:
        for src in groups[doc_id]:
            train_images.append(src.name)
            split_map[src.name] = "train"
            if copy_files:
                shutil.copy2(src, train_dir / src.name)

    for doc_id in val_doc_ids:
        for src in groups[doc_id]:
            val_images.append(src.name)
            split_map[src.name] = "val"
            if copy_files:
                shutil.copy2(src, val_dir / src.name)

    logger.info(
        "Document-level split complete: %d train docs (%d imgs), %d val docs (%d imgs)",
        len(train_doc_ids),
        len(train_images),
        len(val_doc_ids),
        len(val_images),
    )

    return {
        "total_documents": n_docs,
        "total_images": len(train_images) + len(val_images),
        "train_ratio_requested": train_ratio,
        "seed": seed,
        "train_documents": train_doc_ids,
        "val_documents": val_doc_ids,
        "train_images": sorted(train_images),
        "val_images": sorted(val_images),
        "split_map": split_map,
    }


def generate_pseudo_labels(
    image_paths: Sequence[Path],
    output_json_path: Path = GROUND_TRUTH_DIR / "pseudo_labels.json",
    split_map: Dict[str, str] | None = None,
    predictor: Any | None = None,
    prefer_gpu: bool = True,
    low_conf_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Run pretrained docTR OCR to generate preliminary pseudo-labels in JSON."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    split_lookup = split_map or {}

    device_name = "N/A"
    if image_paths and predictor is None:
        predictor, device_info = load_ocr_model(
            det_arch="db_resnet50",
            reco_arch="crnn_vgg16_bn",
            pretrained=True,
            prefer_gpu=prefer_gpu,
        )
        device_name = device_info.device_name
    elif predictor is not None:
        device_name = "provided_predictor"

    images_payload: Dict[str, Any] = {}
    total_words = 0
    low_conf_words = 0

    for img_path in image_paths:
        pages = load_document(img_path)
        page_img = pages[0]
        height, width = page_img.shape[:2]
        sha256 = compute_file_sha256(img_path)

        result = predictor([page_img])
        exported = result.export()
        word_records = extract_word_records(exported, [page_img])

        words_list: List[Dict[str, Any]] = []
        for idx, w in enumerate(word_records):
            needs_review = w.confidence < low_conf_threshold
            if needs_review:
                low_conf_words += 1
            (x1_n, y1_n), (x2_n, y2_n) = w.geometry_norm
            words_list.append(
                {
                    "word_id": idx,
                    "text": w.text,
                    "confidence": round(w.confidence, 4),
                    "bbox_norm": [round(x1_n, 4), round(y1_n, 4), round(x2_n, 4), round(y2_n, 4)],
                    "bbox_px": list(w.bbox_px),
                    "needs_review": needs_review,
                    "manually_corrected": False,
                    "bbox_corrected": False,
                }
            )

        total_words += len(words_list)
        images_payload[img_path.name] = {
            "image_name": img_path.name,
            "document_group": infer_document_group_id(img_path),
            "raw_path": str(img_path),
            "sha256": sha256,
            "width": width,
            "height": height,
            "split": split_lookup.get(img_path.name, "unassigned"),
            "annotation_status": "pseudo_label",
            "is_preliminary": True,
            "word_count": len(words_list),
            "words": words_list,
        }

    dataset_doc = {
        "metadata": {
            "label_type": "preliminary_pseudo_labels",
            "det_arch": "db_resnet50",
            "reco_arch": "crnn_vgg16_bn",
            "device": device_name,
            "low_conf_threshold": low_conf_threshold,
            "total_images": len(images_payload),
            "total_words": total_words,
            "low_confidence_words": low_conf_words,
            "note": (
                "Pseudo-labels are preliminary predictions and must be reviewed or "
                "corrected using src/annotation.py before ground-truth export."
            ),
        },
        "images": images_payload,
    }

    output_json_path.write_text(
        json.dumps(dataset_doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Exported pseudo-labels (%d images, %d words) to %s",
        len(images_payload),
        total_words,
        output_json_path,
    )
    return dataset_doc
