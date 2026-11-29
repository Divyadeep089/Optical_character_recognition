"""Convert verified ground-truth JSON into docTR detection and recognition training datasets (Week 7)."""

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
from doctr.datasets import DetectionDataset, RecognitionDataset, VOCABS
from doctr.models import crnn_vgg16_bn
import matplotlib
import numpy as np

from src.config import DATASET_DIR
from src.logger import get_logger
from src.preprocessing import load_image


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("dataset_converter")


def get_crnn_supported_vocab() -> str:
    """Return the exact character vocabulary supported by docTR's crnn_vgg16_bn."""
    try:
        model = crnn_vgg16_bn(pretrained=False)
        return str(model.vocab)
    except Exception:
        return str(VOCABS["english"])


def load_ground_truth_records(gt_json_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load verified/corrected ground-truth records from either documents or images schema."""
    path = Path(gt_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth JSON not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if "documents" in payload and isinstance(payload["documents"], dict):
        return payload["documents"]
    if "images" in payload and isinstance(payload["images"], dict):
        return payload["images"]
    raise ValueError(f"Unrecognized ground-truth JSON schema in {path}")


def bbox_to_normalized_coords(
    word_entry: Dict[str, Any],
    width: int,
    height: int,
) -> Optional[List[float]]:
    """Convert pixel or relative bounding box into clamped [0.0, 1.0] [x1, y1, x2, y2]."""
    if width <= 0 or height <= 0:
        return None

    if "bbox_normalized" in word_entry:
        raw = [float(v) for v in word_entry["bbox_normalized"]]
    elif "bbox_norm" in word_entry:
        raw = [float(v) for v in word_entry["bbox_norm"]]
    elif "bbox_pixel" in word_entry:
        px = [float(v) for v in word_entry["bbox_pixel"]]
        raw = [px[0] / width, px[1] / height, px[2] / width, px[3] / height]
    elif "bbox_px" in word_entry:
        px = [float(v) for v in word_entry["bbox_px"]]
        raw = [px[0] / width, px[1] / height, px[2] / width, px[3] / height]
    else:
        return None

    if len(raw) != 4:
        return None

    x1 = max(0.0, min(1.0, raw[0]))
    y1 = max(0.0, min(1.0, raw[1]))
    x2 = max(0.0, min(1.0, raw[2]))
    y2 = max(0.0, min(1.0, raw[3]))
    if x2 <= x1 or y2 <= y1:
        return None

    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def bbox_to_pixel_coords(
    word_entry: Dict[str, Any],
    norm_box: Sequence[float],
    width: int,
    height: int,
) -> List[int]:
    """Return clamped pixel coordinates [x1, y1, x2, y2] inside image bounds."""
    if "bbox_pixel" in word_entry:
        px = [int(round(float(v))) for v in word_entry["bbox_pixel"]]
    elif "bbox_px" in word_entry:
        px = [int(round(float(v))) for v in word_entry["bbox_px"]]
    else:
        px = [
            int(round(norm_box[0] * width)),
            int(round(norm_box[1] * height)),
            int(round(norm_box[2] * width)),
            int(round(norm_box[3] * height)),
        ]
    x1 = max(0, min(width, px[0]))
    y1 = max(0, min(height, px[1]))
    x2 = max(0, min(width, px[2]))
    y2 = max(0, min(height, px[3]))
    return [x1, y1, x2, y2]


def bbox_to_polygon(coords: Sequence[float | int]) -> List[List[int]]:
    """Convert [x_min, y_min, x_max, y_max] pixel coordinates to a 4-point clockwise polygon."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in coords)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of an image file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_reco_label(text: str, allowed_vocab: str) -> bool:
    """Check whether a word string is non-empty and compatible with docTR CRNN vocab."""
    cleaned = text.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    return all(ch in allowed_vocab for ch in cleaned)


def _clear_split_folder(folder: Path) -> None:
    """Reset a split folder (train or val) inside det_train_data/ or reco_train_data/."""
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)


def verify_no_train_val_leakage(
    det_root: Path,
    reco_root: Path,
) -> Dict[str, Any]:
    """Verify zero image or source-document leakage between train and val splits."""
    det_train_labels = json.loads((det_root / "train" / "labels.json").read_text(encoding="utf-8"))
    det_val_labels = json.loads((det_root / "val" / "labels.json").read_text(encoding="utf-8"))

    train_names = set(det_train_labels.keys())
    val_names = set(det_val_labels.keys())
    overlapping_names = sorted(train_names & val_names)

    train_hashes = {
        _sha256_file(det_root / "train" / "images" / name): name for name in train_names
    }
    val_hashes = {
        _sha256_file(det_root / "val" / "images" / name): name for name in val_names
    }
    overlapping_hashes = sorted(set(train_hashes.keys()) & set(val_hashes.keys()))

    reco_train_labels = json.loads((reco_root / "train" / "labels.json").read_text(encoding="utf-8"))
    reco_val_labels = json.loads((reco_root / "val" / "labels.json").read_text(encoding="utf-8"))

    reco_train_sources = {k.split("_word_")[0] for k in reco_train_labels.keys()}
    reco_val_sources = {k.split("_word_")[0] for k in reco_val_labels.keys()}
    overlapping_reco_sources = sorted(reco_train_sources & reco_val_sources)

    leakage_free = (
        len(overlapping_names) == 0
        and len(overlapping_hashes) == 0
        and len(overlapping_reco_sources) == 0
    )
    return {
        "leakage_free": leakage_free,
        "overlapping_filenames": overlapping_names,
        "overlapping_sha256_hashes": overlapping_hashes,
        "overlapping_reco_source_docs": overlapping_reco_sources,
    }


def verify_doctr_dataset_loading(
    det_root: Path,
    reco_root: Path,
) -> Dict[str, Any]:
    """Instantiate docTR DetectionDataset and RecognitionDataset and load sample items."""
    checks: Dict[str, Any] = {}
    for split in ("train", "val"):
        det_ds = DetectionDataset(
            img_folder=str(det_root / split / "images"),
            label_path=str(det_root / split / "labels.json"),
        )
        reco_ds = RecognitionDataset(
            img_folder=str(reco_root / split / "images"),
            labels_path=str(reco_root / split / "labels.json"),
        )
        det_sample = det_ds[0] if len(det_ds) > 0 else None
        reco_sample = reco_ds[0] if len(reco_ds) > 0 else None
        # Verify DetectionDataset normalized target boxes sit in realistic [0..1] range (not double-divided)
        if det_sample is not None and det_sample.target["words"].size > 0:
            max_coord = float(det_sample.target["words"].max())
            if max_coord <= 0.02:
                raise AssertionError(
                    f"DetectionDataset target coordinates look double-normalized (max={max_coord:.6f})"
                )
        checks[split] = {
            "det_dataset_len": len(det_ds),
            "det_sample_loaded": det_sample is not None,
            "reco_dataset_len": len(reco_ds),
            "reco_sample_loaded": reco_sample is not None,
        }
    return checks


def convert_ground_truth_to_doctr_datasets(
    gt_json_path: str | Path,
    det_output_root: Path = DATASET_DIR / "det_train_data",
    reco_output_root: Path = DATASET_DIR / "reco_train_data",
    max_docs_total: int | None = None,
    min_crop_side_px: int = 4,
    crop_padding_px: int = 1,
) -> Dict[str, Any]:
    """Convert corrected ground-truth JSON into docTR detection & recognition datasets."""
    records = load_ground_truth_records(gt_json_path)
    allowed_vocab = get_crnn_supported_vocab()

    train_docs = [
        (k, v) for k, v in sorted(records.items()) if v.get("split") == "train"
    ]
    val_docs = [
        (k, v) for k, v in sorted(records.items()) if v.get("split") == "val"
    ]

    if max_docs_total is not None:
        # Allocate proportionally while ensuring at least 1 val doc for smoke tests
        n_val = max(1, min(len(val_docs), max(1, max_docs_total // 5)))
        n_train = max(1, min(len(train_docs), max_docs_total - n_val))
        train_docs = train_docs[:n_train]
        val_docs = val_docs[:n_val]

    for split in ("train", "val"):
        _clear_split_folder(det_output_root / split)
        _clear_split_folder(reco_output_root / split)

    stats: Dict[str, Any] = {
        "det": {"train": {}, "val": {}},
        "reco": {"train": {}, "val": {}},
    }

    for split_name, doc_items in (("train", train_docs), ("val", val_docs)):
        det_labels: Dict[str, Any] = {}
        reco_labels: Dict[str, str] = {}
        total_polygons = 0
        skipped_invalid_boxes = 0
        skipped_tiny_crops = 0
        skipped_oov_words = 0
        word_lengths: List[int] = []

        det_img_dir = det_output_root / split_name / "images"
        reco_img_dir = reco_output_root / split_name / "images"

        for doc_name, doc_info in doc_items:
            src_path = Path(doc_info.get("image_path") or doc_info.get("raw_path"))
            if not src_path.exists():
                raise FileNotFoundError(f"Source image missing for {doc_name}: {src_path}")

            rgb = load_image(src_path)
            img_h, img_w = rgb.shape[:2]

            # Copy document image unchanged into det_train_data/{split}/images/
            det_img_dest = det_img_dir / doc_name
            shutil.copy2(src_path, det_img_dest)
            img_hash = _sha256_file(det_img_dest)

            polygons: List[List[List[int]]] = []
            doc_stem = Path(doc_name).stem

            for word_idx, w in enumerate(doc_info.get("words", [])):
                norm_box = bbox_to_normalized_coords(w, width=img_w, height=img_h)
                if norm_box is None:
                    skipped_invalid_boxes += 1
                    continue

                px_box = bbox_to_pixel_coords(w, norm_box=norm_box, width=img_w, height=img_h)
                if px_box[2] <= px_box[0] or px_box[3] <= px_box[1]:
                    skipped_invalid_boxes += 1
                    continue

                # docTR DetectionDataset expects pixel-space polygons and converts them to [0..1]
                polygons.append(bbox_to_polygon(px_box))
                total_polygons += 1

                text = str(w.get("text", "")).strip()
                if not _is_valid_reco_label(text, allowed_vocab):
                    skipped_oov_words += 1
                    continue
                x1 = max(0, px_box[0] - crop_padding_px)
                y1 = max(0, px_box[1] - crop_padding_px)
                x2 = min(img_w, px_box[2] + crop_padding_px)
                y2 = min(img_h, px_box[3] + crop_padding_px)

                if (x2 - x1) < min_crop_side_px or (y2 - y1) < min_crop_side_px:
                    skipped_tiny_crops += 1
                    continue

                crop_rgb = rgb[y1:y2, x1:x2]
                crop_name = f"{doc_stem}_word_{word_idx:04d}.png"
                crop_path = reco_img_dir / crop_name
                cv2.imwrite(str(crop_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
                reco_labels[crop_name] = text
                word_lengths.append(len(text))

            det_labels[doc_name] = {
                "img_dimensions": [img_h, img_w],
                "img_hash": img_hash,
                "polygons": polygons,
            }

        (det_output_root / split_name / "labels.json").write_text(
            json.dumps(det_labels, indent=2),
            encoding="utf-8",
        )
        (reco_output_root / split_name / "labels.json").write_text(
            json.dumps(reco_labels, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        stats["det"][split_name] = {
            "images": len(det_labels),
            "polygons": total_polygons,
            "avg_polygons_per_image": round(total_polygons / len(det_labels), 2) if det_labels else 0.0,
            "skipped_invalid_boxes": skipped_invalid_boxes,
        }
        stats["reco"][split_name] = {
            "word_crops": len(reco_labels),
            "avg_word_length": round(sum(word_lengths) / len(word_lengths), 2) if word_lengths else 0.0,
            "min_word_length": min(word_lengths) if word_lengths else 0,
            "max_word_length": max(word_lengths) if word_lengths else 0,
            "skipped_oov_or_whitespace_words": skipped_oov_words,
            "skipped_tiny_crops": skipped_tiny_crops,
        }

    leakage_check = verify_no_train_val_leakage(det_output_root, reco_output_root)
    if not leakage_check["leakage_free"]:
        raise AssertionError(f"Train/val data leakage detected: {leakage_check}")

    doctr_load_check = verify_doctr_dataset_loading(det_output_root, reco_output_root)

    logger.info(
        "Dataset conversion complete | det(train=%d imgs/%d polys, val=%d imgs/%d polys) | "
        "reco(train=%d crops, val=%d crops) | leakage_free=%s",
        stats["det"]["train"]["images"],
        stats["det"]["train"]["polygons"],
        stats["det"]["val"]["images"],
        stats["det"]["val"]["polygons"],
        stats["reco"]["train"]["word_crops"],
        stats["reco"]["val"]["word_crops"],
        leakage_check["leakage_free"],
    )

    return {
        "det_output_root": str(det_output_root),
        "reco_output_root": str(reco_output_root),
        "statistics": stats,
        "leakage_check": leakage_check,
        "doctr_load_check": doctr_load_check,
    }


def render_detection_polygon_inspection(
    det_split_dir: Path,
    output_path: Path,
    num_images: int = 4,
) -> Path:
    """Draw converted normalized 4-point polygons onto sample detection images."""
    labels = json.loads((det_split_dir / "labels.json").read_text(encoding="utf-8"))
    sample_names = sorted(labels.keys())[:num_images]
    cols = 2
    rows = max(1, int(np.ceil(len(sample_names) / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(13, 8 * rows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx < len(sample_names):
            name = sample_names[idx]
            img = load_image(det_split_dir / "images" / name).copy()
            img_h, img_w = img.shape[:2]
            polys = labels[name]["polygons"]
            for poly in polys:
                pts = np.array(
                    [[int(round(pt[0])), int(round(pt[1]))] for pt in poly],
                    dtype=np.int32,
                )
                cv2.polylines(img, [pts], isClosed=True, color=(20, 155, 72), thickness=2)
            ax.imshow(img)
            ax.set_title(f"{name} ({len(polys)} polygons)", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Week 7 Visual Inspection: Converted Detection Polygons", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_recognition_crops_inspection(
    reco_split_dir: Path,
    output_path: Path,
    num_crops: int = 25,
    cols: int = 5,
) -> Path:
    """Render at least 20 extracted word crops paired with their labels.json GT text."""
    labels = json.loads((reco_split_dir / "labels.json").read_text(encoding="utf-8"))
    sample_items = list(labels.items())[:num_crops]
    rows = max(1, int(np.ceil(len(sample_items) / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.0 * rows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx < len(sample_items):
            crop_name, label = sample_items[idx]
            img = load_image(reco_split_dir / "images" / crop_name)
            ax.imshow(img)
            ax.set_title(f"GT: {label!r}\n({crop_name})", fontsize=8, pad=4)
        ax.axis("off")

    fig.suptitle(
        f"Week 7 Visual Inspection: {len(sample_items)} Extracted Word Crops & Labels",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path
