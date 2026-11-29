"""Text recognition module using docTR CRNN (crnn_vgg16_bn) for Week 4."""

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
from doctr.models import recognition_predictor
import matplotlib
import numpy as np
import torch

from src.config import ComputeDeviceInfo, OUTPUT_DIR, WORD_CROPS_DIR, ensure_project_directories, get_compute_device
from src.detection import DetectionBox
from src.logger import get_logger
from src.preprocessing import to_ocr_rgb


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("recognition")


@dataclass
class WordCrop:
    """Cropped single-word RGB image with optional source bounding box and file path."""

    crop_idx: int
    page_idx: int
    bbox_px: Tuple[int, int, int, int]
    image: np.ndarray
    crop_path: Path | None = None


@dataclass(frozen=True)
class RecognitionResult:
    """CRNN recognition output for a single word crop."""

    crop_idx: int
    page_idx: int
    bbox_px: Tuple[int, int, int, int]
    predicted_text: str
    confidence: float
    crop_path: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize recognition result to JSON-compatible dict."""
        return {
            "crop_idx": self.crop_idx,
            "page_idx": self.page_idx,
            "bbox_px": list(self.bbox_px),
            "predicted_text": self.predicted_text,
            "confidence": round(self.confidence, 4),
            "crop_path": self.crop_path,
        }


@dataclass(frozen=True)
class WordErrorAnalysis:
    """Character- and word-level error categorization against ground truth."""

    ground_truth: str
    predicted_text: str
    confidence: float
    is_exact_match: bool
    is_incorrect_word: bool
    is_empty_prediction: bool
    substitutions: int
    missing_chars: int
    extra_chars: int
    edit_distance: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert error analysis to dictionary."""
        return asdict(self)


def load_recognition_model(
    arch: str = "crnn_vgg16_bn",
    pretrained: bool = True,
    batch_size: int = 64,
    prefer_gpu: bool = True,
) -> Tuple[Any, ComputeDeviceInfo]:
    """Load pretrained docTR CRNN recognizer and move to GPU or CPU fallback."""
    device_info = get_compute_device(prefer_gpu=prefer_gpu)
    predictor = recognition_predictor(
        arch=arch,
        pretrained=pretrained,
        batch_size=batch_size,
    )
    predictor = predictor.to(torch.device(device_info.device_type))
    logger.info(
        "Loaded CRNN recognizer (%s) on %s (batch_size=%d)",
        arch,
        device_info.device_name,
        batch_size,
    )
    return predictor, device_info


def extract_word_crops(
    page_image: np.ndarray,
    boxes: Sequence[DetectionBox | Tuple[int, int, int, int]],
    page_idx: int = 0,
    padding_px: int = 2,
    min_side_px: int = 4,
) -> List[WordCrop]:
    """Extract RGB word crops from a page image using DBNet bounding boxes."""
    rgb = to_ocr_rgb(page_image)
    img_h, img_w = rgb.shape[:2]
    crops: List[WordCrop] = []

    for idx, box in enumerate(boxes):
        if isinstance(box, DetectionBox):
            x1, y1, x2, y2 = box.bbox_px
            src_page = box.page_idx
        else:
            x1, y1, x2, y2 = box
            src_page = page_idx

        px1 = max(0, x1 - padding_px)
        py1 = max(0, y1 - padding_px)
        px2 = min(img_w, x2 + padding_px)
        py2 = min(img_h, y2 + padding_px)

        if (px2 - px1) < min_side_px or (py2 - py1) < min_side_px:
            continue

        crop_arr = rgb[py1:py2, px1:px2].copy()
        crops.append(
            WordCrop(
                crop_idx=idx,
                page_idx=src_page,
                bbox_px=(px1, py1, px2, py2),
                image=crop_arr,
            )
        )
    return crops


def save_word_crops(
    crops: Sequence[WordCrop],
    output_dir: Path = WORD_CROPS_DIR,
    prefix: str = "word",
) -> List[WordCrop]:
    """Save individual word crop PNG files inside word_crops/ and attach paths."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    for crop in crops:
        out_path = output_dir / f"{prefix}_{crop.crop_idx:04d}.png"
        bgr = cv2.cvtColor(to_ocr_rgb(crop.image), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(out_path), bgr):
            raise IOError(f"Failed to write word crop image: {out_path}")
        crop.crop_path = out_path

    logger.info("Saved %d word crop image(s) to %s", len(crops), output_dir)
    return list(crops)


def load_word_crop_image(image_path: str | Path) -> np.ndarray:
    """Load an individual word crop from disk as RGB uint8."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Word crop image not found: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV failed to decode word crop: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def recognize_crops(
    predictor: Any,
    crops: Sequence[WordCrop],
) -> List[RecognitionResult]:
    """Run CRNN inference on individual WordCrop images."""
    if not crops:
        return []

    crop_images = [to_ocr_rgb(c.image) for c in crops]
    raw_preds: List[Tuple[str, float]] = predictor(crop_images)

    results: List[RecognitionResult] = []
    for crop, (text, conf) in zip(crops, raw_preds):
        results.append(
            RecognitionResult(
                crop_idx=crop.crop_idx,
                page_idx=crop.page_idx,
                bbox_px=crop.bbox_px,
                predicted_text=str(text),
                confidence=float(conf),
                crop_path=str(crop.crop_path) if crop.crop_path else None,
            )
        )
    return results


def analyze_word_error(
    ground_truth: str,
    predicted_text: str,
    confidence: float = 0.0,
) -> WordErrorAnalysis:
    """Categorize character substitutions, missing chars, extra chars, and word errors."""
    gt = ground_truth
    pred = predicted_text
    is_exact = pred == gt
    is_empty = pred.strip() == ""
    is_incorrect = not is_exact

    # Align GT vs prediction with SequenceMatcher opcodes for deterministic edit breakdown
    matcher = SequenceMatcher(None, gt, pred, autojunk=False)
    substitutions = 0
    missing_chars = 0
    extra_chars = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            gt_len = i2 - i1
            pred_len = j2 - j1
            shared = min(gt_len, pred_len)
            substitutions += shared
            if gt_len > pred_len:
                missing_chars += gt_len - pred_len
            elif pred_len > gt_len:
                extra_chars += pred_len - gt_len
        elif tag == "delete":
            missing_chars += i2 - i1
        elif tag == "insert":
            extra_chars += j2 - j1

    edit_distance = substitutions + missing_chars + extra_chars
    return WordErrorAnalysis(
        ground_truth=gt,
        predicted_text=pred,
        confidence=round(float(confidence), 4),
        is_exact_match=is_exact,
        is_incorrect_word=is_incorrect,
        is_empty_prediction=is_empty,
        substitutions=substitutions,
        missing_chars=missing_chars,
        extra_chars=extra_chars,
        edit_distance=edit_distance,
    )


def summarize_benchmark_errors(
    analyses: Sequence[WordErrorAnalysis],
) -> Dict[str, Any]:
    """Aggregate benchmark accuracy, CER, and categorized error counts."""
    total_words = len(analyses)
    total_gt_chars = sum(len(a.ground_truth) for a in analyses)
    exact_matches = sum(1 for a in analyses if a.is_exact_match)
    incorrect_words = sum(1 for a in analyses if a.is_incorrect_word)
    empty_predictions = sum(1 for a in analyses if a.is_empty_prediction)
    substitutions = sum(a.substitutions for a in analyses)
    missing_chars = sum(a.missing_chars for a in analyses)
    extra_chars = sum(a.extra_chars for a in analyses)
    total_edits = sum(a.edit_distance for a in analyses)
    mean_conf = (
        sum(a.confidence for a in analyses) / total_words if total_words else 0.0
    )
    word_accuracy = (exact_matches / total_words) if total_words else 0.0
    cer = (total_edits / total_gt_chars) if total_gt_chars else 0.0

    return {
        "total_words": total_words,
        "total_ground_truth_chars": total_gt_chars,
        "exact_matches": exact_matches,
        "word_accuracy": round(word_accuracy, 4),
        "character_error_rate": round(cer, 4),
        "mean_confidence": round(mean_conf, 4),
        "error_categories": {
            "character_substitution": substitutions,
            "missing_characters": missing_chars,
            "extra_characters": extra_chars,
            "incorrect_words": incorrect_words,
            "empty_predictions": empty_predictions,
        },
        "total_character_edits": total_edits,
    }


def save_recognition_json(
    results: Sequence[RecognitionResult],
    output_path: Path,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Save CRNN word crop predictions and confidence scores to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mean_conf = (
        sum(r.confidence for r in results) / len(results) if results else 0.0
    )
    payload = {
        "metadata": {
            "architecture": "crnn_vgg16_bn",
            "total_crops": len(results),
            "mean_confidence": round(mean_conf, 4),
            **(metadata or {}),
        },
        "predictions": [r.to_dict() for r in results],
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved recognition JSON to %s", output_path)
    return output_path


def create_recognition_gallery(
    items: Sequence[Tuple[np.ndarray, str, float, str | None]],
    output_path: Path,
    title: str = "Week 4 CRNN Word Recognition Gallery",
    cols: int = 5,
    max_items: int = 30,
) -> Path:
    """Render a grid of cropped word images with predicted text and confidence."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shown = list(items)[:max_items]
    rows = max(1, int(np.ceil(len(shown) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 1.9 * rows), squeeze=False)

    for idx, ax in enumerate(axes.flat):
        if idx < len(shown):
            img, pred, conf, gt = shown[idx]
            ax.imshow(to_ocr_rgb(img))
            if gt is not None:
                ok = pred == gt
                color = "#186429" if ok else "#c53030"
                label = f"GT: {gt}\nPred: {pred} ({conf:.2f})"
            else:
                color = "#1a365d"
                label = f"{pred}\n(conf={conf:.2f})"
            ax.set_title(label, fontsize=8.5, color=color, pad=4)
        ax.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved recognition gallery to %s", output_path)
    return output_path
