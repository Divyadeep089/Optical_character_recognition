"""Baseline docTR OCR pipeline for Week 1 (DBNet detection + CRNN recognition)."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import matplotlib
import numpy as np
import torch

from src.config import ComputeDeviceInfo, OUTPUT_DIR, ensure_project_directories, get_compute_device
from src.logger import get_logger


# Use non-interactive backend by default so saving plots works cleanly in CLI/tests
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("ocr_baseline")

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


@dataclass(frozen=True)
class WordRecord:
    """Flattened representation of one recognized word in the docTR hierarchy."""

    page_idx: int
    block_idx: int
    line_idx: int
    word_idx: int
    text: str
    confidence: float
    geometry_norm: Tuple[Tuple[float, float], Tuple[float, float]]
    bbox_px: Tuple[int, int, int, int]

    def to_dict(self) -> Dict[str, Any]:
        """Convert WordRecord to a JSON-serializable dictionary."""
        return {
            "page_idx": self.page_idx,
            "block_idx": self.block_idx,
            "line_idx": self.line_idx,
            "word_idx": self.word_idx,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "geometry_norm": [
                [round(self.geometry_norm[0][0], 4), round(self.geometry_norm[0][1], 4)],
                [round(self.geometry_norm[1][0], 4), round(self.geometry_norm[1][1], 4)],
            ],
            "bbox_px": list(self.bbox_px),
        }


def load_document(file_path: str | Path) -> List[np.ndarray]:
    """Load a JPG, PNG, or PDF document into RGB page images using docTR DocumentFile."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input document not found: {path}")

    ext = path.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        pages = DocumentFile.from_images(path)
    elif ext in SUPPORTED_PDF_EXTENSIONS:
        pages = DocumentFile.from_pdf(path)
    else:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext}'. Supported formats: {supported}")

    if not pages:
        raise ValueError(f"No pages could be loaded from document: {path}")

    logger.info("Loaded %d page(s) from %s", len(pages), path.name)
    return list(pages)


def load_ocr_model(
    det_arch: str = "db_resnet50",
    reco_arch: str = "crnn_vgg16_bn",
    pretrained: bool = True,
    prefer_gpu: bool = True,
) -> Tuple[Any, ComputeDeviceInfo]:
    """Load the pretrained docTR OCR predictor and move it to GPU or CPU."""
    device_info = get_compute_device(prefer_gpu=prefer_gpu)
    predictor = ocr_predictor(
        det_arch=det_arch,
        reco_arch=reco_arch,
        pretrained=pretrained,
    )
    torch_device = torch.device(device_info.device_type)
    predictor = predictor.to(torch_device)
    logger.info(
        "Loaded docTR predictor (det=%s, reco=%s) on %s",
        det_arch,
        reco_arch,
        device_info.device_name,
    )
    return predictor, device_info


def _geometry_to_pixel_box(
    geometry: Any,
    page_width: int,
    page_height: int,
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], Tuple[int, int, int, int]]:
    """Convert docTR normalized geometry (bbox or polygon) to normalized + pixel boxes."""
    arr = np.asarray(geometry, dtype=float)
    if arr.shape == (2, 2):
        x_min, y_min = float(arr[0, 0]), float(arr[0, 1])
        x_max, y_max = float(arr[1, 0]), float(arr[1, 1])
    else:
        # Handle polygon coordinates if assume_straight_pages=False is ever passed
        x_min, y_min = float(arr[:, 0].min()), float(arr[:, 1].min())
        x_max, y_max = float(arr[:, 0].max()), float(arr[:, 1].max())

    x_min = max(0.0, min(1.0, x_min))
    y_min = max(0.0, min(1.0, y_min))
    x_max = max(0.0, min(1.0, x_max))
    y_max = max(0.0, min(1.0, y_max))

    x1_px = int(round(x_min * page_width))
    y1_px = int(round(y_min * page_height))
    x2_px = int(round(x_max * page_width))
    y2_px = int(round(y_max * page_height))

    return ((x_min, y_min), (x_max, y_max)), (x1_px, y1_px, x2_px, y2_px)


def extract_word_records(exported_doc: Dict[str, Any], pages: List[np.ndarray]) -> List[WordRecord]:
    """Traverse docTR Pages -> Blocks -> Lines -> Words hierarchy into flat WordRecords."""
    records: List[WordRecord] = []
    for page_idx, page_dict in enumerate(exported_doc.get("pages", [])):
        if page_idx < len(pages):
            page_h, page_w = pages[page_idx].shape[:2]
        else:
            dims = page_dict.get("dimensions", (1, 1))
            page_h, page_w = int(dims[0]), int(dims[1])

        for block_idx, block_dict in enumerate(page_dict.get("blocks", [])):
            for line_idx, line_dict in enumerate(block_dict.get("lines", [])):
                for word_idx, word_dict in enumerate(line_dict.get("words", [])):
                    norm_geom, bbox_px = _geometry_to_pixel_box(
                        word_dict["geometry"],
                        page_width=page_w,
                        page_height=page_h,
                    )
                    records.append(
                        WordRecord(
                            page_idx=page_idx,
                            block_idx=block_idx,
                            line_idx=line_idx,
                            word_idx=word_idx,
                            text=str(word_dict.get("value", "")),
                            confidence=float(word_dict.get("confidence", 0.0)),
                            geometry_norm=norm_geom,
                            bbox_px=bbox_px,
                        )
                    )
    return records


def summarize_hierarchy(exported_doc: Dict[str, Any]) -> Dict[str, int]:
    """Count total pages, blocks, lines, and words in an exported docTR document."""
    pages = exported_doc.get("pages", [])
    blocks = [b for p in pages for b in p.get("blocks", [])]
    lines = [ln for b in blocks for ln in b.get("lines", [])]
    words = [w for ln in lines for w in ln.get("words", [])]
    return {
        "pages": len(pages),
        "blocks": len(blocks),
        "lines": len(lines),
        "words": len(words),
    }


def extract_text_from_result(result: Any) -> str:
    """Extract readable plain text organized by page, block, and line."""
    rendered = result.render()
    return rendered.strip()


def draw_word_annotations(
    page_image: np.ndarray,
    page_words: List[WordRecord],
) -> np.ndarray:
    """Draw confidence-coded word bounding boxes onto a copy of an RGB page image."""
    annotated = page_image.copy()
    overlay = page_image.copy()
    line_thickness = max(2, int(round(min(annotated.shape[:2]) / 450)))

    for word in page_words:
        x1, y1, x2, y2 = word.bbox_px
        # Color-code confidence in RGB: green (>=0.85), amber (0.60-0.85), red (<0.60)
        if word.confidence >= 0.85:
            box_color = (24, 160, 72)
        elif word.confidence >= 0.60:
            box_color = (230, 145, 0)
        else:
            box_color = (210, 45, 45)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, -1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, line_thickness)

    # Blend subtle translucent highlight inside boxes while keeping text crisp
    return cv2.addWeighted(overlay, 0.12, annotated, 0.88, 0)


def draw_reconstructed_page(
    page_shape: Tuple[int, int, int],
    page_words: List[WordRecord],
) -> np.ndarray:
    """Render recognized words scaled to fit inside their detected bounding boxes."""
    height, width = page_shape[:2]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for word in page_words:
        x1, y1, x2, y2 = word.bbox_px
        box_w = max(8, x2 - x1)
        box_h = max(10, y2 - y1)
        font_scale = max(0.28, min(1.0, box_h / 28.0))

        # Shrink font_scale if OpenCV's rendered width exceeds the detected box width
        (text_w, _), _ = cv2.getTextSize(word.text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        if text_w > box_w and text_w > 0:
            font_scale = max(0.22, font_scale * (box_w / text_w))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (225, 232, 240), 1)
        cv2.putText(
            canvas,
            word.text,
            (x1, max(12, y2 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (20, 35, 65),
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_visualization(
    pages: List[np.ndarray],
    word_records: List[WordRecord],
    output_path: Path,
    det_arch: str,
    reco_arch: str,
    show: bool = False,
) -> Path:
    """Render and save side-by-side detected regions and reconstructed OCR text."""
    from matplotlib.patches import Patch

    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_pages = len(pages)

    fig, axes = plt.subplots(
        num_pages,
        2,
        figsize=(16, 9 * num_pages),
        squeeze=False,
    )

    legend_handles = [
        Patch(facecolor="none", edgecolor=(24 / 255, 160 / 255, 72 / 255), linewidth=2, label="Conf >= 0.85"),
        Patch(facecolor="none", edgecolor=(230 / 255, 145 / 255, 0.0), linewidth=2, label="0.60 <= Conf < 0.85"),
        Patch(facecolor="none", edgecolor=(210 / 255, 45 / 255, 45 / 255), linewidth=2, label="Conf < 0.60"),
    ]

    for idx, page in enumerate(pages):
        page_words = [w for w in word_records if w.page_idx == idx]
        annotated = draw_word_annotations(page, page_words)
        reconstructed = draw_reconstructed_page(page.shape, page_words)
        mean_conf = (
            sum(w.confidence for w in page_words) / len(page_words)
            if page_words
            else 0.0
        )

        ax_det = axes[idx, 0]
        ax_det.imshow(annotated)
        ax_det.set_title(
            f"Page {idx + 1} Detected Word Regions ({det_arch})\n"
            f"Words: {len(page_words)} | Mean Conf: {mean_conf:.3f}",
            fontsize=11,
            pad=10,
        )
        ax_det.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.9)
        ax_det.axis("off")

        ax_rec = axes[idx, 1]
        ax_rec.imshow(reconstructed)
        ax_rec.set_title(
            f"Page {idx + 1} Recognized Text Layout ({reco_arch})",
            fontsize=11,
            pad=10,
        )
        ax_rec.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved visualization to %s", output_path)
    return output_path


def run_week1_ocr(
    input_path: str | Path,
    output_dir: str | Path = OUTPUT_DIR,
    det_arch: str = "db_resnet50",
    reco_arch: str = "crnn_vgg16_bn",
    prefer_gpu: bool = True,
    show_visualization: bool = False,
) -> Dict[str, Any]:
    """Run Week 1 docTR OCR pipeline and export JSON, TXT, and PNG visualization."""
    ensure_project_directories()
    source_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = load_document(source_path)
    predictor, device_info = load_ocr_model(
        det_arch=det_arch,
        reco_arch=reco_arch,
        pretrained=True,
        prefer_gpu=prefer_gpu,
    )

    result = predictor(pages)
    exported_doc = result.export()
    word_records = extract_word_records(exported_doc, pages)
    hierarchy_counts = summarize_hierarchy(exported_doc)
    extracted_text = extract_text_from_result(result)

    mean_conf = (
        sum(w.confidence for w in word_records) / len(word_records)
        if word_records
        else 0.0
    )

    json_path = out_dir / "week1_output.json"
    txt_path = out_dir / "week1_output.txt"
    viz_path = out_dir / "week1_visualization.png"

    # Build comprehensive JSON combining metadata, flat word records, and raw docTR hierarchy
    json_payload = {
        "metadata": {
            "input_file": str(source_path.resolve()),
            "det_arch": det_arch,
            "reco_arch": reco_arch,
            "device": device_info.device_name,
            "device_type": device_info.device_type,
            "hierarchy_counts": hierarchy_counts,
            "mean_confidence": round(mean_conf, 4),
        },
        "words": [w.to_dict() for w in word_records],
        "doctr_export": exported_doc,
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Exported OCR JSON to %s", json_path)

    # Save extracted text + word bounding box & confidence summary to TXT
    txt_lines = [
        "=== EXTRACTED TEXT ===",
        extracted_text,
        "",
        "=== WORD DETECTIONS (BOUNDING BOXES & CONFIDENCE) ===",
        f"Total Words: {len(word_records)} | Mean Confidence: {mean_conf:.4f}",
        "",
    ]
    for w in word_records:
        txt_lines.append(
            f"[P{w.page_idx + 1} B{w.block_idx + 1} L{w.line_idx + 1} W{w.word_idx + 1}] "
            f"text={w.text!r} | conf={w.confidence:.4f} | "
            f"norm_box={w.geometry_norm} | px_box={w.bbox_px}"
        )
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    logger.info("Saved OCR text to %s", txt_path)

    save_visualization(
        pages=pages,
        word_records=word_records,
        output_path=viz_path,
        det_arch=det_arch,
        reco_arch=reco_arch,
        show=show_visualization,
    )

    return {
        "input_file": source_path,
        "device_info": device_info,
        "hierarchy_counts": hierarchy_counts,
        "mean_confidence": mean_conf,
        "extracted_text": extracted_text,
        "word_records": word_records,
        "json_path": json_path,
        "txt_path": txt_path,
        "viz_path": viz_path,
    }
