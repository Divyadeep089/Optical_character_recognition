"""Backend services, input validation guards, and real metrics loader for Streamlit UI (Week 12)."""

from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import pypdfium2 as pdfium
import torch

from src.config import (
    DETECTION_CHECKPOINTS_DIR,
    INPUT_DIR,
    OUTPUT_DIR,
    RECOGNITION_CHECKPOINTS_DIR,
    ensure_project_directories,
)
from src.logger import get_logger
from src.output_exporter import export_structured_json
from src.pipeline import (
    CustomOCRPipeline,
    DocumentOCRResult,
    PipelineConfig,
    WordPrediction,
)
from src.preprocessing import (
    PreprocessingConfig,
    deskew_image,
    preprocess_document,
    to_ocr_rgb,
)
from src.searchable_pdf import create_searchable_pdf
from src.table_detector import TableDetectionConfig, TableRegion, detect_tables, draw_table_overlay


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("app_backend")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}
DEFAULT_MAX_FILE_SIZE_MB = 25.0
DEFAULT_MAX_PDF_PAGES = 20
DEFAULT_MAX_IMAGE_SIDE = 4200


class DocumentValidationError(ValueError):
    """Raised cleanly for unsupported, blank, invalid, or oversized documents."""


@dataclass(frozen=True)
class ModelResolutionStatus:
    """Reports whether fine-tuned checkpoints passed validation or fell back to pretrained."""

    det_mode: str  # "finetuned" | "pretrained"
    reco_mode: str  # "finetuned" | "pretrained"
    det_label: str
    reco_label: str
    det_checkpoint_path: Optional[Path]
    reco_checkpoint_path: Optional[Path]
    det_note: str
    reco_note: str


@dataclass
class PageArtifacts:
    """Original image, optional preprocessed image, tables, and visual overlays for one page."""

    page_number: int
    original_rgb: np.ndarray
    preprocessed_rgb: np.ndarray
    tables: List[TableRegion]
    overlay_rgb: np.ndarray
    skew_angle_deg: float = 0.0


@dataclass
class OCRSessionOutput:
    """Complete result bundle produced by one interactive OCR pipeline run."""

    filename: str
    file_size_kb: float
    model_status: ModelResolutionStatus
    doc_result: DocumentOCRResult
    page_artifacts: List[PageArtifacts]
    timings_sec: Dict[str, float]
    txt_bytes: bytes
    json_bytes: bytes
    pdf_bytes: bytes
    total_words: int
    total_tables: int
    mean_confidence: float
    confidence_rows: List[Dict[str, Any]] = field(default_factory=list)


def validate_checkpoint_file(checkpoint_path: Optional[Path], role: str) -> Tuple[bool, str]:
    """Verify a saved PyTorch checkpoint exists, loads cleanly, and holds model_state_dict."""
    if checkpoint_path is None:
        return False, f"No {role} checkpoint configured; using pretrained weights."
    if not checkpoint_path.exists():
        return False, f"Checkpoint not found ({checkpoint_path.name}); falling back to pretrained."
    if checkpoint_path.stat().st_size < 1024:
        return False, f"Checkpoint file is empty/truncated ({checkpoint_path.name}); using pretrained."
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or not payload.get("model_state_dict"):
            return False, f"Checkpoint missing 'model_state_dict' ({checkpoint_path.name}); using pretrained."
    except Exception as exc:
        return False, f"Corrupted checkpoint ({checkpoint_path.name}: {exc}); using pretrained."
    return True, f"Loaded validated fine-tuned checkpoint ({checkpoint_path.name})."


def resolve_model_status(
    det_checkpoint: Optional[Path] = None,
    reco_checkpoint: Optional[Path] = None,
) -> ModelResolutionStatus:
    """Resolve fine-tuned vs pretrained detector and recognizer with clear diagnostics."""
    det_path = det_checkpoint if det_checkpoint is not None else DETECTION_CHECKPOINTS_DIR / "best_db_resnet50.pt"
    reco_path = reco_checkpoint if reco_checkpoint is not None else RECOGNITION_CHECKPOINTS_DIR / "best_crnn_vgg16_bn.pt"

    det_valid, det_note = validate_checkpoint_file(det_path, role="detector")
    reco_valid, reco_note = validate_checkpoint_file(reco_path, role="recognizer")

    return ModelResolutionStatus(
        det_mode="finetuned" if det_valid else "pretrained",
        reco_mode="finetuned" if reco_valid else "pretrained",
        det_label=f"Fine-Tuned ({det_path.name})" if det_valid else "Pretrained (db_resnet50)",
        reco_label=f"Fine-Tuned ({reco_path.name})" if reco_valid else "Pretrained (crnn_vgg16_bn)",
        det_checkpoint_path=det_path if det_valid else None,
        reco_checkpoint_path=reco_path if reco_valid else None,
        det_note=det_note,
        reco_note=reco_note,
    )


def is_blank_image(rgb_image: np.ndarray) -> bool:
    """Return True if an image has virtually no tonal variation (blank/solid fill)."""
    if rgb_image is None or rgb_image.size == 0:
        return True
    gray = cv2.cvtColor(to_ocr_rgb(rgb_image), cv2.COLOR_RGB2GRAY)
    std_val = float(np.std(gray))
    dynamic_range = int(gray.max()) - int(gray.min())
    return std_val < 1.5 or dynamic_range < 8


def _downscale_if_huge(rgb: np.ndarray, max_side: int = DEFAULT_MAX_IMAGE_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def validate_and_load_uploaded_document(
    filename: str,
    file_bytes: bytes,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> List[np.ndarray]:
    """Validate extension, size, integrity, and non-blank content; return RGB page arrays."""
    if not filename:
        raise DocumentValidationError("Uploaded filename is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported format '{ext or 'none'}'. Please upload JPG, PNG, or PDF files."
        )

    if not file_bytes:
        raise DocumentValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")

    size_mb = len(file_bytes) / (1024.0 * 1024.0)
    if size_mb > max_file_size_mb:
        raise DocumentValidationError(
            f"File '{filename}' is {size_mb:.2f} MB, which exceeds the {max_file_size_mb:.1f} MB limit."
        )

    if ext == ".pdf":
        if not file_bytes.lstrip()[:5].startswith(b"%PDF-"):
            raise DocumentValidationError(
                f"Invalid PDF document '{filename}': missing '%PDF-' header."
            )
        try:
            pdf = pdfium.PdfDocument(file_bytes)
        except Exception as exc:
            raise DocumentValidationError(
                f"Invalid or corrupted PDF document '{filename}': {exc}"
            ) from exc

        pages: List[np.ndarray] = []
        try:
            page_count = len(pdf)
            if page_count == 0:
                raise DocumentValidationError(f"PDF '{filename}' contains 0 pages.")
            if page_count > max_pdf_pages:
                raise DocumentValidationError(
                    f"PDF '{filename}' has {page_count} pages (limit is {max_pdf_pages} pages)."
                )
            for idx in range(page_count):
                bitmap = pdf[idx].render(scale=2.0)
                rgb = np.asarray(bitmap.to_pil().convert("RGB"), dtype=np.uint8)
                pages.append(_downscale_if_huge(rgb))
        finally:
            pdf.close()

        if all(is_blank_image(p) for p in pages):
            raise DocumentValidationError(
                f"PDF '{filename}' appears completely blank (no visible document markings)."
            )
        return pages

    # Raster image validation (.png / .jpg / .jpeg)
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(file_bytes)) as img2:
            img_fmt = (img2.format or "").upper()
            if ext in {".jpg", ".jpeg"} and img_fmt not in {"JPEG", "JPG"}:
                raise DocumentValidationError(
                    f"Invalid image '{filename}': extension {ext} does not match content format ({img_fmt or 'unknown'})."
                )
            if ext == ".png" and img_fmt != "PNG":
                raise DocumentValidationError(
                    f"Invalid image '{filename}': extension .png does not match content format ({img_fmt or 'unknown'})."
                )
            oriented = ImageOps.exif_transpose(img2).convert("RGB")
            rgb = np.asarray(oriented, dtype=np.uint8)
    except DocumentValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise DocumentValidationError(
            f"Invalid or corrupted image file '{filename}': {exc}"
        ) from exc

    if rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise DocumentValidationError(
            f"Image '{filename}' is too small ({rgb.shape[1]}x{rgb.shape[0]} px) for document OCR."
        )

    if is_blank_image(rgb):
        raise DocumentValidationError(
            f"Blank image detected in '{filename}': image has uniform intensity with no readable text."
        )

    return [_downscale_if_huge(rgb)]


def draw_combined_ocr_overlay(
    image: np.ndarray,
    words: Sequence[WordPrediction],
    tables: Sequence[TableRegion],
    show_boxes: bool = True,
    show_tables: bool = True,
    show_reading_order: bool = False,
) -> np.ndarray:
    """Render word bounding boxes, confidence colors, reading-order flow, and table boxes."""
    vis = to_ocr_rgb(image).copy()
    if show_tables and tables:
        vis = draw_table_overlay(vis, tables, color=(215, 40, 40))

    if show_boxes and words:
        thickness = max(1, min(vis.shape[:2]) // 450)
        centers: List[Tuple[int, int]] = []
        for w in words:
            x1, y1, x2, y2 = w.bbox_px
            centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
            color = (22, 148, 72) if w.confidence >= 0.75 else (230, 140, 20)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        if show_reading_order and len(centers) >= 2:
            for c_a, c_b in zip(centers[:-1], centers[1:]):
                cv2.line(vis, c_a, c_b, (40, 100, 210), 1, cv2.LINE_AA)

    return vis


def run_ocr_session(
    filename: str,
    file_bytes: bytes,
    apply_preprocessing: bool = False,
    apply_reading_order: bool = True,
    detect_table_regions: bool = True,
    nlm_h: float = 6.0,
    prefer_gpu: bool = True,
    model_status: Optional[ModelResolutionStatus] = None,
    pipeline_instance: Optional[CustomOCRPipeline] = None,
) -> OCRSessionOutput:
    """Run validation, preprocessing, OCR detection+recognition, tables, and export builders."""
    ensure_project_directories()
    t_start = time.perf_counter()

    pages = validate_and_load_uploaded_document(filename, file_bytes)
    t_load = time.perf_counter() - t_start

    resolved_status = model_status or resolve_model_status()

    t_prep_start = time.perf_counter()
    preprocessed_pages: List[np.ndarray] = []
    skew_angles: List[float] = []
    prep_cfg = PreprocessingConfig(nlm_h=float(nlm_h), gaussian_kernel_size=3)

    for raw_rgb in pages:
        if apply_preprocessing:
            prep_res = preprocess_document(raw_rgb, config=prep_cfg)
            soft_deskewed, skew_deg = deskew_image(prep_res.denoised)
            preprocessed_pages.append(to_ocr_rgb(soft_deskewed))
            skew_angles.append(float(skew_deg))
        else:
            preprocessed_pages.append(to_ocr_rgb(raw_rgb))
            skew_angles.append(0.0)
    t_prep = time.perf_counter() - t_prep_start

    # Run integrated pipeline (handle OOM/runtime failures cleanly)
    t_ocr_start = time.perf_counter()
    try:
        pipe = pipeline_instance or CustomOCRPipeline(
            PipelineConfig(
                det_checkpoint=resolved_status.det_checkpoint_path,
                reco_checkpoint=resolved_status.reco_checkpoint_path,
                apply_preprocessing=False,  # already applied above for side-by-side preview
                apply_reading_order=apply_reading_order,
                det_box_thresh=0.10,
                prefer_gpu=prefer_gpu,
            )
        )
        doc_result = pipe.run(preprocessed_pages)
        doc_result.source_path = filename
        doc_result.preprocessed = apply_preprocessing
    except Exception as exc:
        logger.error("OCR processing failed on %s: %s", filename, exc)
        raise RuntimeError(f"OCR processing failed for '{filename}': {exc}") from exc
    t_ocr = time.perf_counter() - t_ocr_start

    t_post_start = time.perf_counter()
    table_cfg = TableDetectionConfig()
    page_artifacts: List[PageArtifacts] = []
    tables_by_page: List[List[TableRegion]] = []

    for idx, (orig_rgb, prep_rgb, angle) in enumerate(
        zip(pages, preprocessed_pages, skew_angles)
    ):
        tables = detect_tables(prep_rgb, config=table_cfg).tables if detect_table_regions else []
        tables_by_page.append(tables)
        page_words = doc_result.pages[idx].ordered_words if idx < len(doc_result.pages) else []
        overlay = draw_combined_ocr_overlay(
            prep_rgb,
            words=page_words,
            tables=tables,
            show_boxes=True,
            show_tables=detect_table_regions,
            show_reading_order=apply_reading_order,
        )
        page_artifacts.append(
            PageArtifacts(
                page_number=idx + 1,
                original_rgb=orig_rgb,
                preprocessed_rgb=prep_rgb,
                tables=tables,
                overlay_rgb=overlay,
                skew_angle_deg=angle,
            )
        )

    # Build downloadable TXT, JSON, and Searchable PDF bytes inside isolated session temp dir
    stem = Path(filename).stem or "document"
    with tempfile.TemporaryDirectory(prefix="ocr_app_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        json_path = export_structured_json(doc_result, tables_by_page, tmp_dir / f"{stem}.json")
        pdf_path = create_searchable_pdf(pages, doc_result, tmp_dir / f"{stem}_searchable.pdf")
        json_bytes = json_path.read_bytes()
        pdf_bytes = pdf_path.read_bytes()

    txt_content = (
        doc_result.corrected_full_text
        if apply_reading_order
        else doc_result.original_full_text
    )
    txt_bytes = txt_content.encode("utf-8")
    t_post = time.perf_counter() - t_post_start

    all_words = [w for p in doc_result.pages for w in p.ordered_words]
    mean_conf = (
        sum(w.confidence for w in all_words) / len(all_words) if all_words else 0.0
    )
    conf_rows = [
        {
            "Page": p.page_number,
            "Rank": w.reading_rank,
            "Line": w.line_group,
            "Text": w.text,
            "Confidence": round(w.confidence, 4),
            "BBox (px)": str(list(w.bbox_px)),
        }
        for p in doc_result.pages
        for w in p.ordered_words
    ]

    timings = {
        "validation_load": round(t_load, 3),
        "preprocessing": round(t_prep, 3),
        "ocr_inference": round(t_ocr, 3),
        "postprocessing_export": round(t_post, 3),
        "total": round(time.perf_counter() - t_start, 3),
    }

    return OCRSessionOutput(
        filename=filename,
        file_size_kb=round(len(file_bytes) / 1024.0, 2),
        model_status=resolved_status,
        doc_result=doc_result,
        page_artifacts=page_artifacts,
        timings_sec=timings,
        txt_bytes=txt_bytes,
        json_bytes=json_bytes,
        pdf_bytes=pdf_bytes,
        total_words=len(all_words),
        total_tables=sum(len(t) for t in tables_by_page),
        mean_confidence=round(mean_conf, 4),
        confidence_rows=conf_rows,
    )


def load_real_evaluation_metrics() -> Dict[str, Any]:
    """Load real saved evaluation metrics from Weeks 6, 8, and 9 outputs without fabrication."""
    w6_path = OUTPUT_DIR / "week6" / "week6_baseline_metrics.json"
    w8_path = OUTPUT_DIR / "week8" / "week8_results.json"
    w9_path = OUTPUT_DIR / "week9" / "week9_summary.json"
    w9_csv = OUTPUT_DIR / "week9" / "recognition_comparison.csv"

    data: Dict[str, Any] = {
        "week6": json.loads(w6_path.read_text(encoding="utf-8")) if w6_path.exists() else None,
        "week8": json.loads(w8_path.read_text(encoding="utf-8")) if w8_path.exists() else None,
        "week9": json.loads(w9_path.read_text(encoding="utf-8")) if w9_path.exists() else None,
        "week9_csv_exists": w9_csv.exists(),
    }
    return data


def build_evaluation_comparison_figure(eval_data: Dict[str, Any]) -> Any:
    """Create side-by-side Pretrained vs Fine-Tuned Detection & Recognition charts from real JSON."""
    w8 = eval_data.get("week8") or {}
    w9 = eval_data.get("week9") or {}

    pre_det = w8.get("pretrained_eval") or {}
    ft_det = w8.get("finetuned_eval") or {}

    pre_rec = w9.get("pretrained_val_eval") or {}
    ft_rec = w9.get("finetuned_val_eval") or {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left panel: Detection Precision / Recall / F1
    det_metrics = ["Precision", "Recall", "F1 Score"]
    pre_det_vals = [
        float(pre_det.get("precision", 0.0)),
        float(pre_det.get("recall", 0.0)),
        float(pre_det.get("f1", 0.0)),
    ]
    ft_det_vals = [
        float(ft_det.get("precision", 0.0)),
        float(ft_det.get("recall", 0.0)),
        float(ft_det.get("f1", 0.0)),
    ]
    x_det = np.arange(len(det_metrics))
    width = 0.34
    b1 = axes[0].bar(x_det - width / 2, pre_det_vals, width, label="Pretrained DBNet", color="#2b6cb0")
    b2 = axes[0].bar(x_det + width / 2, ft_det_vals, width, label="Fine-Tuned DBNet", color="#dd6b20")
    axes[0].set_xticks(x_det)
    axes[0].set_xticklabels(det_metrics)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Text Detection (DBNet, 34 Val Docs)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].legend(loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    # Right panel: Recognition CER / WER / Word Accuracy
    rec_metrics = ["CER (lower better)", "WER (lower better)", "Accuracy (higher better)"]
    pre_rec_vals = [
        float(pre_rec.get("cer", 0.0)),
        float(pre_rec.get("wer", 0.0)),
        float(pre_rec.get("recognition_accuracy", 0.0)),
    ]
    ft_rec_vals = [
        float(ft_rec.get("cer", 0.0)),
        float(ft_rec.get("wer", 0.0)),
        float(ft_rec.get("recognition_accuracy", 0.0)),
    ]
    x_rec = np.arange(len(rec_metrics))
    b3 = axes[1].bar(x_rec - width / 2, pre_rec_vals, width, label="Pretrained CRNN", color="#2b6cb0")
    b4 = axes[1].bar(x_rec + width / 2, ft_rec_vals, width, label="Fine-Tuned CRNN", color="#2f855a")
    axes[1].set_xticks(x_rec)
    axes[1].set_xticklabels(rec_metrics)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Rate / Accuracy")
    axes[1].set_title("Text Recognition (CRNN, 5,040 Val Crops)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    axes[1].legend(loc="upper left")
    for bars in (b3, b4):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    plt.tight_layout()
    return fig


def get_builtin_sample_documents() -> List[Path]:
    """Return existing quick-demo files from input_documents/ if present."""
    candidates = [
        INPUT_DIR / "sample_printed_document.png",
        INPUT_DIR / "week3_table_doc.png",
        INPUT_DIR / "week10_academic_2col.png",
        INPUT_DIR / "week10_newspaper_3col.pdf",
    ]
    return [p for p in candidates if p.exists()]
