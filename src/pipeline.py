"""Custom end-to-end OCR pipeline integrating fine-tuned DBNet, fine-tuned CRNN, and reading-order correction (Week 10)."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
from doctr.models import detection_predictor, recognition_predictor
from doctr.models.predictor.pytorch import OCRPredictor
import matplotlib
import numpy as np
import torch

from src.config import (
    DETECTION_CHECKPOINTS_DIR,
    OUTPUT_DIR,
    RECOGNITION_CHECKPOINTS_DIR,
    ComputeDeviceInfo,
    ensure_project_directories,
    get_compute_device,
)
from src.logger import get_logger
from src.ocr_baseline import load_document
from src.preprocessing import (
    PreprocessingConfig,
    deskew_image,
    preprocess_document,
    to_ocr_rgb,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("pipeline")


READING_ORDER_LIMITATIONS: List[str] = [
    "Severely skewed pages that bypass deskewing preprocessing can misalign horizontal projection bands across column gutters.",
    "Dense bordered tables with 3+ vertically stacked rows per cell may be segmented as mini-columns rather than row-major table cells (addressed in Week 11 Table Detection).",
    "Horizontal rules, bleed-through artifacts, or margin stamps bridging a column gutter can block vertical gutter detection.",
    "Irregular wrap-around or L-shaped magazine layouts around embedded figures can approximate rectangular XY-cut boundaries imperfectly.",
]


@dataclass(frozen=True)
class ReadingOrderConfig:
    """Configuration for layout-aware reading-order correction (XY-Cut + spanning bands)."""

    min_gutter_norm: float = 0.022
    min_col_lines: int = 3
    min_col_words: int = 5
    min_col_height_norm: float = 0.05
    line_y_tol_ratio: float = 0.55
    fragment_gap_ratio: float = 1.35
    spanning_width_ratio: float = 0.52
    histogram_bins: int = 400


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the integrated CustomOCRPipeline."""

    det_checkpoint: Optional[Path] = DETECTION_CHECKPOINTS_DIR / "best_db_resnet50.pt"
    reco_checkpoint: Optional[Path] = RECOGNITION_CHECKPOINTS_DIR / "best_crnn_vgg16_bn.pt"
    det_arch: str = "db_resnet50"
    reco_arch: str = "crnn_vgg16_bn"
    det_box_thresh: float = 0.10
    det_bin_thresh: float = 0.30
    apply_preprocessing: bool = False
    preprocessing_config: PreprocessingConfig = field(
        default_factory=lambda: PreprocessingConfig(nlm_h=6.0, gaussian_kernel_size=3)
    )
    apply_reading_order: bool = True
    reading_order_config: ReadingOrderConfig = field(default_factory=ReadingOrderConfig)
    prefer_gpu: bool = True


@dataclass
class WordPrediction:
    """Single word prediction with normalized/pixel coordinates and reading-order rank."""

    word_id: int
    text: str
    confidence: float
    bbox_norm: Tuple[float, float, float, float]
    bbox_px: Tuple[int, int, int, int]
    reading_rank: int = 0
    line_group: int = 0

    @property
    def y_center(self) -> float:
        return (self.bbox_norm[1] + self.bbox_norm[3]) / 2.0

    @property
    def height_norm(self) -> float:
        return max(1e-4, self.bbox_norm[3] - self.bbox_norm[1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word_id": self.word_id,
            "reading_rank": self.reading_rank,
            "line_group": self.line_group,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "bbox_px": list(self.bbox_px),
        }


@dataclass
class PageOCRResult:
    """OCR predictions and reading-order comparison for a single page."""

    page_number: int
    width: int
    height: int
    original_words: List[WordPrediction]
    ordered_words: List[WordPrediction]
    original_text: str
    corrected_text: str
    layout_summary: Dict[str, Any]


@dataclass
class DocumentOCRResult:
    """Complete multi-page OCR pipeline output."""

    source_path: str
    det_model_label: str
    reco_model_label: str
    device: str
    preprocessed: bool
    pages: List[PageOCRResult]
    original_full_text: str
    corrected_full_text: str
    limitations: List[str] = field(default_factory=lambda: list(READING_ORDER_LIMITATIONS))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "det_model": self.det_model_label,
            "reco_model": self.reco_model_label,
            "device": self.device,
            "preprocessed": self.preprocessed,
            "num_pages": len(self.pages),
            "original_full_text": self.original_full_text,
            "corrected_full_text": self.corrected_full_text,
            "limitations": self.limitations,
            "pages": [
                {
                    "page_number": p.page_number,
                    "width": p.width,
                    "height": p.height,
                    "layout_summary": p.layout_summary,
                    "original_text": p.original_text,
                    "corrected_text": p.corrected_text,
                    "words": [w.to_dict() for w in p.ordered_words],
                }
                for p in self.pages
            ],
        }


def _group_words_into_lines(
    words: Sequence[WordPrediction],
    y_tol_ratio: float = 0.55,
    max_x_gap_norm: Optional[float] = None,
) -> List[List[WordPrediction]]:
    """Group words into horizontal lines ordered top-to-bottom, left-to-right."""
    if not words:
        return []

    heights = sorted(w.height_norm for w in words)
    median_h = heights[len(heights) // 2]
    y_tol = max(0.004, median_h * y_tol_ratio)

    # First cluster by vertical band
    y_sorted = sorted(words, key=lambda w: (w.y_center, w.bbox_norm[0]))
    y_bands: List[List[WordPrediction]] = []
    for w in y_sorted:
        if not y_bands:
            y_bands.append([w])
            continue
        band_yc = sum(item.y_center for item in y_bands[-1]) / len(y_bands[-1])
        if abs(w.y_center - band_yc) <= y_tol:
            y_bands[-1].append(w)
        else:
            y_bands.append([w])

    # Sort each y-band left-to-right and optionally split across wide horizontal gutters
    lines: List[List[WordPrediction]] = []
    for band in y_bands:
        band.sort(key=lambda w: w.bbox_norm[0])
        if max_x_gap_norm is None:
            lines.append(band)
            continue

        current_frag = [band[0]]
        for w in band[1:]:
            gap = w.bbox_norm[0] - current_frag[-1].bbox_norm[2]
            if gap > max_x_gap_norm:
                lines.append(current_frag)
                current_frag = [w]
            else:
                current_frag.append(w)
        lines.append(current_frag)

    return lines


def _find_vertical_gutters(
    words: Sequence[WordPrediction],
    region_x1: float,
    region_x2: float,
    cfg: ReadingOrderConfig,
) -> List[Tuple[float, float]]:
    """Find clean vertical whitespace gutters dividing a band into multi-line columns."""
    region_w = region_x2 - region_x1
    if region_w <= cfg.min_gutter_norm * 2 or len(words) < cfg.min_col_words * 2:
        return []

    bins = cfg.histogram_bins
    hist = np.zeros(bins, dtype=np.int32)
    for w in words:
        b1 = max(0, min(bins - 1, int(((w.bbox_norm[0] - region_x1) / region_w) * bins)))
        b2 = max(b1 + 1, min(bins, int(np.ceil(((w.bbox_norm[2] - region_x1) / region_w) * bins))))
        hist[b1:b2] += 1

    # Identify zero-occupancy runs strictly inside content span
    gutters: List[Tuple[float, float]] = []
    in_gap = False
    gap_start = 0
    for idx in range(bins):
        if hist[idx] == 0 and not in_gap:
            in_gap = True
            gap_start = idx
        elif hist[idx] > 0 and in_gap:
            in_gap = False
            g_x1 = region_x1 + (gap_start / bins) * region_w
            g_x2 = region_x1 + (idx / bins) * region_w
            if g_x1 > region_x1 + 0.01 and g_x2 < region_x2 - 0.01 and (g_x2 - g_x1) >= cfg.min_gutter_norm:
                gutters.append((g_x1, g_x2))

    # Filter gutters so BOTH sides contain multi-line stacked columns (prevents single-column false splits)
    valid_gutters: List[Tuple[float, float]] = []
    for gx1, gx2 in gutters:
        mid = (gx1 + gx2) / 2.0
        left_words = [w for w in words if w.bbox_norm[2] <= mid]
        right_words = [w for w in words if w.bbox_norm[0] >= mid]
        if len(left_words) < cfg.min_col_words or len(right_words) < cfg.min_col_words:
            continue

        left_lines = _group_words_into_lines(left_words, y_tol_ratio=cfg.line_y_tol_ratio)
        right_lines = _group_words_into_lines(right_words, y_tol_ratio=cfg.line_y_tol_ratio)
        left_h = max(w.bbox_norm[3] for w in left_words) - min(w.bbox_norm[1] for w in left_words)
        right_h = max(w.bbox_norm[3] for w in right_words) - min(w.bbox_norm[1] for w in right_words)

        if (
            len(left_lines) >= cfg.min_col_lines
            and len(right_lines) >= cfg.min_col_lines
            and left_h >= cfg.min_col_height_norm
            and right_h >= cfg.min_col_height_norm
        ):
            valid_gutters.append((gx1, gx2))

    return valid_gutters


def _recursive_layout_order(
    words: Sequence[WordPrediction],
    cfg: ReadingOrderConfig,
    depth: int = 0,
) -> Tuple[List[List[WordPrediction]], int]:
    """Recursively segment spanning banners vs multi-column zones and return ordered lines."""
    if not words:
        return [], 0

    region_x1 = min(w.bbox_norm[0] for w in words)
    region_x2 = max(w.bbox_norm[2] for w in words)
    region_w = max(1e-4, region_x2 - region_x1)

    # First test if the entire region already splits cleanly into K>=2 vertical columns
    direct_gutters = _find_vertical_gutters(words, region_x1, region_x2, cfg)
    if direct_gutters:
        split_points = [region_x1] + [(g[0] + g[1]) / 2.0 for g in direct_gutters] + [region_x2 + 1e-6]
        ordered_lines: List[List[WordPrediction]] = []
        max_cols = len(split_points) - 1
        for col_idx in range(len(split_points) - 1):
            c_x1, c_x2 = split_points[col_idx], split_points[col_idx + 1]
            col_words = [
                w
                for w in words
                if c_x1 <= ((w.bbox_norm[0] + w.bbox_norm[2]) / 2.0) < c_x2
            ]
            sub_lines, sub_cols = _recursive_layout_order(col_words, cfg, depth=depth + 1)
            ordered_lines.extend(sub_lines)
            max_cols = max(max_cols, sub_cols)
        return ordered_lines, max_cols

    # No direct full-height gutter: check for spanning lines (titles, abstracts, single-col text)
    # that sit above/below multi-column zones!
    heights = sorted(w.height_norm for w in words)
    median_h = heights[len(heights) // 2]
    max_frag_gap = max(cfg.min_gutter_norm, median_h * cfg.fragment_gap_ratio)

    rows = _group_words_into_lines(words, y_tol_ratio=cfg.line_y_tol_ratio, max_x_gap_norm=None)
    is_spanning: List[bool] = []

    for row in rows:
        frags = _group_words_into_lines(row, y_tol_ratio=cfg.line_y_tol_ratio, max_x_gap_norm=max_frag_gap)
        if len(frags) == 1:
            frag_span = frags[0][-1].bbox_norm[2] - frags[0][0].bbox_norm[0]
            # Single continuous fragment spanning a wide fraction of the region is a spanning line
            is_spanning.append(frag_span >= region_w * cfg.spanning_width_ratio)
        else:
            # Multiple separated fragments on the same row: check if any single fragment spans wide
            max_frag_span = max(f[-1].bbox_norm[2] - f[0].bbox_norm[0] for f in frags)
            is_spanning.append(max_frag_span >= region_w * cfg.spanning_width_ratio)

    # Only partition around spanning rows when we actually have a multi-row non-spanning body
    has_non_spanning = any(not s for s in is_spanning)
    has_spanning = any(is_spanning)

    if has_spanning and has_non_spanning and depth < 4:
        # Partition rows into contiguous zones of spanning vs non-spanning bands
        zones: List[Tuple[bool, List[WordPrediction]]] = []
        cur_span_flag = is_spanning[0]
        cur_words: List[WordPrediction] = list(rows[0])

        for row, span_flag in zip(rows[1:], is_spanning[1:]):
            if span_flag == cur_span_flag:
                cur_words.extend(row)
            else:
                zones.append((cur_span_flag, cur_words))
                cur_span_flag = span_flag
                cur_words = list(row)
        zones.append((cur_span_flag, cur_words))

        if len(zones) > 1:
            all_lines: List[List[WordPrediction]] = []
            detected_cols = 1
            for span_flag, zone_words in zones:
                if span_flag:
                    zone_lines = _group_words_into_lines(zone_words, y_tol_ratio=cfg.line_y_tol_ratio)
                    all_lines.extend(zone_lines)
                else:
                    sub_lines, sub_cols = _recursive_layout_order(zone_words, cfg, depth=depth + 1)
                    all_lines.extend(sub_lines)
                    detected_cols = max(detected_cols, sub_cols)
            return all_lines, detected_cols

    # Base case: single-column leaf -> preserve standard top-to-bottom, left-to-right line order
    leaf_lines = _group_words_into_lines(words, y_tol_ratio=cfg.line_y_tol_ratio)
    return leaf_lines, 1


def correct_reading_order(
    words: Sequence[WordPrediction],
    cfg: ReadingOrderConfig | None = None,
) -> Tuple[List[WordPrediction], List[str], Dict[str, Any]]:
    """Sort recognized words into layout-aware reading order (1, 2, or N columns)."""
    rcfg = cfg or ReadingOrderConfig()
    if not words:
        return [], [], {"columns_detected": 0, "lines_count": 0, "reordered_tokens": 0}

    lines, max_cols = _recursive_layout_order(list(words), cfg=rcfg)

    ordered: List[WordPrediction] = []
    text_lines: List[str] = []
    rank = 1
    for line_idx, line in enumerate(lines, start=1):
        line_tokens: List[str] = []
        for w in line:
            cloned = WordPrediction(
                word_id=w.word_id,
                text=w.text,
                confidence=w.confidence,
                bbox_norm=w.bbox_norm,
                bbox_px=w.bbox_px,
                reading_rank=rank,
                line_group=line_idx,
            )
            ordered.append(cloned)
            if w.text:
                line_tokens.append(w.text)
            rank += 1
        if line_tokens:
            text_lines.append(" ".join(line_tokens))

    reordered_count = sum(
        1 for orig, new in zip(words, ordered) if orig.word_id != new.word_id
    )
    layout_info = {
        "columns_detected": max_cols,
        "lines_count": len(text_lines),
        "reordered_tokens": reordered_count,
    }
    return ordered, text_lines, layout_info


class CustomOCRPipeline:
    """Integrated OCR pipeline combining fine-tuned DBNet, fine-tuned CRNN, and reading order."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.device_info: ComputeDeviceInfo = get_compute_device(prefer_gpu=self.config.prefer_gpu)
        self.device = torch.device(self.device_info.device_type)

        self.det_predictor, self.det_label = self._load_detector()
        self.reco_predictor, self.reco_label = self._load_recognizer()
        self.ocr_predictor = OCRPredictor(
            det_predictor=self.det_predictor,
            reco_predictor=self.reco_predictor,
            assume_straight_pages=True,
        ).to(self.device)
        self.ocr_predictor.eval()

        logger.info(
            "Initialized CustomOCRPipeline on %s | det=%s | reco=%s | prep=%s | reading_order=%s",
            self.device_info.device_name,
            self.det_label,
            self.reco_label,
            self.config.apply_preprocessing,
            self.config.apply_reading_order,
        )

    def _load_detector(self) -> Tuple[Any, str]:
        if self.config.det_checkpoint is not None and Path(self.config.det_checkpoint).exists():
            pred = detection_predictor(
                arch=self.config.det_arch,
                pretrained=False,
                pretrained_backbone=False,
            )
            ckpt = torch.load(self.config.det_checkpoint, map_location="cpu", weights_only=False)
            pred.model.load_state_dict(ckpt["model_state_dict"])
            label = f"finetuned:{Path(self.config.det_checkpoint).name}"
        else:
            pred = detection_predictor(arch=self.config.det_arch, pretrained=True)
            label = f"pretrained:{self.config.det_arch}"

        if hasattr(pred.model, "postprocessor"):
            pred.model.postprocessor.box_thresh = float(self.config.det_box_thresh)
            pred.model.postprocessor.bin_thresh = float(self.config.det_bin_thresh)

        return pred.to(self.device).eval(), label

    def _load_recognizer(self) -> Tuple[Any, str]:
        if self.config.reco_checkpoint is not None and Path(self.config.reco_checkpoint).exists():
            pred = recognition_predictor(
                arch=self.config.reco_arch,
                pretrained=False,
                pretrained_backbone=False,
            )
            ckpt = torch.load(self.config.reco_checkpoint, map_location="cpu", weights_only=False)
            pred.model.load_state_dict(ckpt["model_state_dict"])
            label = f"finetuned:{Path(self.config.reco_checkpoint).name}"
        else:
            pred = recognition_predictor(arch=self.config.reco_arch, pretrained=True)
            label = f"pretrained:{self.config.reco_arch}"

        return pred.to(self.device).eval(), label

    def _preprocess_pages(self, raw_pages: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Apply optional Week 2 denoising + deskewing while keeping 3-channel RGB."""
        processed: List[np.ndarray] = []
        for page in raw_pages:
            rgb = to_ocr_rgb(page)
            if not self.config.apply_preprocessing:
                processed.append(rgb)
                continue
            prep = preprocess_document(rgb, config=self.config.preprocessing_config)
            soft_deskewed, _ = deskew_image(prep.denoised)
            processed.append(to_ocr_rgb(soft_deskewed))
        return processed

    def run(self, document_input: str | Path | Sequence[np.ndarray] | np.ndarray) -> DocumentOCRResult:
        """Run end-to-end OCR on a document image, PDF, or list of RGB page arrays."""
        if isinstance(document_input, (str, Path)):
            source_str = str(document_input)
            raw_pages = load_document(document_input)
        elif isinstance(document_input, np.ndarray):
            source_str = "in_memory_page"
            raw_pages = [document_input]
        else:
            source_str = "in_memory_pages"
            raw_pages = list(document_input)

        pages = self._preprocess_pages(raw_pages)
        result = self.ocr_predictor(pages)
        exported = result.export()

        page_results: List[PageOCRResult] = []
        for idx, (page_img, page_dict) in enumerate(zip(pages, exported.get("pages", [])), start=1):
            img_h, img_w = page_img.shape[:2]
            raw_words: List[WordPrediction] = []
            wid = 1

            for block in page_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for w in line.get("words", []):
                        geom = np.asarray(w["geometry"], dtype=float)
                        if geom.shape == (2, 2):
                            x1_n, y1_n = float(geom[0, 0]), float(geom[0, 1])
                            x2_n, y2_n = float(geom[1, 0]), float(geom[1, 1])
                        else:
                            x1_n, y1_n = float(geom[:, 0].min()), float(geom[:, 1].min())
                            x2_n, y2_n = float(geom[:, 0].max()), float(geom[:, 1].max())
                        x1_n = max(0.0, min(1.0, x1_n))
                        y1_n = max(0.0, min(1.0, y1_n))
                        x2_n = max(0.0, min(1.0, x2_n))
                        y2_n = max(0.0, min(1.0, y2_n))
                        px = (
                            int(round(x1_n * img_w)),
                            int(round(y1_n * img_h)),
                            int(round(x2_n * img_w)),
                            int(round(y2_n * img_h)),
                        )
                        raw_words.append(
                            WordPrediction(
                                word_id=wid,
                                text=str(w.get("value", "")).strip(),
                                confidence=float(w.get("confidence", 0.0)),
                                bbox_norm=(x1_n, y1_n, x2_n, y2_n),
                                bbox_px=px,
                                reading_rank=wid,
                            )
                        )
                        wid += 1

            original_text = result.pages[idx - 1].render().strip()
            if self.config.apply_reading_order:
                ordered_words, text_lines, layout_summary = correct_reading_order(
                    raw_words, cfg=self.config.reading_order_config
                )
                corrected_text = "\n".join(text_lines)
            else:
                ordered_words = list(raw_words)
                corrected_text = original_text
                layout_summary = {"columns_detected": 1, "lines_count": len(original_text.splitlines()), "reordered_tokens": 0}

            page_results.append(
                PageOCRResult(
                    page_number=idx,
                    width=img_w,
                    height=img_h,
                    original_words=raw_words,
                    ordered_words=ordered_words,
                    original_text=original_text,
                    corrected_text=corrected_text,
                    layout_summary=layout_summary,
                )
            )

        orig_full = "\n\n".join(p.original_text for p in page_results).strip()
        corr_full = "\n\n".join(p.corrected_text for p in page_results).strip()

        return DocumentOCRResult(
            source_path=source_str,
            det_model_label=self.det_label,
            reco_model_label=self.reco_label,
            device=self.device_info.device_name,
            preprocessed=self.config.apply_preprocessing,
            pages=page_results,
            original_full_text=orig_full,
            corrected_full_text=corr_full,
        )


def render_reading_order_comparison(
    page_image: np.ndarray,
    page_result: PageOCRResult,
    output_path: Path,
    title: str = "Week 10 Reading Order Comparison",
) -> Path:
    """Visualize original vs corrected word reading order paths side-by-side."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 9.5))

    for ax, words, panel_title, color in (
        (axes[0], page_result.original_words, "1. Original OCR Reading Order", (210, 55, 55)),
        (
            axes[1],
            page_result.ordered_words,
            f"2. Corrected Reading Order (cols={page_result.layout_summary.get('columns_detected', 1)})",
            (24, 145, 70),
        ),
    ):
        vis = to_ocr_rgb(page_image).copy()
        centers: List[Tuple[int, int]] = []
        for idx, w in enumerate(words):
            x1, y1, x2, y2 = w.bbox_px
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            centers.append((cx, cy))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

        # Draw reading-order flow polyline connecting consecutive line/word centers
        if len(centers) >= 2:
            for c_a, c_b in zip(centers[:-1], centers[1:]):
                cv2.line(vis, c_a, c_b, (40, 100, 210), 1, cv2.LINE_AA)

        # Annotate sparse rank badges (first, every 15th, and last) for readability
        step = max(1, len(words) // 18)
        for rank_idx, (cx, cy) in enumerate(centers):
            if rank_idx == 0 or rank_idx == len(centers) - 1 or rank_idx % step == 0:
                cv2.circle(vis, (cx, cy), 8, color, -1)
                cv2.putText(
                    vis,
                    str(rank_idx + 1),
                    (cx - 7, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        ax.imshow(vis)
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path
