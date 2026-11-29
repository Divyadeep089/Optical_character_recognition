"""Text detection module using docTR DBNet (db_resnet50) for Week 3."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
from doctr.models import detection_predictor
import matplotlib
import numpy as np
import torch

from src.config import ComputeDeviceInfo, OUTPUT_DIR, ensure_project_directories, get_compute_device
from src.logger import get_logger
from src.ocr_baseline import load_document
from src.preprocessing import PreprocessingConfig, preprocess_document, to_ocr_rgb


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("detection")

DEFAULT_THRESHOLDS: Tuple[float, ...] = (0.3, 0.5, 0.7, 0.9)


@dataclass(frozen=True)
class DetectionBox:
    """Single detected text region produced by DBNet."""

    page_idx: int
    box_idx: int
    geometry_norm: Tuple[float, float, float, float]
    bbox_px: Tuple[int, int, int, int]
    confidence: float
    area_px: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialize detection box to a JSON-friendly dictionary."""
        return {
            "page_idx": self.page_idx,
            "box_idx": self.box_idx,
            "geometry_norm": [round(v, 4) for v in self.geometry_norm],
            "bbox_px": list(self.bbox_px),
            "confidence": round(self.confidence, 4),
            "area_px": self.area_px,
        }


@dataclass
class PageDetectionResult:
    """DBNet detection results and optional probability map for one page."""

    page_idx: int
    width: int
    height: int
    confidence_threshold: float
    boxes: List[DetectionBox] = field(default_factory=list)
    probability_map: np.ndarray | None = None

    @property
    def count(self) -> int:
        """Number of detected text regions above confidence_threshold."""
        return len(self.boxes)

    @property
    def mean_confidence(self) -> float:
        """Mean confidence across detected boxes on this page."""
        if not self.boxes:
            return 0.0
        return sum(b.confidence for b in self.boxes) / len(self.boxes)

    @property
    def min_confidence(self) -> float:
        """Minimum confidence across detected boxes on this page."""
        return min((b.confidence for b in self.boxes), default=0.0)

    @property
    def max_confidence(self) -> float:
        """Maximum confidence across detected boxes on this page."""
        return max((b.confidence for b in self.boxes), default=0.0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize page detection summary and boxes (excluding raw map array)."""
        return {
            "page_idx": self.page_idx,
            "width": self.width,
            "height": self.height,
            "confidence_threshold": self.confidence_threshold,
            "region_count": self.count,
            "mean_confidence": round(self.mean_confidence, 4),
            "min_confidence": round(self.min_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "boxes": [b.to_dict() for b in self.boxes],
        }


def load_detection_model(
    arch: str = "db_resnet50",
    pretrained: bool = True,
    box_thresh: float = 0.1,
    bin_thresh: float = 0.3,
    prefer_gpu: bool = True,
) -> Tuple[Any, ComputeDeviceInfo]:
    """Load pretrained docTR DBNet detector and configure postprocessor thresholds."""
    device_info = get_compute_device(prefer_gpu=prefer_gpu)
    predictor = detection_predictor(arch=arch, pretrained=pretrained)

    # Configure DBPostProcessor thresholds explicitly for reproducible filtering
    if hasattr(predictor.model, "postprocessor"):
        predictor.model.postprocessor.box_thresh = float(box_thresh)
        predictor.model.postprocessor.bin_thresh = float(bin_thresh)

    predictor = predictor.to(torch.device(device_info.device_type))
    logger.info(
        "Loaded DBNet detector (%s) on %s (box_thresh=%.2f, bin_thresh=%.2f)",
        arch,
        device_info.device_name,
        box_thresh,
        bin_thresh,
    )
    return predictor, device_info


def prepare_detection_images(
    inputs: str | Path | np.ndarray | Sequence[np.ndarray],
    apply_preprocessing: bool = False,
    preprocessing_config: PreprocessingConfig | None = None,
) -> List[np.ndarray]:
    """Normalize file paths or raw/preprocessed arrays into RGB uint8 page lists."""
    if isinstance(inputs, (str, Path)):
        raw_pages = load_document(inputs)
    elif isinstance(inputs, np.ndarray):
        raw_pages = [inputs]
    else:
        raw_pages = list(inputs)

    if not raw_pages:
        raise ValueError("No input images supplied for detection.")

    prepared: List[np.ndarray] = []
    for page in raw_pages:
        if apply_preprocessing:
            prep_res = preprocess_document(page, config=preprocessing_config)
            # Use denoised grayscale (or thresholded) converted to 3-channel RGB for DBNet
            prepared.append(to_ocr_rgb(prep_res.denoised))
        else:
            prepared.append(to_ocr_rgb(page))
    return prepared


def _parse_raw_page_boxes(
    raw_words: np.ndarray,
    page_idx: int,
    width: int,
    height: int,
    confidence_threshold: float,
) -> List[DetectionBox]:
    """Filter DBNet [x_min, y_min, x_max, y_max, conf] rows by confidence threshold."""
    boxes: List[DetectionBox] = []
    if raw_words.size == 0:
        return boxes

    box_idx = 0
    for row in raw_words:
        x_min, y_min, x_max, y_max, conf = (float(v) for v in row[:5])
        if conf < confidence_threshold:
            continue

        x_min = max(0.0, min(1.0, x_min))
        y_min = max(0.0, min(1.0, y_min))
        x_max = max(0.0, min(1.0, x_max))
        y_max = max(0.0, min(1.0, y_max))

        x1_px = int(round(x_min * width))
        y1_px = int(round(y_min * height))
        x2_px = int(round(x_max * width))
        y2_px = int(round(y_max * height))
        area_px = max(0, x2_px - x1_px) * max(0, y2_px - y1_px)

        boxes.append(
            DetectionBox(
                page_idx=page_idx,
                box_idx=box_idx,
                geometry_norm=(x_min, y_min, x_max, y_max),
                bbox_px=(x1_px, y1_px, x2_px, y2_px),
                confidence=conf,
                area_px=area_px,
            )
        )
        box_idx += 1
    return boxes


def detect_text_regions(
    predictor: Any,
    pages: Sequence[np.ndarray],
    confidence_threshold: float = 0.3,
    return_maps: bool = True,
) -> List[PageDetectionResult]:
    """Run DBNet inference on RGB page images and filter regions by confidence."""
    rgb_pages = [to_ocr_rgb(p) for p in pages]
    raw_output = predictor(rgb_pages, return_maps=return_maps)

    if return_maps:
        predictions, prob_maps = raw_output
    else:
        predictions = raw_output
        prob_maps = [None] * len(rgb_pages)

    results: List[PageDetectionResult] = []
    for page_idx, (page_img, pred_dict, prob_map) in enumerate(
        zip(rgb_pages, predictions, prob_maps)
    ):
        height, width = page_img.shape[:2]
        raw_words = np.asarray(pred_dict.get("words", np.empty((0, 5))), dtype=float)
        boxes = _parse_raw_page_boxes(
            raw_words=raw_words,
            page_idx=page_idx,
            width=width,
            height=height,
            confidence_threshold=confidence_threshold,
        )
        squeezed_map = (
            np.squeeze(prob_map).astype(np.float32) if prob_map is not None else None
        )
        results.append(
            PageDetectionResult(
                page_idx=page_idx,
                width=width,
                height=height,
                confidence_threshold=confidence_threshold,
                boxes=boxes,
                probability_map=squeezed_map,
            )
        )
    return results


def run_threshold_sweep(
    predictor: Any,
    pages: Sequence[np.ndarray],
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> Dict[float, List[PageDetectionResult]]:
    """Evaluate DBNet detection counts and scores across multiple confidence thresholds."""
    rgb_pages = [to_ocr_rgb(p) for p in pages]
    predictions, prob_maps = predictor(rgb_pages, return_maps=True)

    sweep_results: Dict[float, List[PageDetectionResult]] = {}
    for thresh in thresholds:
        t_val = float(thresh)
        page_results: List[PageDetectionResult] = []
        for page_idx, (page_img, pred_dict, prob_map) in enumerate(
            zip(rgb_pages, predictions, prob_maps)
        ):
            height, width = page_img.shape[:2]
            raw_words = np.asarray(pred_dict.get("words", np.empty((0, 5))), dtype=float)
            boxes = _parse_raw_page_boxes(
                raw_words=raw_words,
                page_idx=page_idx,
                width=width,
                height=height,
                confidence_threshold=t_val,
            )
            page_results.append(
                PageDetectionResult(
                    page_idx=page_idx,
                    width=width,
                    height=height,
                    confidence_threshold=t_val,
                    boxes=boxes,
                    probability_map=np.squeeze(prob_map).astype(np.float32),
                )
            )
        sweep_results[t_val] = page_results
    return sweep_results


def draw_detection_boxes(
    image: np.ndarray,
    boxes: Sequence[DetectionBox],
) -> np.ndarray:
    """Overlay DBNet bounding boxes color-coded by detection confidence."""
    annotated = to_ocr_rgb(image).copy()
    overlay = annotated.copy()
    thickness = max(2, int(round(min(annotated.shape[:2]) / 450)))

    for box in boxes:
        x1, y1, x2, y2 = box.bbox_px
        if box.confidence >= 0.7:
            color = (16, 150, 72)
        elif box.confidence >= 0.5:
            color = (30, 120, 215)
        elif box.confidence >= 0.3:
            color = (230, 145, 0)
        else:
            color = (210, 45, 45)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

    return cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0)


def create_detection_dashboard(
    original_image: np.ndarray,
    detection_result: PageDetectionResult,
    threshold_counts: Dict[float, int],
    output_path: Path,
    title: str = "Week 3 DBNet (db_resnet50) Text Detection Analysis",
) -> Path:
    """Create a 4-panel dashboard: Original, Boxes, Confidence Map, and Threshold Chart."""
    from matplotlib.patches import Patch

    output_path.parent.mkdir(parents=True, exist_ok=True)
    orig_rgb = to_ocr_rgb(original_image)
    boxes_img = draw_detection_boxes(orig_rgb, detection_result.boxes)

    fig, axes = plt.subplots(2, 2, figsize=(15, 13))

    # Panel 1: Original document
    axes[0, 0].imshow(orig_rgb)
    axes[0, 0].set_title("1. Original / Preprocessed Document", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    # Panel 2: Detection bounding boxes
    legend_handles = [
        Patch(facecolor="none", edgecolor=(16 / 255, 150 / 255, 72 / 255), linewidth=2, label="Conf >= 0.70"),
        Patch(facecolor="none", edgecolor=(30 / 255, 120 / 255, 215 / 255), linewidth=2, label="0.50 <= Conf < 0.70"),
        Patch(facecolor="none", edgecolor=(230 / 255, 145 / 255, 0.0), linewidth=2, label="0.30 <= Conf < 0.50"),
    ]
    axes[0, 1].imshow(boxes_img)
    axes[0, 1].set_title(
        f"2. DBNet Bounding Boxes (thresh={detection_result.confidence_threshold:.1f}, "
        f"count={detection_result.count}, mean_conf={detection_result.mean_confidence:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    axes[0, 1].legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.92)
    axes[0, 1].axis("off")

    # Panel 3: DBNet probability/confidence heatmap visualization
    if detection_result.probability_map is not None:
        pmap = detection_result.probability_map
        map_h, map_w = pmap.shape[:2]
        orig_h, orig_w = orig_rgb.shape[:2]
        # Undo docTR's preserve_aspect_ratio + symmetric_pad before resizing to page
        scale = min(map_w / orig_w, map_h / orig_h)
        unpad_w = max(1, int(round(orig_w * scale)))
        unpad_h = max(1, int(round(orig_h * scale)))
        pad_x = max(0, (map_w - unpad_w) // 2)
        pad_y = max(0, (map_h - unpad_h) // 2)
        cropped_map = pmap[pad_y : pad_y + unpad_h, pad_x : pad_x + unpad_w]
        resized_map = cv2.resize(
            cropped_map,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )
        axes[1, 0].imshow(orig_rgb, alpha=0.35)
        heat = axes[1, 0].imshow(resized_map, cmap="inferno", vmin=0.0, vmax=1.0, alpha=0.70)
        cbar = fig.colorbar(heat, ax=axes[1, 0], fraction=0.046, pad=0.04)
        cbar.set_label("DBNet Pixel Probability", fontsize=9)
    else:
        axes[1, 0].imshow(boxes_img)
    axes[1, 0].set_title("3. DBNet Probability & Confidence Heatmap", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    # Panel 4: Threshold comparison bar chart
    sorted_thresholds = sorted(threshold_counts.keys())
    counts = [threshold_counts[t] for t in sorted_thresholds]
    labels = [f"{t:.1f}" for t in sorted_thresholds]
    bar_colors = ["#2b6cb0", "#3182ce", "#dd6b20", "#c53030"][: len(labels)]
    bars = axes[1, 1].bar(labels, counts, color=bar_colors, width=0.55, edgecolor="#1a202c")
    axes[1, 1].set_title("4. Detected Regions vs. Confidence Threshold", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Confidence Threshold", fontsize=10)
    axes[1, 1].set_ylabel("Detected Text Regions", fontsize=10)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    y_max = max(counts) if counts and max(counts) > 0 else 10
    axes[1, 1].set_ylim(0, y_max * 1.18)

    for bar, count_val in zip(bars, counts):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (y_max * 0.02),
            str(count_val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved detection dashboard to %s", output_path)
    return output_path


def create_threshold_comparison_grid(
    original_image: np.ndarray,
    sweep_results: Dict[float, List[PageDetectionResult]],
    output_path: Path,
    page_idx: int = 0,
    title: str = "DBNet Detections Across Confidence Thresholds",
) -> Path:
    """Plot detected bounding boxes side-by-side for each tested threshold."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = sorted(sweep_results.keys())
    fig, axes = plt.subplots(1, len(thresholds), figsize=(4.8 * len(thresholds), 6.5))
    if len(thresholds) == 1:
        axes = [axes]

    for ax, thresh in zip(axes, thresholds):
        page_res = sweep_results[thresh][page_idx]
        vis = draw_detection_boxes(original_image, page_res.boxes)
        ax.imshow(vis)
        ax.set_title(
            f"Threshold >= {thresh:.1f}\nRegions: {page_res.count} | Mean: {page_res.mean_confidence:.3f}",
            fontsize=10,
            pad=8,
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_detection_results(
    sweep_results: Dict[float, List[PageDetectionResult]],
    pages: Sequence[np.ndarray],
    output_dir: Path = OUTPUT_DIR / "week3",
    prefix: str = "document",
    primary_threshold: float = 0.3,
) -> Dict[str, Path]:
    """Save JSON detection metrics, 4-panel dashboard, and threshold comparison chart."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_thresholds = sorted(sweep_results.keys())
    if primary_threshold not in sweep_results:
        primary_threshold = sorted_thresholds[0]

    # Build per-threshold region counts across all pages
    threshold_counts: Dict[float, int] = {
        t: sum(p.count for p in sweep_results[t]) for t in sorted_thresholds
    }

    payload = {
        "document_prefix": prefix,
        "architecture": "db_resnet50",
        "num_pages": len(pages),
        "threshold_region_counts": {str(k): v for k, v in threshold_counts.items()},
        "thresholds": {
            str(t): [p.to_dict() for p in sweep_results[t]]
            for t in sorted_thresholds
        },
    }

    json_path = output_dir / f"{prefix}_detections.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save 4-panel dashboard and threshold grid for the first page
    dashboard_path = output_dir / f"{prefix}_dashboard.png"
    create_detection_dashboard(
        original_image=pages[0],
        detection_result=sweep_results[primary_threshold][0],
        threshold_counts=threshold_counts,
        output_path=dashboard_path,
        title=f"Week 3 DBNet Detection Dashboard ({prefix})",
    )

    grid_path = output_dir / f"{prefix}_threshold_grid.png"
    create_threshold_comparison_grid(
        original_image=pages[0],
        sweep_results=sweep_results,
        output_path=grid_path,
        page_idx=0,
        title=f"Threshold Comparison ({prefix}): 0.3 vs 0.5 vs 0.7 vs 0.9",
    )

    return {
        "json": json_path,
        "dashboard": dashboard_path,
        "threshold_grid": grid_path,
    }
