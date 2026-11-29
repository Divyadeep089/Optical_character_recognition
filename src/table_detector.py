"""Morphological table-region detector using OpenCV adaptive thresholding (Week 11)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.logger import get_logger
from src.preprocessing import to_ocr_rgb


logger = get_logger("table_detector")


TABLE_DETECTION_LIMITATIONS: List[str] = [
    "Borderless tables separated solely by whitespace (without ruled horizontal and vertical lines) are not detected by morphological line-kernel filtering.",
    "Faint, heavily broken, or dotted grid lines can fragment or fail to register intersections unless line-closing bridges gaps.",
    "Skewed pages (>2-3 degrees) misalign axis-aligned (40,1) and (1,40) kernels and require deskewing beforehand.",
    "Full-page outer form borders can merge multiple sub-tables if border filtering or hierarchy checks are disabled.",
]


@dataclass(frozen=True)
class TableDetectionConfig:
    """Configuration for morphological horizontal/vertical line table detection."""

    adaptive_block_size: int = 15
    adaptive_c: int = -2
    horizontal_kernel_len: int = 40
    vertical_kernel_len: int = 40
    bridge_kernel_size: int = 5
    min_table_area_px: int = 2500
    min_table_width_px: int = 80
    min_table_height_px: int = 40
    max_page_area_ratio: float = 0.94
    min_horizontal_coverage: int = 2
    min_vertical_coverage: int = 2
    min_intersections: int = 2


@dataclass
class TableRegion:
    """Single detected table candidate bounding box and line-grid statistics."""

    table_id: int
    bbox_px: Tuple[int, int, int, int]
    bbox_norm: Tuple[float, float, float, float]
    intersections: int
    horizontal_line_count: int
    vertical_line_count: int
    area_ratio: float
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_id": self.table_id,
            "bbox_px": list(self.bbox_px),
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "intersections": self.intersections,
            "horizontal_line_count": self.horizontal_line_count,
            "vertical_line_count": self.vertical_line_count,
            "area_ratio": round(self.area_ratio, 4),
            "confidence": round(self.confidence, 4),
        }


@dataclass
class TableDetectionResult:
    """Per-page morphological masks and filtered candidate table regions."""

    width: int
    height: int
    tables: List[TableRegion]
    horizontal_mask: np.ndarray
    vertical_mask: np.ndarray
    combined_mask: np.ndarray


def _count_1d_runs(projection: np.ndarray, threshold: float) -> int:
    """Count distinct separated peaks along a 1D mask projection."""
    active = projection >= threshold
    count = 0
    in_run = False
    for flag in active:
        if flag and not in_run:
            count += 1
            in_run = True
        elif not flag:
            in_run = False
    return count


def detect_tables(
    image: np.ndarray,
    config: TableDetectionConfig | None = None,
) -> TableDetectionResult:
    """Detect ruled table regions using adaptive thresholding and (40,1)/(1,40) kernels."""
    cfg = config or TableDetectionConfig()
    rgb = to_ocr_rgb(image)
    img_h, img_w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    block_size = cfg.adaptive_block_size if cfg.adaptive_block_size % 2 == 1 else cfg.adaptive_block_size + 1
    binary_inv = cv2.adaptiveThreshold(
        cv2.bitwise_not(gray),
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        cfg.adaptive_c,
    )

    h_len = max(10, min(cfg.horizontal_kernel_len, max(12, img_w // 4)))
    v_len = max(10, min(cfg.vertical_kernel_len, max(12, img_h // 4)))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    # Extract horizontal and vertical line structures independently
    horiz_eroded = cv2.erode(binary_inv, horiz_kernel, iterations=1)
    horiz_mask = cv2.dilate(horiz_eroded, horiz_kernel, iterations=1)

    vert_eroded = cv2.erode(binary_inv, vert_kernel, iterations=1)
    vert_mask = cv2.dilate(vert_eroded, vert_kernel, iterations=1)

    # Slight directional dilation to bridge minor broken corners before merging
    horiz_mask = cv2.dilate(horiz_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.bridge_kernel_size, 3)))
    vert_mask = cv2.dilate(vert_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, cfg.bridge_kernel_size)))

    combined = cv2.addWeighted(horiz_mask, 0.5, vert_mask, 0.5, 0.0)
    _, combined_bin = cv2.threshold(combined, 64, 255, cv2.THRESH_BINARY)
    intersections_mask = cv2.bitwise_and(horiz_mask, vert_mask)

    contours, _ = cv2.findContours(combined_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: List[Tuple[int, int, int, int, int, int, int]] = []
    page_area = max(1, img_w * img_h)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        area_ratio = area / float(page_area)
        if (
            area < cfg.min_table_area_px
            or w < cfg.min_table_width_px
            or h < cfg.min_table_height_px
            or area_ratio > cfg.max_page_area_ratio
        ):
            continue

        roi_h = horiz_mask[y : y + h, x : x + w]
        roi_v = vert_mask[y : y + h, x : x + w]
        roi_int = intersections_mask[y : y + h, x : x + w]

        int_components, _ = cv2.connectedComponents((roi_int > 0).astype(np.uint8))
        num_intersections = max(0, int(int_components) - 1)

        # Count horizontal row lines (>= 35% of box width) and vertical column lines (>= 35% height)
        h_line_count = _count_1d_runs((roi_h > 0).sum(axis=1), threshold=max(12.0, 0.35 * w))
        v_line_count = _count_1d_runs((roi_v > 0).sum(axis=0), threshold=max(12.0, 0.35 * h))

        if (
            num_intersections >= cfg.min_intersections
            and h_line_count >= cfg.min_horizontal_coverage
            and v_line_count >= cfg.min_vertical_coverage
        ):
            candidates.append((y, x, x + w, y + h, num_intersections, h_line_count, v_line_count))

    # Sort detected tables top-to-bottom, left-to-right
    candidates.sort(key=lambda item: (item[0], item[1]))

    tables: List[TableRegion] = []
    for idx, (y1, x1, x2, y2, n_int, h_cnt, v_cnt) in enumerate(candidates, start=1):
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(page_area)
        conf = min(0.99, 0.50 + 0.08 * min(n_int, 6) + 0.03 * min(h_cnt + v_cnt, 10))
        tables.append(
            TableRegion(
                table_id=idx,
                bbox_px=(x1, y1, x2, y2),
                bbox_norm=(x1 / img_w, y1 / img_h, x2 / img_w, y2 / img_h),
                intersections=n_int,
                horizontal_line_count=h_cnt,
                vertical_line_count=v_cnt,
                area_ratio=area_ratio,
                confidence=float(conf),
            )
        )

    return TableDetectionResult(
        width=img_w,
        height=img_h,
        tables=tables,
        horizontal_mask=horiz_mask,
        vertical_mask=vert_mask,
        combined_mask=combined_bin,
    )


def draw_table_overlay(
    image: np.ndarray,
    tables: Sequence[TableRegion],
    color: Tuple[int, int, int] = (220, 40, 40),
) -> np.ndarray:
    """Render semi-transparent table highlights and bounding boxes onto an RGB image."""
    vis = to_ocr_rgb(image).copy()
    if not tables:
        return vis

    overlay = vis.copy()
    for tbl in tables:
        x1, y1, x2, y2 = tbl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    vis = cv2.addWeighted(overlay, 0.14, vis, 0.86, 0.0)
    thickness = max(2, min(vis.shape[:2]) // 350)
    for tbl in tables:
        x1, y1, x2, y2 = tbl.bbox_px
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        label = f"Table #{tbl.table_id} ({tbl.horizontal_line_count}H x {tbl.vertical_line_count}V)"
        ty = max(20, y1 - 8)
        cv2.rectangle(vis, (x1, max(0, ty - 16)), (min(vis.shape[1] - 1, x1 + 195), ty + 4), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def save_table_overlay(
    image: np.ndarray,
    tables: Sequence[TableRegion],
    output_path: Path,
) -> Path:
    """Save table bounding-box overlay PNG cleanly."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vis = draw_table_overlay(image, tables)
    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return output_path
