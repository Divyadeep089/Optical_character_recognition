"""Annotated preview generator for visual inspection of pseudo-labels (Week 5)."""

from pathlib import Path
import random
from typing import Any, Dict, List, Sequence

import cv2

from src.confidence_analyzer import ConfidenceThresholds, classify_confidence
from src.logger import get_logger
from src.preprocessing import load_image


logger = get_logger("annotation_visualizer")

TIER_COLORS_BGR = {
    "high": (38, 150, 24),
    "medium": (0, 145, 230),
    "low": (45, 45, 215),
}


def render_annotated_preview(
    image_path: Path,
    annotation_doc: Dict[str, Any],
    output_path: Path,
    thresholds: ConfidenceThresholds | None = None,
) -> Path:
    """Draw confidence-coded bounding boxes and recognized text onto a working image copy."""
    cfg = thresholds or ConfidenceThresholds()
    rgb = load_image(image_path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = bgr.shape[:2]

    font_scale = max(0.32, min(0.55, img_w / 2400.0))
    thickness = max(1, int(round(min(img_h, img_w) / 600)))

    for word in annotation_doc.get("words", []):
        x1, y1, x2, y2 = (int(v) for v in word["bbox_pixel"])
        conf = float(word.get("confidence", 0.0))
        tier = classify_confidence(conf, cfg)
        color = TIER_COLORS_BGR[tier]

        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness)

        label = str(word.get("text", ""))[:24]
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = max(th + 2, y1 - 2)
            # Subtle white label backdrop so overlaid recognized text stays readable
            cv2.rectangle(
                bgr,
                (x1, max(0, ty - th - 2)),
                (min(img_w, x1 + tw + 2), min(img_h, ty + 2)),
                (255, 255, 255),
                -1,
            )
            cv2.putText(
                bgr,
                label,
                (x1 + 1, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), bgr)
    return output_path


def generate_pseudo_label_previews(
    per_image_annotations: Sequence[Dict[str, Any]],
    working_dir: Path,
    output_dir: Path,
    sample_count: int | None = 25,
    seed: int = 42,
    thresholds: ConfidenceThresholds | None = None,
) -> List[Path]:
    """Create annotated preview PNGs for randomly sampled (at least 20) or all documents."""
    output_dir.mkdir(parents=True, exist_ok=True)
    docs = list(per_image_annotations)
    if not docs:
        return []

    if sample_count is not None and sample_count < len(docs):
        rng = random.Random(seed)
        selected = rng.sample(docs, sample_count)
    else:
        selected = docs

    saved_paths: List[Path] = []
    for doc in selected:
        img_name = doc["image"]
        src_path = working_dir / img_name
        if not src_path.exists():
            logger.warning("Skipping preview for missing working file %s", src_path)
            continue
        out_path = output_dir / f"preview_{Path(img_name).stem}.png"
        render_annotated_preview(
            image_path=src_path,
            annotation_doc=doc,
            output_path=out_path,
            thresholds=thresholds,
        )
        saved_paths.append(out_path)

    logger.info("Generated %d annotated preview image(s) in %s", len(saved_paths), output_dir)
    return saved_paths
