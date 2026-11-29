"""Resumable word-level pseudo-label generator using pretrained docTR (Week 5)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from src.doctr_model import PretrainedDocTRRunner
from src.logger import get_logger


logger = get_logger("pseudo_label_generator")


def _clamp_coordinates(
    geometry: Any,
    width: int,
    height: int,
) -> Tuple[List[float], List[int]]:
    """Convert docTR normalized geometry to clamped normalized and pixel [x_min, y_min, x_max, y_max]."""
    arr = np.asarray(geometry, dtype=float)
    if arr.shape == (2, 2):
        x1_n, y1_n = float(arr[0, 0]), float(arr[0, 1])
        x2_n, y2_n = float(arr[1, 0]), float(arr[1, 1])
    else:
        x1_n, y1_n = float(arr[:, 0].min()), float(arr[:, 1].min())
        x2_n, y2_n = float(arr[:, 0].max()), float(arr[:, 1].max())

    x1_n = max(0.0, min(1.0, x1_n))
    y1_n = max(0.0, min(1.0, y1_n))
    x2_n = max(0.0, min(1.0, x2_n))
    y2_n = max(0.0, min(1.0, y2_n))

    x1_px = max(0, min(width, int(round(x1_n * width))))
    y1_px = max(0, min(height, int(round(y1_n * height))))
    x2_px = max(0, min(width, int(round(x2_n * width))))
    y2_px = max(0, min(height, int(round(y2_n * height))))

    if x2_px <= x1_px and x1_px < width:
        x2_px = x1_px + 1
    if y2_px <= y1_px and y1_px < height:
        y2_px = y1_px + 1

    norm_box = [round(x1_n, 4), round(y1_n, 4), round(x2_n, 4), round(y2_n, 4)]
    px_box = [x1_px, y1_px, x2_px, y2_px]
    return norm_box, px_box


def _load_existing_valid_json(
    json_path: Path,
    expected_filename: str,
    expected_width: int,
    expected_height: int,
) -> Dict[str, Any] | None:
    """Return cached per-image pseudo-label JSON if valid and consistent, else None."""
    if not json_path.exists():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if (
            payload.get("image") == expected_filename
            and int(payload.get("image_width", -1)) == expected_width
            and int(payload.get("image_height", -1)) == expected_height
            and isinstance(payload.get("words"), list)
        ):
            return payload
    except Exception:
        return None
    return None


def generate_dataset_pseudo_labels(
    inventory_rows: Sequence[Dict[str, Any]],
    working_dir: Path,
    by_image_dir: Path,
    runner: PretrainedDocTRRunner,
    force: bool = False,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run pretrained docTR OCR over all inventoried images with resumable caching."""
    by_image_dir.mkdir(parents=True, exist_ok=True)

    annotations: List[Dict[str, Any]] = []
    failed_images: List[Dict[str, Any]] = []
    resumed_count = 0
    newly_processed_count = 0

    iterator = tqdm(
        inventory_rows,
        desc="Generating docTR pseudo-labels",
        unit="doc",
        disable=not show_progress,
    )

    for row in iterator:
        img_name = row["image_filename"]
        img_width = int(row["width"])
        img_height = int(row["height"])
        work_path = working_dir / img_name
        per_image_json = by_image_dir / f"{Path(img_name).stem}.json"

        if not force:
            cached = _load_existing_valid_json(
                per_image_json,
                expected_filename=img_name,
                expected_width=img_width,
                expected_height=img_height,
            )
            if cached is not None:
                annotations.append(cached)
                resumed_count += 1
                continue

        try:
            if not work_path.exists():
                raise FileNotFoundError(f"Working copy missing: {work_path}")

            prediction = runner.predict_image_file(work_path)
            exported = prediction["exported"]
            pages = exported.get("pages", [])

            words_payload: List[Dict[str, Any]] = []
            for page_num, page_dict in enumerate(pages, start=1):
                for block_num, block_dict in enumerate(page_dict.get("blocks", []), start=1):
                    for line_num, line_dict in enumerate(block_dict.get("lines", []), start=1):
                        for word_num, word_dict in enumerate(line_dict.get("words", []), start=1):
                            norm_box, px_box = _clamp_coordinates(
                                word_dict["geometry"],
                                width=img_width,
                                height=img_height,
                            )
                            words_payload.append(
                                {
                                    "image_filename": img_name,
                                    "page_number": page_num,
                                    "block_number": block_num,
                                    "line_number": line_num,
                                    "word_number": word_num,
                                    "text": str(word_dict.get("value", "")),
                                    "bbox_pixel": px_box,
                                    "bbox_normalized": norm_box,
                                    "confidence": round(float(word_dict.get("confidence", 0.0)), 4),
                                }
                            )

            doc_record = {
                "image": img_name,
                "image_width": img_width,
                "image_height": img_height,
                "source_dataset": row.get("source_dataset", "unknown"),
                "ocr_engine": "docTR",
                "doctr_version": runner.doctr_version,
                "det_arch": runner.det_arch,
                "reco_arch": runner.reco_arch,
                "pretrained": True,
                "is_preliminary_pseudo_label": True,
                "annotation_status": "pseudo_label",
                "word_count": len(words_payload),
                "words": words_payload,
            }

            # Save immediately per document so interrupted runs resume cleanly
            per_image_json.write_text(
                json.dumps(doc_record, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            annotations.append(doc_record)
            newly_processed_count += 1

        except Exception as exc:
            logger.error("Failed OCR processing for %s: %s", img_name, exc)
            failed_images.append(
                {
                    "image_filename": img_name,
                    "source_dataset": row.get("source_dataset", "unknown"),
                    "error": str(exc),
                }
            )

    logger.info(
        "Pseudo-labeling complete: %d processed (%d newly run, %d resumed), %d failed.",
        len(annotations),
        newly_processed_count,
        resumed_count,
        len(failed_images),
    )
    return {
        "annotations": annotations,
        "failed_images": failed_images,
        "newly_processed_count": newly_processed_count,
        "resumed_count": resumed_count,
    }
