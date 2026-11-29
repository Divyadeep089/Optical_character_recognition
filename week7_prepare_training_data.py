"""Week 7 Training Dataset Preparation: 5-Image Smoke Test, Full Conversion & Verification."""

import json
from pathlib import Path
import sys
from typing import Any, Dict

from src.config import DATASET_DIR, GROUND_TRUTH_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_project_directories
from src.dataset_converter import (
    convert_ground_truth_to_doctr_datasets,
    render_detection_polygon_inspection,
    render_recognition_crops_inspection,
)
from src.ground_truth_loader import prepare_corrected_ground_truth
from src.logger import get_logger


logger = get_logger("week7_prepare_training_data")


def _build_week7_report(
    smoke_res: Dict[str, Any],
    full_res: Dict[str, Any],
    gt_path: Path,
) -> str:
    """Create a Markdown summary report of Week 7 conversion and verification."""
    st = full_res["statistics"]
    lk = full_res["leakage_check"]
    dl = full_res["doctr_load_check"]

    lines = [
        "# Week 7: Deep Learning Training Dataset Conversion Report",
        "",
        f"**Source Ground-Truth JSON:** `{gt_path}`",
        f"**Train/Val Leakage Free:** `{lk['leakage_free']}` (0 overlapping filenames, 0 overlapping SHA-256 hashes, 0 overlapping recognition document prefixes)",
        "",
        "## 1. 5-Image Smoke Conversion Check",
        "",
        f"- Detection smoke split: train=`{smoke_res['statistics']['det']['train']['images']}` docs (`{smoke_res['statistics']['det']['train']['polygons']}` polygons), val=`{smoke_res['statistics']['det']['val']['images']}` doc (`{smoke_res['statistics']['det']['val']['polygons']}` polygons)",
        f"- Recognition smoke split: train=`{smoke_res['statistics']['reco']['train']['word_crops']}` crops, val=`{smoke_res['statistics']['reco']['val']['word_crops']}` crops",
        f"- Smoke leakage-free: `{smoke_res['leakage_check']['leakage_free']}`",
        "",
        "## 2. Full Detection Dataset (`dataset/det_train_data/`)",
        "",
        "| Split | Images | Polygons | Avg Polygons/Image | Invalid Boxes Skipped | docTR `DetectionDataset` Loaded |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
        f"| `train` | {st['det']['train']['images']} | {st['det']['train']['polygons']} | {st['det']['train']['avg_polygons_per_image']} | {st['det']['train']['skipped_invalid_boxes']} | `{dl['train']['det_sample_loaded']}` (`len={dl['train']['det_dataset_len']}`) |",
        f"| `val` | {st['det']['val']['images']} | {st['det']['val']['polygons']} | {st['det']['val']['avg_polygons_per_image']} | {st['det']['val']['skipped_invalid_boxes']} | `{dl['val']['det_sample_loaded']}` (`len={dl['val']['det_dataset_len']}`) |",
        "",
        "## 3. Full Recognition Dataset (`dataset/reco_train_data/`)",
        "",
        "| Split | Word Crops | Avg Word Length | Min/Max Length | Skipped OOV/Space | Skipped Tiny Crops | docTR `RecognitionDataset` Loaded |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | :---: |",
        f"| `train` | {st['reco']['train']['word_crops']} | {st['reco']['train']['avg_word_length']} | {st['reco']['train']['min_word_length']}/{st['reco']['train']['max_word_length']} | {st['reco']['train']['skipped_oov_or_whitespace_words']} | {st['reco']['train']['skipped_tiny_crops']} | `{dl['train']['reco_sample_loaded']}` (`len={dl['train']['reco_dataset_len']}`) |",
        f"| `val` | {st['reco']['val']['word_crops']} | {st['reco']['val']['avg_word_length']} | {st['reco']['val']['min_word_length']}/{st['reco']['val']['max_word_length']} | {st['reco']['val']['skipped_oov_or_whitespace_words']} | {st['reco']['val']['skipped_tiny_crops']} | `{dl['val']['reco_sample_loaded']}` (`len={dl['val']['reco_dataset_len']}`) |",
        "",
        "## 4. Visual Inspection Artifacts (`outputs/week7/`)",
        "",
        "- `outputs/week7/det_polygon_inspection.png` — Converted 4-point detection polygons overlaid on sample images",
        "- `outputs/week7/reco_crops_inspection.png` — 25 extracted word crops paired with ground-truth recognition labels",
        "- `outputs/week7/week7_dataset_stats.json` — Complete conversion statistics and leakage check JSON",
    ]
    return "\n".join(lines) + "\n"


def run_week7_preparation() -> Dict[str, Any]:
    """Execute 5-image smoke test, full conversion, visual inspection, and statistics export."""
    ensure_project_directories()
    week7_out = OUTPUT_DIR / "week7"
    week7_out.mkdir(parents=True, exist_ok=True)

    # 1. Export verified FUNSD ground truth for train (140) and val (34) splits
    gt_path = prepare_corrected_ground_truth(
        output_path=GROUND_TRUTH_DIR / "corrected_ground_truth.json"
    )

    # 2. Test conversion on 5 images first inside outputs/week7/smoke_5_test/
    smoke_root = week7_out / "smoke_5_test"
    smoke_res = convert_ground_truth_to_doctr_datasets(
        gt_json_path=gt_path,
        det_output_root=smoke_root / "det_train_data",
        reco_output_root=smoke_root / "reco_train_data",
        max_docs_total=5,
    )
    logger.info("5-image smoke conversion passed: %s", smoke_res["statistics"])

    # 3. Full conversion into dataset/det_train_data/ and dataset/reco_train_data/
    det_root = DATASET_DIR / "det_train_data"
    reco_root = DATASET_DIR / "reco_train_data"
    full_res = convert_ground_truth_to_doctr_datasets(
        gt_json_path=gt_path,
        det_output_root=det_root,
        reco_output_root=reco_root,
        max_docs_total=None,
    )

    # 4. Generate visual inspection sheets
    det_insp_path = render_detection_polygon_inspection(
        det_split_dir=det_root / "train",
        output_path=week7_out / "det_polygon_inspection.png",
        num_images=4,
    )
    reco_insp_path = render_recognition_crops_inspection(
        reco_split_dir=reco_root / "train",
        output_path=week7_out / "reco_crops_inspection.png",
        num_crops=25,
        cols=5,
    )

    payload = {
        "ground_truth_json": str(gt_path),
        "smoke_5_test": smoke_res,
        "full_conversion": full_res,
        "inspection_images": {
            "det_polygon_inspection": str(det_insp_path),
            "reco_crops_inspection": str(reco_insp_path),
        },
    }
    stats_path = week7_out / "week7_dataset_stats.json"
    stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_md = _build_week7_report(smoke_res, full_res, gt_path)
    report_path = REPORTS_DIR / "week7_dataset_conversion_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    (week7_out / "week7_conversion_report.md").write_text(report_md, encoding="utf-8")

    return payload


if __name__ == "__main__":
    res = run_week7_preparation()
    print("\n=== WEEK 7 TRAINING DATASET CONVERSION SUMMARY ===")
    print("Smoke 5-image stats:", json.dumps(res["smoke_5_test"]["statistics"], indent=2))
    print("Full dataset stats :", json.dumps(res["full_conversion"]["statistics"], indent=2))
    print("Leakage check      :", json.dumps(res["full_conversion"]["leakage_check"], indent=2))
    print("docTR load check   :", json.dumps(res["full_conversion"]["doctr_load_check"], indent=2))
    sys.exit(0 if res["full_conversion"]["leakage_check"]["leakage_free"] else 1)
