"""Week 5 CLI: Dataset import, 80:20 split, pseudo-labeling, and status report."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

from src.annotation import AnnotationManager
from src.config import (
    DATASET_RAW_DIR,
    DATASET_TRAIN_DIR,
    DATASET_VAL_DIR,
    GROUND_TRUTH_DIR,
    OUTPUT_DIR,
    ensure_project_directories,
)
from src.dataset_prep import (
    discover_raw_images,
    generate_pseudo_labels,
    import_document_images,
    split_train_val_documents,
)
from src.logger import get_logger


logger = get_logger("week5_dataset_pipeline")


def _build_week5_report(summary: Dict[str, Any], import_guide_needed: bool) -> str:
    """Create a clear Markdown dataset summary and import guide."""
    lines = [
        "# Week 5: Dataset Preparation & Pseudo-Labeling Report",
        "",
        "## Dataset Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Status | `{summary['dataset_state']}` |",
        f"| Total Images (`dataset/raw/`) | {summary['total_images']} |",
        f"| Training Images (`dataset/train/`) | {summary['training_images']} |",
        f"| Validation Images (`dataset/val/`) | {summary['validation_images']} |",
        f"| Total Recognized Words | {summary['total_recognized_words']} |",
        f"| Words Flagged for Review | {summary['words_flagged_for_review']} |",
        f"| Annotation Status Counts | `{summary['annotation_status_counts']}` |",
        "",
    ]

    if import_guide_needed:
        lines.extend(
            [
                "## How to Import Your Real Dataset (150-300 Printed Documents)",
                "",
                "No synthetic dataset images or ground-truth labels were invented. To prepare your dataset:",
                "",
                "1. Place 150-300 real printed document images (`.png`, `.jpg`, `.jpeg`, `.tif`, `.bmp`) into:",
                f"   `{DATASET_RAW_DIR}`",
                "   *(Or pass `--import-dir <your_folder>` to copy them safely without modifying originals.)*",
                "2. Run the Week 5 pipeline:",
                "   ```powershell",
                "   python week5_dataset_pipeline.py",
                "   ```",
                "3. Review and correct preliminary pseudo-labels in `ground_truth/annotations.json` using `AnnotationManager` (`src/annotation.py`), then export verified ground truth with `export_ground_truth_json()`.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Next Step: Manual Verification of Preliminary Pseudo-Labels",
                "",
                "- Preliminary pseudo-labels were saved to `ground_truth/pseudo_labels.json` and `ground_truth/annotations.json`.",
                "- Original files in `dataset/raw/` remain untouched.",
                "- Use `AnnotationManager` (`src/annotation.py`) to inspect low-confidence words, correct text/bounding boxes, mark pages as `verified`, and export `ground_truth/ground_truth.json`.",
                "",
            ]
        )

    return "\n".join(lines)


def run_week5_pipeline(
    import_dir: Path | None = None,
    raw_dir: Path = DATASET_RAW_DIR,
    train_dir: Path = DATASET_TRAIN_DIR,
    val_dir: Path = DATASET_VAL_DIR,
    ground_truth_dir: Path = GROUND_TRUTH_DIR,
    output_dir: Path = OUTPUT_DIR / "week5",
    train_ratio: float = 0.8,
    seed: int = 42,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run Week 5 dataset preparation, 80:20 split, pseudo-labeling, and reporting."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    import_info = None
    if import_dir is not None:
        import_info = import_document_images(import_dir, raw_dir=raw_dir)

    raw_images = discover_raw_images(raw_dir)

    if not raw_images:
        summary = {
            "dataset_state": "awaiting_real_documents",
            "total_images": 0,
            "training_images": 0,
            "validation_images": 0,
            "unassigned_images": 0,
            "total_recognized_words": 0,
            "corrected_words": 0,
            "bbox_corrected_words": 0,
            "words_flagged_for_review": 0,
            "annotation_status_counts": {
                "corrected": 0,
                "in_review": 0,
                "pseudo_label": 0,
                "verified": 0,
            },
            "import_info": import_info,
        }
        summary_json_path = output_dir / "dataset_summary.json"
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        report_md = _build_week5_report(summary, import_guide_needed=True)
        report_path = output_dir / "week5_dataset_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        logger.warning("dataset/raw/ is empty. Saved import instructions to %s", report_path)
        return {
            "summary": summary,
            "summary_json": summary_json_path,
            "report_md": report_path,
        }

    split_info = split_train_val_documents(
        raw_images,
        train_dir=train_dir,
        val_dir=val_dir,
        train_ratio=train_ratio,
        seed=seed,
        copy_files=True,
    )

    pseudo_path = ground_truth_dir / "pseudo_labels.json"
    pseudo_doc = generate_pseudo_labels(
        raw_images,
        output_json_path=pseudo_path,
        split_map=split_info["split_map"],
        prefer_gpu=prefer_gpu,
    )

    annotations_path = ground_truth_dir / "annotations.json"
    manager = AnnotationManager(pseudo_doc)
    manager.save(annotations_path)

    ann_summary = manager.get_summary()
    summary = {
        "dataset_state": (
            "ready_target_met"
            if 150 <= ann_summary["total_images"] <= 300
            else "ready_partial_dataset"
        ),
        **ann_summary,
        "total_documents": split_info["total_documents"],
        "train_documents_count": len(split_info["train_documents"]),
        "val_documents_count": len(split_info["val_documents"]),
        "import_info": import_info,
        "pseudo_labels_json": str(pseudo_path),
        "annotations_json": str(annotations_path),
    }

    summary_json_path = output_dir / "dataset_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = output_dir / "week5_dataset_report.md"
    report_path.write_text(
        _build_week5_report(summary, import_guide_needed=ann_summary["total_images"] < 150),
        encoding="utf-8",
    )

    return {
        "summary": summary,
        "split_info": split_info,
        "summary_json": summary_json_path,
        "report_md": report_path,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI arguments for Week 5 dataset pipeline."""
    parser = argparse.ArgumentParser(
        description="Week 5: Import document images, split 80:20, and generate docTR pseudo-labels."
    )
    parser.add_argument(
        "--import-dir",
        type=Path,
        default=None,
        help="Optional source directory of 150-300 document images to copy into dataset/raw/.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Document-level train split ratio (default: 0.8).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    out = run_week5_pipeline(
        import_dir=args.import_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        prefer_gpu=not args.cpu,
    )
    print("\n=== WEEK 5 DATASET SUMMARY ===")
    print(json.dumps(out["summary"], indent=2))
    print(f"\nReport saved to: {out['report_md']}")
    sys.exit(0)
