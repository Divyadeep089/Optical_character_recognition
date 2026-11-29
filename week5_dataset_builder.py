"""Week 5 Main Execution Pipeline: Download, Inventory, docTR Pseudo-Labeling & Validation."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

from src.annotation_exporter import export_pseudo_label_outputs
from src.annotation_visualizer import generate_pseudo_label_previews
from src.confidence_analyzer import ConfidenceThresholds, analyze_pseudo_label_confidence
from src.config import DATASET_DIR, DATASET_RAW_DIR, OUTPUT_DIR, ensure_project_directories
from src.dataset_downloader import (
    DATASET_WORKING_DIR,
    RAW_METADATA_FILENAME,
    download_printed_document_dataset,
    sync_working_directory,
)
from src.dataset_validator import validate_dataset_and_pseudo_labels
from src.doctr_model import PretrainedDocTRRunner
from src.image_inventory import build_image_inventory
from src.logger import get_logger
from src.pseudo_label_generator import generate_dataset_pseudo_labels


logger = get_logger("week5_dataset_builder")


def run_week5_dataset_builder(
    target_count: int = 200,
    invoice_quota: int = 26,
    preview_count: int | None = 25,
    high_conf_thresh: float = 0.85,
    medium_conf_thresh: float = 0.60,
    force_ocr: bool = False,
    prefer_gpu: bool = True,
    raw_dir: Path = DATASET_RAW_DIR,
    working_dir: Path = DATASET_WORKING_DIR,
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Execute all 10 Week 5 dataset collection and pseudo-labeling steps in sequence."""
    ensure_project_directories()
    pseudo_dir = dataset_dir / "pseudo_labels"
    by_image_dir = pseudo_dir / "pseudo_labels_by_image"
    previews_dir = output_dir / "pseudo_label_previews"

    # 1. Find and download document images into dataset/raw/
    logger.info("Step 1/10: Downloading / verifying printed-document dataset (target=%d)...", target_count)
    download_info = download_printed_document_dataset(
        raw_dir=raw_dir,
        working_dir=working_dir,
        metadata_path=dataset_dir / RAW_METADATA_FILENAME,
        cache_dir=dataset_dir / ".download_cache",
        target_count=target_count,
        invoice_quota=invoice_quota,
    )

    # 2. Validate and inventory original images
    logger.info("Step 2/10: Validating raw images and writing image_inventory.csv...")
    inventory_res = build_image_inventory(
        raw_dir=raw_dir,
        metadata_path=dataset_dir / RAW_METADATA_FILENAME,
        inventory_csv_path=dataset_dir / "image_inventory.csv",
    )

    # 3. Preserve original images by syncing copies to dataset/working/
    logger.info("Step 3/10: Preserving originals and syncing dataset/working/...")
    sync_working_directory(raw_dir=raw_dir, working_dir=working_dir)

    # 4. Load pretrained docTR and run single-document smoke test
    logger.info("Step 4/10: Loading pretrained docTR (db_resnet50 + crnn_vgg16_bn)...")
    runner = PretrainedDocTRRunner(
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        prefer_gpu=prefer_gpu,
    )
    if not inventory_res["rows"]:
        raise RuntimeError("No valid images found in dataset/raw/ after download.")
    first_working_img = working_dir / inventory_res["rows"][0]["image_filename"]
    smoke_result = runner.run_smoke_test(first_working_img)

    # 5-6. Run OCR across all usable images (resumable) & extract words/boxes/confidences
    logger.info("Step 5-6/10: Generating word-level pseudo-labels across %d documents...", len(inventory_res["rows"]))
    gen_res = generate_dataset_pseudo_labels(
        inventory_rows=inventory_res["rows"],
        working_dir=working_dir,
        by_image_dir=by_image_dir,
        runner=runner,
        force=force_ocr,
        show_progress=True,
    )

    # 7. Analyze confidence tiers without deleting low-confidence predictions
    logger.info("Step 7/10: Analyzing confidence tiers and questionable documents...")
    thresholds = ConfidenceThresholds(
        high_min=high_conf_thresh,
        medium_min=medium_conf_thresh,
    )
    confidence_report = analyze_pseudo_label_confidence(
        per_image_annotations=gen_res["annotations"],
        output_json_path=output_dir / "week5_confidence_report.json",
        thresholds=thresholds,
    )

    # 8. Export combined pseudo_labels.json, per-image JSONs, and summary JSON
    logger.info("Step 8/10: Exporting pseudo-label JSON files and summary...")
    export_paths = export_pseudo_label_outputs(
        per_image_annotations=gen_res["annotations"],
        failed_images=gen_res["failed_images"],
        confidence_report=confidence_report,
        pseudo_labels_dir=pseudo_dir,
        by_image_dir=by_image_dir,
        doctr_version=runner.doctr_version,
        det_arch=runner.det_arch,
        reco_arch=runner.reco_arch,
    )

    # 9. Create annotated preview images (at least 20 random docs or all)
    logger.info("Step 9/10: Rendering annotated pseudo-label previews...")
    preview_paths = generate_pseudo_label_previews(
        per_image_annotations=gen_res["annotations"],
        working_dir=working_dir,
        output_dir=previews_dir,
        sample_count=preview_count,
        seed=42,
        thresholds=thresholds,
    )

    # 10. Validate outputs and produce final JSON + CSV reports
    logger.info("Step 10/10: Running dataset validation and writing final reports...")
    validation_report = validate_dataset_and_pseudo_labels(
        raw_dir=raw_dir,
        inventory_result=inventory_res,
        per_image_annotations=gen_res["annotations"],
        failed_images=gen_res["failed_images"],
        by_image_dir=by_image_dir,
        confidence_report=confidence_report,
        validation_report_path=output_dir / "week5_validation_report.json",
        questionable_csv_path=output_dir / "week5_questionable_documents.csv",
    )

    return {
        "download_info": download_info,
        "smoke_test": smoke_result.__dict__,
        "newly_processed_count": gen_res["newly_processed_count"],
        "resumed_count": gen_res["resumed_count"],
        "export_paths": {k: str(v) for k, v in export_paths.items()},
        "previews_generated": len(preview_paths),
        "confidence_report": confidence_report,
        "validation_report": validation_report,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI arguments for week5_dataset_builder.py."""
    parser = argparse.ArgumentParser(
        description="Week 5: Collect printed documents, generate docTR pseudo-labels, visualize, and validate."
    )
    parser.add_argument("--target-count", type=int, default=200, help="Target document count (150-300).")
    parser.add_argument("--invoice-quota", type=int, default=26, help="Max MIT invoices to include alongside FUNSD.")
    parser.add_argument("--preview-count", type=int, default=25, help="Number of random preview images (>=20).")
    parser.add_argument("--all-previews", action="store_true", help="Render previews for every document.")
    parser.add_argument("--high-conf", type=float, default=0.85, help="High-confidence lower bound.")
    parser.add_argument("--medium-conf", type=float, default=0.60, help="Medium-confidence lower bound.")
    parser.add_argument("--force", action="store_true", help="Re-run OCR even if per-image JSON exists.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    p_count = None if args.all_previews else max(20, args.preview_count)

    results = run_week5_dataset_builder(
        target_count=args.target_count,
        invoice_quota=args.invoice_quota,
        preview_count=p_count,
        high_conf_thresh=args.high_conf,
        medium_conf_thresh=args.medium_conf,
        force_ocr=args.force,
        prefer_gpu=not args.cpu,
    )

    val = results["validation_report"]
    conf = results["confidence_report"]
    print("\n=== WEEK 5 DATASET BUILDER SUMMARY ===")
    print(f"Downloaded / Raw Images : {val['downloaded_images_count']}")
    print(f"Processed Images        : {val['processed_images_count']} (new={results['newly_processed_count']}, resumed={results['resumed_count']})")
    print(f"Failed Images           : {val['failed_images_count']}")
    print(f"Total Recognized Words  : {val['recognized_words_count']}")
    print(f"Global Mean Confidence  : {conf['global_mean_confidence']:.4f}")
    print(f"Confidence Distribution : {conf['confidence_distribution']}")
    print(f"Questionable Documents  : {conf['questionable_documents_count']}")
    print(f"Annotated Previews      : {results['previews_generated']}")
    print(f"Validation Passed       : {val['validation_passed']}")
    sys.exit(0 if val["validation_passed"] else 1)
