"""Unit and integration tests for the Week 5 dataset builder modules."""

import csv
import json
from pathlib import Path
import shutil

from demo.generate_sample_docs import ensure_sample_documents
from src.annotation_exporter import export_pseudo_label_outputs
from src.annotation_visualizer import generate_pseudo_label_previews
from src.confidence_analyzer import ConfidenceThresholds, analyze_pseudo_label_confidence
from src.dataset_downloader import sync_working_directory
from src.dataset_validator import validate_dataset_and_pseudo_labels
from src.doctr_model import PretrainedDocTRRunner
from src.image_inventory import build_image_inventory
from src.pseudo_label_generator import generate_dataset_pseudo_labels


def test_week5_builder_modules_end_to_end_and_resumable(tmp_path: Path) -> None:
    """Verify inventory, working sync, resumable pseudo-labeling, preview, and validation."""
    samples = ensure_sample_documents(tmp_path / "seed")
    raw_dir = tmp_path / "dataset" / "raw"
    working_dir = tmp_path / "dataset" / "working"
    pseudo_dir = tmp_path / "dataset" / "pseudo_labels"
    by_image_dir = pseudo_dir / "pseudo_labels_by_image"
    previews_dir = tmp_path / "outputs" / "pseudo_label_previews"
    raw_dir.mkdir(parents=True)

    meta = {}
    for idx in range(3):
        name = f"doc_{idx + 1:03d}.png"
        shutil.copy2(samples["png"], raw_dir / name)
        meta[name] = {
            "image_filename": name,
            "source_dataset": "unit_test_fixture",
            "source_reference": "local_fixture",
            "license": "test",
        }
    meta_path = tmp_path / "dataset" / "raw_sources_metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    synced = sync_working_directory(raw_dir=raw_dir, working_dir=working_dir)
    assert synced == 3

    inv = build_image_inventory(
        raw_dir=raw_dir,
        metadata_path=meta_path,
        inventory_csv_path=tmp_path / "dataset" / "image_inventory.csv",
    )
    assert inv["valid_images"] == 3
    with (tmp_path / "dataset" / "image_inventory.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 3

    runner = PretrainedDocTRRunner(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", prefer_gpu=True)
    smoke = runner.run_smoke_test(working_dir / "doc_001.png")
    assert smoke.words_detected >= 50

    # First run processes all 3 documents
    gen1 = generate_dataset_pseudo_labels(
        inventory_rows=inv["rows"],
        working_dir=working_dir,
        by_image_dir=by_image_dir,
        runner=runner,
        force=False,
        show_progress=False,
    )
    assert gen1["newly_processed_count"] == 3
    assert gen1["resumed_count"] == 0

    # Second run must resume all 3 documents from cached per-image JSONs
    gen2 = generate_dataset_pseudo_labels(
        inventory_rows=inv["rows"],
        working_dir=working_dir,
        by_image_dir=by_image_dir,
        runner=runner,
        force=False,
        show_progress=False,
    )
    assert gen2["newly_processed_count"] == 0
    assert gen2["resumed_count"] == 3

    conf_rep = analyze_pseudo_label_confidence(
        gen2["annotations"],
        output_json_path=tmp_path / "outputs" / "week5_confidence_report.json",
        thresholds=ConfidenceThresholds(high_min=0.85, medium_min=0.60),
    )
    assert conf_rep["total_words"] > 0

    exports = export_pseudo_label_outputs(
        per_image_annotations=gen2["annotations"],
        failed_images=gen2["failed_images"],
        confidence_report=conf_rep,
        pseudo_labels_dir=pseudo_dir,
        by_image_dir=by_image_dir,
        doctr_version=runner.doctr_version,
        det_arch=runner.det_arch,
        reco_arch=runner.reco_arch,
    )
    assert exports["combined_json"].exists()
    assert exports["summary_json"].exists()

    previews = generate_pseudo_label_previews(
        gen2["annotations"],
        working_dir=working_dir,
        output_dir=previews_dir,
        sample_count=None,
    )
    assert len(previews) == 3

    val_rep = validate_dataset_and_pseudo_labels(
        raw_dir=raw_dir,
        inventory_result=inv,
        per_image_annotations=gen2["annotations"],
        failed_images=gen2["failed_images"],
        by_image_dir=by_image_dir,
        confidence_report=conf_rep,
        validation_report_path=tmp_path / "outputs" / "week5_validation_report.json",
        questionable_csv_path=tmp_path / "outputs" / "week5_questionable_documents.csv",
    )
    assert val_rep["validation_passed"] is True
    assert val_rep["processed_images_count"] == 3
    assert val_rep["invalid_bounding_boxes_count"] == 0
    assert val_rep["invalid_confidence_scores_count"] == 0
