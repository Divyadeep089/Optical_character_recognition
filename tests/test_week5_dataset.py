"""Week 5 unit and integration tests for dataset prep, pseudo-labeling, and annotation."""

import json
from pathlib import Path
import shutil

from doctr.datasets import DetectionDataset

from demo.generate_sample_docs import ensure_sample_documents
from src.annotation import AnnotationManager
from src.dataset_prep import (
    compute_file_sha256,
    discover_raw_images,
    generate_pseudo_labels,
    import_document_images,
    split_train_val_documents,
)
from week5_dataset_pipeline import run_week5_pipeline


def _stage_multipage_fixture_dataset(source_dir: Path, sample_png: Path) -> None:
    """Create a multi-document test fixture with unique file hashes inside tmp_path."""
    import cv2

    source_dir.mkdir(parents=True, exist_ok=True)
    base_img = cv2.imread(str(sample_png))
    names = [
        "docA_page1.png",
        "docA_page2.png",
        "docB_page1.png",
        "docB_page2.png",
        "docC.png",
        "docD.png",
        "docE.png",
        "docF.png",
        "docG.png",
        "docH.png",
    ]
    for idx, name in enumerate(names):
        variant = base_img.copy()
        # Stamp unique index pixel in top-left corner so each page has a distinct SHA-256
        variant[0, 0, 0] = idx
        cv2.imwrite(str(source_dir / name), variant)


def test_import_preserves_originals_and_document_level_split(tmp_path: Path) -> None:
    """Importing images must keep originals unchanged and split 80:20 at document level."""
    samples = ensure_sample_documents(tmp_path / "seed_samples")
    external_src = tmp_path / "external_docs"
    _stage_multipage_fixture_dataset(external_src, samples["png"])

    raw_dir = tmp_path / "dataset" / "raw"
    train_dir = tmp_path / "dataset" / "train"
    val_dir = tmp_path / "dataset" / "val"

    import_res = import_document_images(external_src, raw_dir=raw_dir)
    assert import_res["imported_count"] == 10
    assert import_res["total_raw_images"] == 10

    raw_images = discover_raw_images(raw_dir)
    before_hashes = {p.name: compute_file_sha256(p) for p in raw_images}

    split_info = split_train_val_documents(
        raw_images,
        train_dir=train_dir,
        val_dir=val_dir,
        train_ratio=0.8,
        seed=42,
    )

    # Raw originals must remain byte-for-byte identical
    after_hashes = {p.name: compute_file_sha256(p) for p in discover_raw_images(raw_dir)}
    assert before_hashes == after_hashes

    # Multi-page documents docA and docB must never split across train & val
    assert split_info["split_map"]["docA_page1.png"] == split_info["split_map"]["docA_page2.png"]
    assert split_info["split_map"]["docB_page1.png"] == split_info["split_map"]["docB_page2.png"]
    assert len(split_info["train_images"]) > len(split_info["val_images"]) > 0


def test_pseudo_labeling_annotation_correction_and_doctr_gt_export(tmp_path: Path) -> None:
    """Pseudo-labels should support text/bbox corrections and load in DetectionDataset."""
    samples = ensure_sample_documents(tmp_path / "seed_samples")
    raw_dir = tmp_path / "dataset" / "raw"
    train_dir = tmp_path / "dataset" / "train"
    val_dir = tmp_path / "dataset" / "val"
    gt_dir = tmp_path / "ground_truth"
    raw_dir.mkdir(parents=True)

    for name in ("doc1.png", "doc2.png", "doc3.png", "doc4.png", "doc5.png"):
        shutil.copy2(samples["png"], raw_dir / name)

    raw_images = discover_raw_images(raw_dir)
    split_info = split_train_val_documents(raw_images, train_dir=train_dir, val_dir=val_dir, train_ratio=0.8, seed=42)

    pseudo_path = gt_dir / "pseudo_labels.json"
    pseudo_doc = generate_pseudo_labels(
        raw_images,
        output_json_path=pseudo_path,
        split_map=split_info["split_map"],
        prefer_gpu=True,
    )
    assert pseudo_path.exists()
    assert pseudo_doc["metadata"]["label_type"] == "preliminary_pseudo_labels"
    assert pseudo_doc["metadata"]["total_images"] == 5
    assert pseudo_doc["metadata"]["total_words"] >= 200

    manager = AnnotationManager.from_json(pseudo_path)
    first_img = manager.list_images(status="pseudo_label")[0]
    first_entry = manager.get_image_annotation(first_img)
    assert first_entry["is_preliminary"] is True

    # Correct word text and bounding box, add & delete a word, and mark verified
    manager.correct_word_text(first_img, word_id=0, new_text="CORRECTED_TOKEN")
    manager.correct_word_bbox(first_img, word_id=0, new_bbox_norm=[0.10, 0.07, 0.31, 0.09])
    added = manager.add_word(first_img, text="ADDED_NOTE", bbox_norm=[0.10, 0.90, 0.25, 0.92])
    manager.delete_word(first_img, word_id=added["word_id"])
    manager.set_image_status(first_img, "verified")

    # Mark remaining images verified so both train and val splits export cleanly
    for img_name in manager.list_images():
        if img_name != first_img:
            manager.set_image_status(img_name, "verified")

    review_png = manager.render_review_image(first_img, tmp_path / "review.png")
    assert review_png.exists() and review_png.stat().st_size > 0

    summary = manager.get_summary()
    assert summary["total_images"] == 5
    assert summary["corrected_words"] >= 1
    assert summary["bbox_corrected_words"] >= 1
    assert summary["annotation_status_counts"]["verified"] == 5

    exported = manager.export_ground_truth_json(output_dir=gt_dir, include_unverified=False)
    assert exported["master_ground_truth"].exists()
    assert exported["doctr_detection_train"].exists()
    assert exported["doctr_detection_val"].exists()

    # Verify exported detection JSON loads natively into docTR DetectionDataset
    det_train_ds = DetectionDataset(
        img_folder=str(train_dir),
        label_path=str(exported["doctr_detection_train"]),
    )
    det_val_ds = DetectionDataset(
        img_folder=str(val_dir),
        label_path=str(exported["doctr_detection_val"]),
    )
    assert len(det_train_ds) == summary["training_images"]
    assert len(det_val_ds) == summary["validation_images"]


def test_empty_dataset_handled_without_inventing_data(tmp_path: Path) -> None:
    """When dataset/raw/ is empty, pipeline must report 0 images and write import guide."""
    out = run_week5_pipeline(
        raw_dir=tmp_path / "raw",
        train_dir=tmp_path / "train",
        val_dir=tmp_path / "val",
        ground_truth_dir=tmp_path / "gt",
        output_dir=tmp_path / "out_week5",
    )
    assert out["summary"]["dataset_state"] == "awaiting_real_documents"
    assert out["summary"]["total_images"] == 0
    assert out["summary_json"].exists()
    assert out["report_md"].exists()
    assert "How to Import Your Real Dataset" in out["report_md"].read_text(encoding="utf-8")
