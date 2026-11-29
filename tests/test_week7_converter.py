"""Week 7 unit and integration tests for src/dataset_converter.py."""

import json
from pathlib import Path
import shutil

import pytest

from demo.generate_sample_docs import ensure_sample_documents
from src.dataset_converter import (
    bbox_to_normalized_coords,
    bbox_to_polygon,
    convert_ground_truth_to_doctr_datasets,
    render_detection_polygon_inspection,
    render_recognition_crops_inspection,
    verify_no_train_val_leakage,
)


def test_coordinate_normalization_and_polygon_conversion() -> None:
    """Pixel and relative boxes should normalize cleanly and emit 4-point pixel polygons."""
    norm = bbox_to_normalized_coords({"bbox_pixel": [100, 200, 300, 250]}, width=1000, height=1000)
    assert norm == [0.1, 0.2, 0.3, 0.25]
    poly = bbox_to_polygon([100, 200, 300, 250])
    assert poly == [[100, 200], [300, 200], [300, 250], [100, 250]]

    # Invalid degenerate box must return None
    assert bbox_to_normalized_coords({"bbox_pixel": [100, 100, 100, 150]}, width=1000, height=1000) is None


def test_5_image_conversion_doctr_loading_and_leakage_detection(tmp_path: Path) -> None:
    """Convert 5 test documents, verify docTR datasets load, and confirm leakage check catches duplicates."""
    samples = ensure_sample_documents(tmp_path / "seed")
    src_imgs = tmp_path / "imgs"
    src_imgs.mkdir()

    import cv2

    base = cv2.imread(str(samples["png"]))
    docs = {}
    for idx in range(5):
        name = f"doc_{idx + 1:02d}.png"
        variant = base.copy()
        variant[0, 0, 0] = idx + 10
        img_path = src_imgs / name
        cv2.imwrite(str(img_path), variant)

        split = "val" if idx == 4 else "train"
        docs[name] = {
            "image_filename": name,
            "image_path": str(img_path),
            "split": split,
            "words": [
                {"text": "NORTHSTAR", "bbox_pixel": [125, 111, 371, 139]},
                {"text": "TECHNICAL", "bbox_pixel": [385, 111, 612, 139]},
                {"text": "INSTITUTE", "bbox_pixel": [629, 111, 829, 139]},
                {"text": "DOC-2026-001", "bbox_pixel": [261, 302, 409, 323]},
                {"text": "Benchmark", "bbox_pixel": [440, 249, 592, 271]},
            ],
        }

    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps({"documents": docs}), encoding="utf-8")

    det_root = tmp_path / "det_train_data"
    reco_root = tmp_path / "reco_train_data"
    res = convert_ground_truth_to_doctr_datasets(
        gt_json_path=gt_path,
        det_output_root=det_root,
        reco_output_root=reco_root,
    )

    assert res["statistics"]["det"]["train"]["images"] == 4
    assert res["statistics"]["det"]["val"]["images"] == 1
    assert res["statistics"]["reco"]["train"]["word_crops"] == 20
    assert res["statistics"]["reco"]["val"]["word_crops"] == 5
    assert res["leakage_check"]["leakage_free"] is True
    assert res["doctr_load_check"]["train"]["det_sample_loaded"] is True
    assert res["doctr_load_check"]["val"]["reco_sample_loaded"] is True

    det_viz = render_detection_polygon_inspection(det_root / "train", tmp_path / "det_viz.png", num_images=2)
    reco_viz = render_recognition_crops_inspection(reco_root / "train", tmp_path / "reco_viz.png", num_crops=20)
    assert det_viz.exists() and det_viz.stat().st_size > 0
    assert reco_viz.exists() and reco_viz.stat().st_size > 0

    # Negative test: simulate leaking a training image into val and verify leakage check catches it
    shutil.copy2(det_root / "train" / "images" / "doc_01.png", det_root / "val" / "images" / "doc_01.png")
    val_labels = json.loads((det_root / "val" / "labels.json").read_text(encoding="utf-8"))
    val_labels["doc_01.png"] = {"img_dimensions": [100, 100], "img_hash": "x", "polygons": []}
    (det_root / "val" / "labels.json").write_text(json.dumps(val_labels), encoding="utf-8")

    leaked = verify_no_train_val_leakage(det_root, reco_root)
    assert leaked["leakage_free"] is False
    assert "doc_01.png" in leaked["overlapping_filenames"]
