"""Week 3 unit and integration tests for src/detection.py (DBNet db_resnet50)."""

import json
from pathlib import Path

import pytest

from demo.generate_sample_docs import ensure_sample_documents
from demo.generate_week3_test_docs import ensure_week3_test_documents
from src.detection import (
    DEFAULT_THRESHOLDS,
    detect_text_regions,
    load_detection_model,
    prepare_detection_images,
    run_threshold_sweep,
    save_detection_results,
)


@pytest.fixture(scope="module")
def dbnet_predictor():
    """Load pretrained DBNet detector once per test module."""
    predictor, _ = load_detection_model(
        arch="db_resnet50",
        pretrained=True,
        box_thresh=0.1,
        bin_thresh=0.3,
        prefer_gpu=True,
    )
    return predictor


def test_prepare_detection_images_with_preprocessing(tmp_path: Path) -> None:
    """Detection input helper should accept raw paths and apply Week 2 preprocessing."""
    samples = ensure_sample_documents(tmp_path)
    raw_pages = prepare_detection_images(samples["png"], apply_preprocessing=False)
    prep_pages = prepare_detection_images(samples["png"], apply_preprocessing=True)

    assert len(raw_pages) == 1 and raw_pages[0].ndim == 3 and raw_pages[0].shape[2] == 3
    assert len(prep_pages) == 1 and prep_pages[0].ndim == 3 and prep_pages[0].shape[2] == 3


def test_detect_text_regions_and_threshold_monotonicity(
    tmp_path: Path,
    dbnet_predictor,
) -> None:
    """DBNet detections should yield valid boxes, scores, maps, and monotonic thresholds."""
    samples = ensure_sample_documents(tmp_path)
    pages = prepare_detection_images(samples["png"], apply_preprocessing=True)

    res = detect_text_regions(dbnet_predictor, pages, confidence_threshold=0.3, return_maps=True)
    assert len(res) == 1
    page_res = res[0]
    assert page_res.count >= 50
    assert page_res.probability_map is not None
    assert 0.0 <= float(page_res.probability_map.min()) <= float(page_res.probability_map.max()) <= 1.0

    for box in page_res.boxes:
        x1, y1, x2, y2 = box.geometry_norm
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0
        assert box.confidence >= 0.3

    sweep = run_threshold_sweep(dbnet_predictor, pages, thresholds=DEFAULT_THRESHOLDS)
    counts = [sweep[t][0].count for t in DEFAULT_THRESHOLDS]
    # Higher confidence thresholds must never produce more detections than lower thresholds
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > 0


@pytest.mark.parametrize("doc_type", ["small_dense", "tables", "mixed_fonts"])
def test_detection_on_challenge_documents(
    tmp_path: Path,
    dbnet_predictor,
    doc_type: str,
) -> None:
    """DBNet should localize text across small/dense text, tables, and mixed font sizes."""
    docs = ensure_week3_test_documents(tmp_path / "inputs")
    pages = prepare_detection_images(docs[doc_type], apply_preprocessing=False)
    sweep = run_threshold_sweep(dbnet_predictor, pages, thresholds=DEFAULT_THRESHOLDS)

    assert sweep[0.3][0].count >= 25
    saved = save_detection_results(
        sweep_results=sweep,
        pages=pages,
        output_dir=tmp_path / "out",
        prefix=doc_type,
    )
    assert saved["json"].exists() and saved["json"].stat().st_size > 0
    assert saved["dashboard"].exists() and saved["dashboard"].stat().st_size > 0
    assert saved["threshold_grid"].exists() and saved["threshold_grid"].stat().st_size > 0

    payload = json.loads(saved["json"].read_text(encoding="utf-8"))
    assert payload["architecture"] == "db_resnet50"
    assert set(payload["threshold_region_counts"].keys()) == {"0.3", "0.5", "0.7", "0.9"}
