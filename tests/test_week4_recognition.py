"""Week 4 unit and integration tests for src/recognition.py (CRNN crnn_vgg16_bn)."""

import json
from pathlib import Path

import pytest

from demo.generate_sample_docs import ensure_sample_documents
from demo.generate_week4_benchmark import ensure_30_word_benchmark, render_word_crop
from src.detection import detect_text_regions, load_detection_model, prepare_detection_images
from src.recognition import (
    WordCrop,
    analyze_word_error,
    extract_word_crops,
    load_recognition_model,
    recognize_crops,
    save_recognition_json,
    save_word_crops,
    summarize_benchmark_errors,
)


@pytest.fixture(scope="module")
def crnn_predictor():
    """Load pretrained CRNN recognizer once per test module."""
    predictor, _ = load_recognition_model(
        arch="crnn_vgg16_bn",
        pretrained=True,
        prefer_gpu=True,
    )
    return predictor


def test_error_categorization_logic() -> None:
    """Error analyzer must accurately count substitutions, deletions, insertions, and empty."""
    exact = analyze_word_error("NORTHSTAR", "NORTHSTAR", confidence=0.99)
    assert exact.is_exact_match and not exact.is_incorrect_word and exact.edit_distance == 0

    sub = analyze_word_error("CAT", "CUT", confidence=0.80)
    assert sub.substitutions == 1 and sub.missing_chars == 0 and sub.extra_chars == 0

    missing = analyze_word_error("DOCUMENT", "DOCUMNT", confidence=0.75)
    assert missing.missing_chars == 1 and missing.substitutions == 0

    extra = analyze_word_error("TEST", "TEEST", confidence=0.70)
    assert extra.extra_chars == 1 and extra.substitutions == 0

    empty = analyze_word_error("WORD", "", confidence=0.10)
    assert empty.is_empty_prediction and empty.missing_chars == 4 and empty.is_incorrect_word

    agg = summarize_benchmark_errors([exact, sub, missing, extra, empty])
    assert agg["total_words"] == 5
    assert agg["exact_matches"] == 1
    assert agg["error_categories"]["character_substitution"] == 1
    assert agg["error_categories"]["missing_characters"] == 5
    assert agg["error_categories"]["extra_characters"] == 1
    assert agg["error_categories"]["incorrect_words"] == 4
    assert agg["error_categories"]["empty_predictions"] == 1


def test_extract_save_and_recognize_document_crops(
    tmp_path: Path,
    crnn_predictor,
) -> None:
    """DBNet crops saved to disk should be recognized cleanly by CRNN."""
    samples = ensure_sample_documents(tmp_path / "inputs")
    det_predictor, _ = load_detection_model(arch="db_resnet50", pretrained=True, prefer_gpu=True)
    pages = prepare_detection_images(samples["png"], apply_preprocessing=False)
    det_res = detect_text_regions(det_predictor, pages, confidence_threshold=0.3, return_maps=False)

    crops = extract_word_crops(pages[0], det_res[0].boxes, padding_px=2)
    assert len(crops) >= 50

    crops_dir = tmp_path / "word_crops"
    crops = save_word_crops(crops, output_dir=crops_dir, prefix="test_crop")
    for crop in crops:
        assert crop.crop_path is not None and crop.crop_path.exists()

    preds = recognize_crops(crnn_predictor, crops)
    assert len(preds) == len(crops)
    assert any("NORTHSTAR" in p.predicted_text.upper() for p in preds)
    assert all(0.0 <= p.confidence <= 1.0 for p in preds)

    json_path = save_recognition_json(preds, tmp_path / "preds.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["architecture"] == "crnn_vgg16_bn"
    assert len(payload["predictions"]) == len(crops)


def test_benchmark_30_and_font_blur_recognition(
    tmp_path: Path,
    crnn_predictor,
) -> None:
    """CRNN should recognize the 30-word benchmark and handle font/blur variations."""
    manifest = ensure_30_word_benchmark(
        crops_dir=tmp_path / "bench_30",
        gt_path=tmp_path / "gt.json",
    )
    assert len(manifest) == 30

    crops = [
        WordCrop(
            crop_idx=0,
            page_idx=0,
            bbox_px=(0, 0, 0, 0),
            image=render_word_crop("RECOGNITION", font_size=18, blur_sigma=0.0),
        ),
        WordCrop(
            crop_idx=1,
            page_idx=0,
            bbox_px=(0, 0, 0, 0),
            image=render_word_crop("RECOGNITION", font_size=18, blur_sigma=1.0),
        ),
    ]
    preds = recognize_crops(crnn_predictor, crops)
    assert preds[0].predicted_text.upper() == "RECOGNITION"
    assert preds[0].confidence > 0.85
    assert preds[1].confidence > 0.50
