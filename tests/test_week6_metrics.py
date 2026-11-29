"""Week 6 unit, sanity, edge-case, and visualization tests for src/metrics.py."""

from pathlib import Path

import pytest

from src.metrics import (
    CER,
    WER,
    compute_cer,
    compute_f1,
    compute_iou,
    compute_precision,
    compute_recall,
    compute_wer,
    match_detection_boxes,
)
from week6_baseline_evaluation import generate_week6_charts


def test_cer_sanity_and_edge_cases() -> None:
    """Verify CER('helo', 'hello') == 0.2 plus empty prediction/GT edge cases."""
    assert CER("helo", "hello") == pytest.approx(0.2)
    assert compute_cer("hello", "hello") == 0.0
    assert compute_cer("", "") == 0.0
    assert compute_cer("", "hello") == 1.0
    assert compute_cer("hello", "") == 1.0


def test_wer_sanity_and_edge_cases() -> None:
    """Verify WER edit distance and empty prediction/GT edge cases."""
    assert WER("the cat sat", "the dog sat") == pytest.approx(1.0 / 3.0)
    assert compute_wer("printed document ocr", "printed document ocr") == 0.0
    assert compute_wer("", "") == 0.0
    assert compute_wer("   ", "   ") == 0.0
    assert compute_wer("", "one two") == 1.0
    assert compute_wer("extra words", "") == 1.0


def test_iou_and_precision_recall_f1_sanity() -> None:
    """Verify IoU geometry and TP/FP/FN matching at IoU >= 0.5."""
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert compute_iou([0, 0, 0, 10], [0, 0, 10, 10]) == 0.0

    # Overlap [2..10, 0..10] = 80; Union = 100 + 100 - 80 = 120 -> IoU = 2/3 >= 0.5
    assert compute_iou([0, 0, 10, 10], [2, 0, 12, 10]) == pytest.approx(80.0 / 120.0)

    preds = [
        [0, 0, 10, 10],     # matches GT 0 (IoU=1.0) -> TP
        [2, 0, 12, 10],     # would overlap GT 0, NOT matched twice -> FP
        [50, 50, 60, 60],   # no matching GT -> FP
    ]
    gts = [
        [0, 0, 10, 10],     # matched -> TP
        [100, 100, 120, 120],  # missed -> FN
    ]
    match = match_detection_boxes(preds, gts, iou_threshold=0.5)
    assert match.tp == 1
    assert match.fp == 2
    assert match.fn == 1
    assert match.precision == pytest.approx(1.0 / 3.0)
    assert match.recall == pytest.approx(0.5)
    assert match.f1 == pytest.approx(2.0 * (1.0 / 3.0) * 0.5 / ((1.0 / 3.0) + 0.5))


def test_detection_empty_edge_cases() -> None:
    """Detection metrics must handle empty predictions and empty ground truths cleanly."""
    assert compute_precision(0, 0) == 0.0
    assert compute_recall(0, 0) == 0.0
    assert compute_f1(0.0, 0.0) == 0.0

    both_empty = match_detection_boxes([], [], iou_threshold=0.5)
    assert both_empty.tp == 0 and both_empty.fp == 0 and both_empty.fn == 0
    assert both_empty.f1 == 1.0

    no_preds = match_detection_boxes([], [[0, 0, 10, 10]], iou_threshold=0.5)
    assert no_preds.tp == 0 and no_preds.fp == 0 and no_preds.fn == 1
    assert no_preds.recall == 0.0 and no_preds.f1 == 0.0

    no_gts = match_detection_boxes([[0, 0, 10, 10]], [], iou_threshold=0.5)
    assert no_gts.tp == 0 and no_gts.fp == 1 and no_gts.fn == 0
    assert no_gts.precision == 0.0 and no_gts.f1 == 0.0


def test_chart_generation_helper(tmp_path: Path) -> None:
    """All four Week 6 metric charts should render to valid non-empty PNG files."""
    rows = [
        {
            "image_filename": "funsd_0001.png",
            "precision": 0.90,
            "recall": 0.85,
            "f1": 0.874,
            "page_cer": 0.08,
            "page_wer": 0.14,
            "matched_word_cer": 0.03,
        },
        {
            "image_filename": "funsd_0002.png",
            "precision": 0.88,
            "recall": 0.82,
            "f1": 0.849,
            "page_cer": 0.11,
            "page_wer": 0.18,
            "matched_word_cer": 0.04,
        },
    ]
    agg = {
        "total_tp": 100,
        "total_fp": 12,
        "total_fn": 18,
        "micro_precision": 0.8929,
        "micro_recall": 0.8475,
        "micro_f1": 0.8696,
        "mean_page_cer": 0.095,
        "mean_page_wer": 0.16,
        "mean_matched_word_cer": 0.035,
    }
    charts = generate_week6_charts(rows, agg, tmp_path)
    for key in ("cer_chart", "wer_chart", "precision_recall_chart", "detection_f1_chart"):
        assert charts[key].exists() and charts[key].stat().st_size > 0
