"""Week 10 unit and integration tests for CustomOCRPipeline and reading-order correction."""

from pathlib import Path

from demo.generate_week10_docs import ensure_week10_test_documents
from src.metrics import compute_wer
from src.pipeline import (
    CustomOCRPipeline,
    PipelineConfig,
    WordPrediction,
    correct_reading_order,
)


def _make_word(wid: int, text: str, x1: float, y1: float, x2: float, y2: float) -> WordPrediction:
    return WordPrediction(
        word_id=wid,
        text=text,
        confidence=0.99,
        bbox_norm=(x1, y1, x2, y2),
        bbox_px=(int(x1 * 1000), int(y1 * 1000), int(x2 * 1000), int(y2 * 1000)),
    )


def test_single_column_not_incorrectly_reordered() -> None:
    """Single-column prose plus a 1-line key-value header must retain top-to-bottom order."""
    words = [
        _make_word(1, "HEADER", 0.10, 0.05, 0.30, 0.08),
        _make_word(2, "REPORT", 0.32, 0.05, 0.50, 0.08),
        _make_word(3, "ID:", 0.10, 0.12, 0.15, 0.14),
        _make_word(4, "2026", 0.78, 0.12, 0.85, 0.14),
        _make_word(5, "Line", 0.10, 0.20, 0.20, 0.22),
        _make_word(6, "one", 0.22, 0.20, 0.30, 0.22),
        _make_word(7, "continues", 0.32, 0.20, 0.55, 0.22),
        _make_word(8, "across", 0.57, 0.20, 0.75, 0.22),
        _make_word(9, "Line", 0.10, 0.25, 0.20, 0.27),
        _make_word(10, "two", 0.22, 0.25, 0.32, 0.27),
        _make_word(11, "follows", 0.34, 0.25, 0.58, 0.27),
        _make_word(12, "cleanly", 0.60, 0.25, 0.78, 0.27),
    ]
    ordered, _, info = correct_reading_order(words)
    assert info["columns_detected"] == 1
    assert [w.text for w in ordered] == [w.text for w in words]


def test_two_column_academic_layout_order() -> None:
    """Spanning title/abstract should come first, then full Left Col, then full Right Col."""
    words = [
        # Spanning title
        _make_word(1, "PAPER", 0.10, 0.05, 0.45, 0.08),
        _make_word(2, "TITLE", 0.47, 0.05, 0.85, 0.08),
        # Left & right columns interleaved by y-row as naive OCR would emit
        _make_word(3, "L1", 0.10, 0.18, 0.25, 0.20),
        _make_word(4, "A", 0.27, 0.18, 0.42, 0.20),
        _make_word(5, "R1", 0.56, 0.18, 0.70, 0.20),
        _make_word(6, "X", 0.72, 0.18, 0.88, 0.20),
        _make_word(7, "L2", 0.10, 0.24, 0.25, 0.26),
        _make_word(8, "B", 0.27, 0.24, 0.42, 0.26),
        _make_word(9, "R2", 0.56, 0.24, 0.70, 0.26),
        _make_word(10, "Y", 0.72, 0.24, 0.88, 0.26),
        _make_word(11, "L3", 0.10, 0.30, 0.25, 0.32),
        _make_word(12, "C", 0.27, 0.30, 0.42, 0.32),
        _make_word(13, "R3", 0.56, 0.30, 0.70, 0.32),
        _make_word(14, "Z", 0.72, 0.30, 0.88, 0.32),
    ]
    ordered, _, info = correct_reading_order(words)
    assert info["columns_detected"] == 2
    assert [w.text for w in ordered] == [
        "PAPER", "TITLE",
        "L1", "A", "L2", "B", "L3", "C",
        "R1", "X", "R2", "Y", "R3", "Z",
    ]


def test_three_column_newspaper_layout_order() -> None:
    """Spanning masthead should come first, then Col 1, Col 2, and Col 3 sequentially."""
    words = [
        _make_word(1, "DAILY", 0.10, 0.05, 0.45, 0.08),
        _make_word(2, "CHRONICLE", 0.47, 0.05, 0.88, 0.08),
    ]
    wid = 3
    for row_idx in range(3):
        y1 = 0.18 + row_idx * 0.06
        y2 = y1 + 0.02
        words.append(_make_word(wid, f"C1W{row_idx}a", 0.08, y1, 0.18, y2)); wid += 1
        words.append(_make_word(wid, f"C1W{row_idx}b", 0.19, y1, 0.29, y2)); wid += 1
        words.append(_make_word(wid, f"C2W{row_idx}a", 0.38, y1, 0.48, y2)); wid += 1
        words.append(_make_word(wid, f"C2W{row_idx}b", 0.49, y1, 0.59, y2)); wid += 1
        words.append(_make_word(wid, f"C3W{row_idx}a", 0.68, y1, 0.78, y2)); wid += 1
        words.append(_make_word(wid, f"C3W{row_idx}b", 0.79, y1, 0.89, y2)); wid += 1

    ordered, _, info = correct_reading_order(words)
    assert info["columns_detected"] == 3
    assert [w.text for w in ordered] == [
        "DAILY", "CHRONICLE",
        "C1W0a", "C1W0b", "C1W1a", "C1W1b", "C1W2a", "C1W2b",
        "C2W0a", "C2W0b", "C2W1a", "C2W1b", "C2W2a", "C2W2b",
        "C3W0a", "C3W0b", "C3W1a", "C3W1b", "C3W2a", "C3W2b",
    ]


def test_custom_ocr_pipeline_finetuned_checkpoints_png_and_pdf(tmp_path: Path) -> None:
    """CustomOCRPipeline should load fine-tuned DBNet+CRNN and process PNG and PDF inputs."""
    docs = ensure_week10_test_documents(tmp_path / "docs")
    pipeline = CustomOCRPipeline(
        PipelineConfig(
            apply_preprocessing=True,
            apply_reading_order=True,
            det_box_thresh=0.10,
            prefer_gpu=True,
        )
    )
    assert "finetuned:" in pipeline.det_label
    assert "finetuned:" in pipeline.reco_label

    res_png = pipeline.run(docs["academic_two_column"]["png"])
    res_pdf = pipeline.run(docs["academic_two_column"]["pdf"])
    res_news = pipeline.run(docs["newspaper_three_column"]["png"])
    res_single = pipeline.run(docs["single_column"]["png"])

    assert len(res_png.pages) == 1
    assert len(res_pdf.pages) == 1
    assert res_single.pages[0].layout_summary["columns_detected"] == 1
    assert res_single.pages[0].layout_summary["reordered_tokens"] == 0
    assert res_png.pages[0].layout_summary["columns_detected"] == 2
    assert res_news.pages[0].layout_summary["columns_detected"] == 3
    assert len(res_png.pages[0].ordered_words) >= 50

    expected = " ".join(docs["academic_two_column"]["expected_text"].split())
    orig_wer = compute_wer(" ".join(res_png.original_full_text.split()), expected)
    corr_wer = compute_wer(" ".join(res_png.corrected_full_text.split()), expected)
    assert corr_wer <= orig_wer
