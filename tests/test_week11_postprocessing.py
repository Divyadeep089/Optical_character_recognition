"""Week 11 unit and integration tests for tables, searchable PDFs, JSON/hOCR, and gallery."""

from pathlib import Path

import numpy as np

from src.config import INPUT_DIR
from src.ocr_baseline import load_document
from src.output_exporter import (
    export_hocr,
    export_structured_json,
    verify_exported_json,
    verify_hocr,
)
from src.pipeline import CustomOCRPipeline, PipelineConfig, WordPrediction
from src.searchable_pdf import create_searchable_pdf, verify_searchable_pdf
from src.table_detector import detect_tables, save_table_overlay
from src.week11_postprocessing import Week11Config, run_week11_postprocessing


def _make_synthetic_table_image(width: int = 800, height: int = 600) -> np.ndarray:
    """Create a crisp white image with an explicit 3x4 bordered grid table."""
    import cv2

    img = np.full((height, width, 3), 255, dtype=np.uint8)
    x_lines = [100, 300, 500, 700]
    y_lines = [120, 200, 280, 360, 440]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    return img


def test_morphological_table_detector_and_overlay(tmp_path: Path) -> None:
    """Table detector should localize ruled grid regions cleanly and avoid empty blanks."""
    table_img = _make_synthetic_table_image()
    res = detect_tables(table_img)
    assert len(res.tables) == 1
    t = res.tables[0]
    x1, y1, x2, y2 = t.bbox_px
    assert 85 <= x1 <= 115
    assert 105 <= y1 <= 135
    assert 685 <= x2 <= 715
    assert 425 <= y2 <= 455
    assert t.horizontal_line_count >= 4
    assert t.vertical_line_count >= 3
    assert t.intersections >= 6

    overlay_path = save_table_overlay(table_img, res.tables, tmp_path / "overlay.png")
    assert overlay_path.exists() and overlay_path.stat().st_size > 1000

    blank = np.full((400, 500, 3), 255, dtype=np.uint8)
    assert detect_tables(blank).tables == []


def test_searchable_pdf_and_structured_exports_on_table_doc(tmp_path: Path) -> None:
    """Existing CustomOCRPipeline outputs should export cleanly to PDF, JSON, and hOCR."""
    doc_path = INPUT_DIR / "week3_table_doc.png"
    assert doc_path.exists()

    pipeline = CustomOCRPipeline(
        PipelineConfig(apply_preprocessing=False, apply_reading_order=True, prefer_gpu=True)
    )
    pages = load_document(doc_path)
    ocr_res = pipeline.run(pages)
    det_res = detect_tables(pages[0])
    assert len(det_res.tables) >= 1

    pdf_path = create_searchable_pdf(pages, ocr_res, tmp_path / "test_searchable.pdf")
    assert pdf_path.exists()

    # Verify PDF text layer extraction and search hit on a recognized word
    sample_terms = [
        w.text.strip(".,:")
        for w in ocr_res.pages[0].ordered_words
        if len(w.text.strip(".,:")) >= 4 and w.text.strip(".,:").isalnum()
    ][:2]
    pdf_stats = verify_searchable_pdf(pdf_path, search_terms=sample_terms)
    assert pdf_stats["valid_pdf"] is True
    assert pdf_stats["extracted_word_count"] >= len(ocr_res.pages[0].ordered_words) // 2
    assert any(cnt >= 1 for cnt in pdf_stats["search_hits"].values())

    json_path = export_structured_json(ocr_res, [det_res.tables], tmp_path / "out.json")
    json_stats = verify_exported_json(json_path)
    assert json_stats["valid_json"] is True
    assert json_stats["total_recognized_words"] == len(ocr_res.pages[0].ordered_words)
    assert json_stats["total_tables"] == len(det_res.tables)

    hocr_path = export_hocr(ocr_res, tmp_path / "out.hocr")
    hocr_stats = verify_hocr(hocr_path)
    assert hocr_stats["valid_hocr"] is True
    assert hocr_stats["words"] == len(ocr_res.pages[0].ordered_words)


def test_week11_postprocessing_runner_subset(tmp_path: Path) -> None:
    """End-to-end Week 11 runner should produce all output folders and verified report."""
    doc_path = INPUT_DIR / "week3_table_doc.png"
    out_dir = tmp_path / "week11_out"
    summary = run_week11_postprocessing(
        cfg=Week11Config(output_dir=out_dir, prefer_gpu=True),
        documents=[(doc_path, "week3_table_doc")],
    )
    assert summary["documents_processed"] == 1
    assert summary["total_tables_detected"] >= 1
    assert summary["searchable_pdfs_generated"] == 1
    assert summary["json_exports_verified"] == 1
    assert summary["hocr_exports_verified"] == 1
    assert (out_dir / "postprocessing_report.txt").exists()
    assert (out_dir / "table_overlays" / "week3_table_doc_gallery.png").exists()
