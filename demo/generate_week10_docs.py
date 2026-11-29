"""Generate single-column, 2-column academic, and 3-column newspaper test docs (Week 10)."""

import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.config import INPUT_DIR, ensure_project_directories
from src.logger import get_logger


logger = get_logger("week10_test_docs")


def _pdf_to_png(pdf_path: Path, png_path: Path, scale: float = 2.0) -> Path:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        bitmap = doc[0].render(scale=scale)
        bitmap.to_pil().convert("RGB").save(png_path, format="PNG")
    finally:
        doc.close()
    return png_path


def create_single_column_doc(output_dir: Path) -> Dict[str, Any]:
    """Create a standard single-column printed report (PNG + PDF) with known reading order."""
    pdf_path = output_dir / "week10_single_column.pdf"
    png_path = output_dir / "week10_single_column.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    lines_in_order = [
        "QUARTERLY ENGINEERING PROGRESS REPORT",
        "Document ID: ENG-2026-10 | Status: Approved",
        "1. Executive Summary",
        "Single-column documents must retain strict top-to-bottom and left-to-right",
        "reading order without splitting paragraphs or key-value headers across columns.",
        "This verification document tests layout stability across standard prose blocks.",
        "2. System Integration Notes",
        "Fine-tuned DBNet localization pairs with fine-tuned CRNN word transcription",
        "inside CustomOCRPipeline to process both document images and multi-page PDFs.",
    ]

    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, height - 70, lines_in_order[0])
    c.setFont("Helvetica", 11)
    c.drawString(60, height - 95, lines_in_order[1])
    c.line(60, height - 108, width - 60, height - 108)

    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, height - 138, lines_in_order[2])
    c.setFont("Helvetica", 11)
    y = height - 160
    for line in lines_in_order[3:6]:
        c.drawString(60, y, line)
        y -= 18

    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, y - 16, lines_in_order[6])
    c.setFont("Helvetica", 11)
    y -= 38
    for line in lines_in_order[7:]:
        c.drawString(60, y, line)
        y -= 18

    c.save()
    _pdf_to_png(pdf_path, png_path)
    return {
        "name": "single_column",
        "pdf": pdf_path,
        "png": png_path,
        "expected_text": " ".join(lines_in_order),
    }


def create_academic_two_column_doc(output_dir: Path) -> Dict[str, Any]:
    """Create a 2-column academic paper (spanning title/abstract + 2 columns)."""
    pdf_path = output_dir / "week10_academic_2col.pdf"
    png_path = output_dir / "week10_academic_2col.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    header_lines = [
        "Deep Layout-Aware Optical Character Recognition for Scanned Archives",
        "A. Sharma, R. Patel - Department of Machine Learning",
        "Abstract: Printed academic papers combine spanning titles with multi-column body text.",
        "Naive top-to-bottom sorting scrambles sentences across adjacent vertical columns.",
    ]

    col1_lines = [
        "1. INTRODUCTION",
        "First column begins with core context.",
        "Printed scientific papers arrange prose",
        "into two balanced vertical columns with",
        "a central gutter. Naive OCR engines that",
        "sort words by vertical y-coordinate mix",
        "the left column and right column lines.",
        "2. RELATED WORK",
        "Early layout analyzers applied recursive",
        "XY-cut trees on projection profiles.",
        "Modern pipelines combine word detectors",
        "with column segmentation for clean order.",
    ]

    col2_lines = [
        "3. METHODOLOGY",
        "Second column starts after column one.",
        "Our algorithm detects spanning lines",
        "such as titles across the full page.",
        "Next, vertical gutters partition text",
        "into distinct columns when each side",
        "holds multiple stacked prose lines.",
        "4. EXPERIMENTAL RESULTS",
        "On two-column academic pages, reading",
        "order restores continuous flow and",
        "significantly lowers page-level WER",
        "compared with ungrouped line sorting.",
    ]

    # Spanning header & abstract
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, height - 60, header_lines[0])
    c.setFont("Helvetica-Oblique", 10.5)
    c.drawString(50, height - 82, header_lines[1])
    c.setFont("Helvetica", 10.5)
    c.drawString(50, height - 110, header_lines[2])
    c.drawString(50, height - 126, header_lines[3])
    c.setStrokeColor(colors.HexColor("#4a5568"))
    c.line(50, height - 140, width - 50, height - 140)

    # Left column (x=50..275)
    y = height - 168
    for line in col1_lines:
        is_head = line.startswith(("1.", "2."))
        c.setFont("Helvetica-Bold" if is_head else "Helvetica", 10.5)
        c.drawString(50, y, line)
        y -= 20 if not is_head else 22

    # Right column (x=298..540; ~23pt realistic IEEE-style central gutter)
    y = height - 168
    for line in col2_lines:
        is_head = line.startswith(("3.", "4."))
        c.setFont("Helvetica-Bold" if is_head else "Helvetica", 10.5)
        c.drawString(298, y, line)
        y -= 20 if not is_head else 22

    c.save()
    _pdf_to_png(pdf_path, png_path)
    expected = " ".join(header_lines + col1_lines + col2_lines)
    return {
        "name": "academic_two_column",
        "pdf": pdf_path,
        "png": png_path,
        "expected_text": expected,
    }


def create_newspaper_three_column_doc(output_dir: Path) -> Dict[str, Any]:
    """Create a 3-column newspaper-style document (spanning masthead/headline + 3 columns)."""
    pdf_path = output_dir / "week10_newspaper_3col.pdf"
    png_path = output_dir / "week10_newspaper_3col.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    masthead = [
        "THE DAILY ARCHIVE CHRONICLE",
        "AI Systems Transform Historical Document Digitization Across Universities",
    ]

    col1 = [
        "COL 1: CAMPUS NEWS",
        "Research teams unveiled",
        "an upgraded OCR system",
        "for archival newspapers.",
        "Students digitized over",
        "two hundred printed",
        "issues and checked text.",
        "Accuracy improved across",
        "dense multi-column pages",
        "during archive testing.",
    ]

    col2 = [
        "COL 2: TECH UPDATE",
        "Deep neural detectors",
        "locate individual word",
        "boxes across printed",
        "layouts efficiently.",
        "Recurrent CRNN models",
        "then transcribe every",
        "cropped text region",
        "into searchable digital",
        "library text records.",
    ]

    col3 = [
        "COL 3: DATA FLOW",
        "Reading-order sorting",
        "prevents narrow columns",
        "from mixing horizontally.",
        "Libraries can export",
        "clean structured text",
        "without scrambling",
        "adjacent news stories",
        "during digitization.",
    ]

    # Masthead & spanning headline
    c.setFont("Helvetica-Bold", 20)
    c.drawString(42, height - 60, masthead[0])
    c.setLineWidth(1.5)
    c.line(42, height - 72, width - 42, height - 72)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, height - 96, masthead[1])
    c.setLineWidth(0.7)
    c.line(42, height - 108, width - 42, height - 108)

    # Three crisp newspaper columns (x = 42, 222, 402; clean 24-35pt gutters)
    for x_pos, col_lines in ((42, col1), (222, col2), (402, col3)):
        y = height - 135
        for idx, line in enumerate(col_lines):
            c.setFont("Helvetica-Bold" if idx == 0 else "Helvetica", 10.5)
            c.drawString(x_pos, y, line)
            y -= 20

    c.save()
    _pdf_to_png(pdf_path, png_path)
    expected = " ".join(masthead + col1 + col2 + col3)
    return {
        "name": "newspaper_three_column",
        "pdf": pdf_path,
        "png": png_path,
        "expected_text": expected,
    }


def ensure_week10_test_documents(output_dir: Path = INPUT_DIR) -> Dict[str, Dict[str, Any]]:
    """Generate and return paths + expected reading-order transcripts for Week 10 docs."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "single_column": create_single_column_doc(output_dir),
        "academic_two_column": create_academic_two_column_doc(output_dir),
        "newspaper_three_column": create_newspaper_three_column_doc(output_dir),
    }


if __name__ == "__main__":
    docs = ensure_week10_test_documents()
    for k, v in docs.items():
        print(f"{k}: png={v['png']} | pdf={v['pdf']}")
