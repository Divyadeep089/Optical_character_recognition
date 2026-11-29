"""Generate Week 3 benchmark documents (small text, dense text, tables, mixed fonts)."""

from pathlib import Path
from typing import Dict

from PIL import Image
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from src.config import INPUT_DIR, ensure_project_directories
from src.logger import get_logger


logger = get_logger("week3_sample_docs")


def _pdf_to_png(pdf_path: Path, png_path: Path, scale: float = 2.0) -> Path:
    """Render first page of a ReportLab PDF to a crisp RGB PNG."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        bitmap = doc[0].render(scale=scale)
        pil_img: Image.Image = bitmap.to_pil().convert("RGB")
        pil_img.save(png_path, format="PNG")
    finally:
        doc.close()
    return png_path


def create_small_dense_document(output_dir: Path) -> Path:
    """Create a document featuring very small footnotes and dense multi-line text."""
    pdf_path = output_dir / "week3_small_dense.pdf"
    png_path = output_dir / "week3_small_dense.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 55, "Dense & Small Printed Text Detection Benchmark")

    # Dense text block (tight 11pt leading with 9.5pt text)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, height - 85, "Section A: Dense Technical Specification (9.5pt, Tight Line Spacing)")
    c.setFont("Helvetica", 9.5)
    dense_lines = [
        "Differentiable Binarization (DBNet) predicts a continuous probability map alongside an adaptive",
        "threshold map across multi-scale feature pyramids extracted from a ResNet-50 backbone network.",
        "Unlike standard segmentation pipelines that apply a fixed non-differentiable step function during",
        "inference only, DBNet embeds an approximate step function directly inside the training graph so",
        "boundary pixels receive strong gradient supervision around tightly packed printed text lines.",
        "Dense paragraphs stress horizontal and vertical separation because adjacent ascenders and",
        "descenders come within a few pixels of neighboring lines, testing whether the shrink ratio",
        "and unclip ratio accurately separate individual word boxes without merging adjacent rows.",
        "High-resolution feature fusion preserves small glyph edges across multi-column academic papers,",
        "financial filings, technical manuals, regulatory notices, and dense multi-paragraph archives.",
    ]
    y = height - 103
    for line in dense_lines:
        c.drawString(50, y, line)
        y -= 11.5

    # Small text block (6.5pt and 7pt fine print)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(50, y - 16, "Section B: Small Fine-Print & Legal Footnotes (6.5pt - 7.5pt)")
    y -= 32
    c.setFont("Helvetica", 7.0)
    small_lines = [
        "1. Regulatory Notice: All archival scans shall be digitized at a minimum sampling resolution of 200 DPI or higher to retain",
        "legible serifs, punctuation marks, decimal separators, and subscript indices across dense contractual disclosures.",
        "2. Calibration Note: Detector confidence represents the mean pixel probability inside each candidate polygon on the DBNet",
        "probability map, which systematically lowers scores on ultra-small glyphs due to boundary interpolation effects.",
        "3. Appendix Reference: See Tables A-1 through C-4 for empirical precision, recall, and IoU measurements on printed forms.",
    ]
    for line in small_lines:
        c.drawString(50, y, line)
        y -= 10

    c.setFont("Helvetica", 6.5)
    c.drawString(50, y - 8, "MICRO-FOOTNOTE: REF-ID 98421-B | REV 4.2 | PAGE 1 OF 1 | CONFIDENTIAL ARCHIVAL COPY")
    c.save()
    return _pdf_to_png(pdf_path, png_path)


def create_table_document(output_dir: Path) -> Path:
    """Create a document with structured bordered tables, headers, and numeric cells."""
    pdf_path = output_dir / "week3_table_doc.pdf"
    png_path = output_dir / "week3_table_doc.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 60, "Quarterly Financial & OCR Evaluation Table")
    c.setFont("Helvetica", 10)
    c.drawString(50, height - 80, "Structured Table Region Detection Test Document (Bordered Grid + Numeric Columns)")

    table_data = [
        ["Module ID", "Component Name", "Architecture", "Resolution", "Status", "Score"],
        ["MOD-01", "Preprocessing", "OpenCV NLM + Deskew", "1224 x 1584", "Verified", "99.38%"],
        ["MOD-02", "Text Detection", "DBNet (db_resnet50)", "1024 x 1024", "Active", "0.942"],
        ["MOD-03", "Text Recognition", "CRNN (crnn_vgg16_bn)", "32 x 128", "Baseline", "0.995"],
        ["MOD-04", "Invoice Summary", "Q1 Revenue Total", "USD Ledger", "Audited", "$148,920"],
        ["MOD-05", "Tax Schedule", "Corporate Filing", "Form 1120", "Pending", "$21,450"],
        ["MOD-06", "Archive Batch", "Scanned PDF Pages", "300 DPI", "Indexed", "1,240"],
    ]

    table = Table(table_data, colWidths=[72, 115, 130, 80, 62, 62])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9.0),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("ALIGN", (5, 0), (5, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.9, colors.HexColor("#2d3748")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    table.wrapOn(c, width - 100, height)
    table.drawOn(c, 50, height - 290)

    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, height - 335, "Notes on Table Cell Detection:")
    c.setFont("Helvetica", 9.5)
    c.drawString(50, height - 355, "Grid borders should be ignored while individual header labels, alphanumeric codes, and prices are localized.")
    c.save()
    return _pdf_to_png(pdf_path, png_path)


def create_mixed_font_sizes_document(output_dir: Path) -> Path:
    """Create a document spanning large titles (26pt) down to small captions (7pt)."""
    pdf_path = output_dir / "week3_mixed_fonts.pdf"
    png_path = output_dir / "week3_mixed_fonts.png"
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    c.setFont("Helvetica-Bold", 26)
    c.drawString(50, height - 70, "ANNUAL OCR REPORT")

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 110, "Multi-Scale Typography & Layout Benchmark")

    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, height - 150, "1. Executive Summary (13pt Section Heading)")

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 175, "Standard body text at 11pt evaluates mid-scale feature map responses in DBNet.")
    c.drawString(50, height - 193, "Multi-scale Feature Pyramid Networks (FPN) combine coarse and fine features.")

    c.setFont("Helvetica", 8.5)
    c.drawString(50, height - 225, "Secondary caption (8.5pt): Figure 1 demonstrates multi-resolution word detection across scales.")

    c.setFont("Helvetica", 7.0)
    c.drawString(50, height - 250, "Legal disclaimer (7.0pt): All synthetic test layouts reflect standard printed document typography.")

    c.setFont("Helvetica-Bold", 22)
    c.drawString(50, height - 305, "22PT HIGHLIGHT BANNER")
    c.save()
    return _pdf_to_png(pdf_path, png_path)


def ensure_week3_test_documents(output_dir: Path = INPUT_DIR) -> Dict[str, Path]:
    """Ensure all Week 3 challenge documents exist in input_documents/."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "small_dense": create_small_dense_document(output_dir),
        "tables": create_table_document(output_dir),
        "mixed_fonts": create_mixed_font_sizes_document(output_dir),
    }


if __name__ == "__main__":
    docs = ensure_week3_test_documents()
    for key, path in docs.items():
        print(f"{key}: {path}")
