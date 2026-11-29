"""Generate crisp sample printed documents (PDF, PNG, JPG) for Week 1 OCR testing."""

from pathlib import Path
from typing import Dict

from PIL import Image
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.config import INPUT_DIR, ensure_project_directories
from src.logger import get_logger


logger = get_logger("sample_docs")


def create_sample_pdf(pdf_path: Path) -> Path:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = letter
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(60, height - 70, "NORTHSTAR TECHNICAL INSTITUTE")
    c.setFont("Helvetica", 11)
    c.drawString(60, height - 92, "Department of Computer Science & Machine Learning")
    c.setStrokeColor(colors.HexColor("#2B4C7E"))
    c.setLineWidth(1.5)
    c.line(60, height - 105, width - 60, height - 105)

    # Document metadata block
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, height - 135, "Printed Document OCR Benchmark Sheet")
    c.setFont("Helvetica", 11)
    metadata_lines = [
        "Document ID: DOC-2026-001",
        "Date: November 26, 2026",
        "Pipeline: docTR (DBNet ResNet-50 + CRNN VGG16-BN)",
    ]
    y = height - 160
    for line in metadata_lines:
        c.drawString(60, y, line)
        y -= 18

    # Paragraph block
    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, y - 16, "1. System Overview")
    y -= 36
    c.setFont("Helvetica", 11)
    body_lines = [
        "Optical Character Recognition converts printed pages and scanned PDFs into",
        "searchable digital text. Deep learning text detectors locate word polygons,",
        "while sequence recognizers transcribe cropped word regions accurately.",
        "This sample document verifies end-to-end bounding box extraction and",
        "confidence scoring across image and PDF formats.",
    ]
    for line in body_lines:
        c.drawString(60, y, line)
        y -= 18

    # Summary key-value block
    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, y - 18, "2. Verification Checklist")
    y -= 38
    c.setFont("Helvetica", 11)
    checklist = [
        "- Text Detection Architecture: db_resnet50",
        "- Text Recognition Architecture: crnn_vgg16_bn",
        "- Supported Inputs: JPG, PNG, and PDF",
        "- Export Targets: JSON, TXT, and Visualization PNG",
    ]
    for item in checklist:
        c.drawString(72, y, item)
        y -= 18

    # Footer
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(60, 50, "Generated for Week 1 OCR Pipeline Verification | Page 1")
    c.save()
    return pdf_path


def render_pdf_to_images(pdf_path: Path, png_path: Path, jpg_path: Path, scale: float = 2.0) -> None:
    """Render the first page of a PDF to crisp PNG and JPG files using pypdfium2."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[0]
        bitmap = page.render(scale=scale)
        pil_image: Image.Image = bitmap.to_pil().convert("RGB")
        pil_image.save(png_path, format="PNG")
        pil_image.save(jpg_path, format="JPEG", quality=95)
    finally:
        doc.close()


def ensure_sample_documents(output_dir: Path = INPUT_DIR) -> Dict[str, Path]:
    """Ensure sample PDF, PNG, and JPG documents exist in input_documents/."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = output_dir / "sample_printed_document.pdf"
    png_path = output_dir / "sample_printed_document.png"
    jpg_path = output_dir / "sample_printed_document.jpg"

    if not pdf_path.exists():
        create_sample_pdf(pdf_path)
        logger.info("Created sample PDF: %s", pdf_path)

    if not png_path.exists() or not jpg_path.exists():
        render_pdf_to_images(pdf_path, png_path, jpg_path)
        logger.info("Rendered sample PNG and JPG from PDF in %s", output_dir)

    return {"pdf": pdf_path, "png": png_path, "jpg": jpg_path}


if __name__ == "__main__":
    paths = ensure_sample_documents()
    for fmt, path in paths.items():
        print(f"{fmt.upper()}: {path}")
