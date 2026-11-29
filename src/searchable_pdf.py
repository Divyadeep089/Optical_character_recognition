"""Searchable PDF generator embedding original document images with invisible OCR text (Week 11)."""

from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image
import pypdfium2 as pdfium
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from src.logger import get_logger
from src.ocr_baseline import load_document
from src.pipeline import DocumentOCRResult
from src.preprocessing import to_ocr_rgb


logger = get_logger("searchable_pdf")


def _to_pdf_safe_text(text: str) -> str:
    """Normalize text for ReportLab's built-in Type1 Helvetica font (Latin-1 / WinAnsi)."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def create_searchable_pdf(
    source_document: str | Path | Sequence[Any],
    doc_result: DocumentOCRResult,
    output_path: Path,
    dpi: float = 150.0,
) -> Path:
    """Overlay an invisible word-aligned OCR text layer on top of original document pages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(source_document, (str, Path)):
        raw_pages = load_document(source_document)
    else:
        raw_pages = list(source_document)

    if not raw_pages:
        raise ValueError("Cannot generate searchable PDF from empty page list.")

    font_name = "Helvetica"
    first_rgb = to_ocr_rgb(raw_pages[0])
    init_h, init_w = first_rgb.shape[:2]
    pdf_canvas = canvas.Canvas(
        str(output_path),
        pagesize=(init_w * 72.0 / dpi, init_h * 72.0 / dpi),
    )

    for page_idx, raw_page in enumerate(raw_pages):
        rgb = to_ocr_rgb(raw_page)
        img_h, img_w = rgb.shape[:2]
        page_w_pt = img_w * (72.0 / dpi)
        page_h_pt = img_h * (72.0 / dpi)
        pdf_canvas.setPageSize((page_w_pt, page_h_pt))

        # 1. Draw the original page raster faithfully across the full page canvas
        pil_img = Image.fromarray(rgb)
        pdf_canvas.drawImage(
            ImageReader(pil_img),
            0.0,
            0.0,
            width=page_w_pt,
            height=page_h_pt,
            preserveAspectRatio=False,
        )

        # 2. Overlay invisible word-aligned text at mapped PDF bottom-left coordinates
        if page_idx < len(doc_result.pages):
            ocr_page = doc_result.pages[page_idx]
            for word in ocr_page.ordered_words:
                safe_word = _to_pdf_safe_text(word.text)
                if not safe_word:
                    continue

                x1_n, y1_n, x2_n, y2_n = word.bbox_norm
                box_w_pt = max(2.0, (x2_n - x1_n) * page_w_pt)
                box_h_pt = max(2.0, (y2_n - y1_n) * page_h_pt)

                # Image origin is top-left (y=0 top); PDF origin is bottom-left (y=0 bottom)
                pdf_x = max(0.0, x1_n * page_w_pt)
                pdf_baseline_y = max(0.0, (1.0 - y2_n) * page_h_pt + 0.16 * box_h_pt)

                font_size = max(4.0, min(72.0, box_h_pt * 0.85))
                measured_w = max(0.5, pdfmetrics.stringWidth(safe_word, font_name, font_size))
                horiz_scale = max(20.0, min(400.0, (box_w_pt / measured_w) * 100.0))

                text_obj = pdf_canvas.beginText()
                text_obj.setTextRenderMode(3)  # PDF ISO 32000 invisible text layer
                text_obj.setFont(font_name, font_size)
                text_obj.setHorizScale(horiz_scale)
                text_obj.setTextOrigin(pdf_x, pdf_baseline_y)
                # Append trailing space so copied text separates adjacent words naturally
                text_obj.textOut(safe_word + " ")
                pdf_canvas.drawText(text_obj)

        pdf_canvas.showPage()

    pdf_canvas.save()
    return output_path


def verify_searchable_pdf(
    pdf_path: Path,
    search_terms: Sequence[str] = (),
) -> Dict[str, Any]:
    """Extract embedded text via pypdfium2 and verify real search queries on page 1."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        num_pages = len(doc)
        extracted_pages: List[str] = []
        search_hits: Dict[str, int] = {}

        for p_idx in range(num_pages):
            textpage = doc[p_idx].get_textpage()
            try:
                page_txt = textpage.get_text_range()
                extracted_pages.append(page_txt)
                if p_idx == 0:
                    for term in search_terms:
                        clean = term.strip()
                        if not clean:
                            continue
                        searcher = textpage.search(clean, match_case=False, match_whole_word=False)
                        hits = 0
                        while searcher.get_next() is not None:
                            hits += 1
                        search_hits[clean] = hits
            finally:
                textpage.close()

        full_text = "\n".join(extracted_pages)
        return {
            "valid_pdf": True,
            "num_pages": num_pages,
            "extracted_char_count": len(full_text.strip()),
            "extracted_word_count": len(full_text.split()),
            "search_hits": search_hits,
            "sample_excerpt": " ".join(full_text.split()[:15]),
        }
    finally:
        doc.close()
