"""Structured JSON and standard hOCR exporters with round-trip verification (Week 11)."""

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence
import xml.etree.ElementTree as ET

from src.logger import get_logger
from src.pipeline import DocumentOCRResult
from src.table_detector import TableRegion


logger = get_logger("output_exporter")


def export_structured_json(
    doc_result: DocumentOCRResult,
    tables_by_page: Sequence[Sequence[TableRegion]],
    output_path: Path,
) -> Path:
    """Export full OCR text, words, bounding boxes, confidences, and detected tables as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = doc_result.to_dict()

    for page_idx, page_dict in enumerate(payload.get("pages", [])):
        page_tables = tables_by_page[page_idx] if page_idx < len(tables_by_page) else []
        page_dict["tables"] = [t.to_dict() for t in page_tables]
        page_dict["table_count"] = len(page_tables)

    payload["total_tables_detected"] = sum(
        len(tables_by_page[idx]) if idx < len(tables_by_page) else 0
        for idx in range(len(payload.get("pages", [])))
    )
    payload["total_recognized_words"] = sum(
        len(p.get("words", [])) for p in payload.get("pages", [])
    )

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def verify_exported_json(json_path: Path) -> Dict[str, Any]:
    """Load exported JSON back from disk and compute recognized-word and confidence summaries."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    pages = data.get("pages", [])
    words: List[Dict[str, Any]] = [w for p in pages for w in p.get("words", [])]
    non_empty = [w for w in words if str(w.get("text", "")).strip()]
    confidences = [float(w.get("confidence", 0.0)) for w in words]
    mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
    total_tables = sum(int(p.get("table_count", len(p.get("tables", [])))) for p in pages)

    return {
        "valid_json": True,
        "num_pages": len(pages),
        "total_recognized_words": len(words),
        "non_empty_words": len(non_empty),
        "mean_confidence": round(mean_conf, 4),
        "total_tables": total_tables,
    }


def export_hocr(
    doc_result: DocumentOCRResult,
    output_path: Path,
) -> Path:
    """Export DocumentOCRResult to valid XHTML hOCR with page, line, and word bboxes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = html.escape(Path(doc_result.source_path).name)

    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">',
        "  <head>",
        f"    <title>{title}</title>",
        '    <meta http-equiv="Content-Type" content="text/html; charset=utf-8" />',
        "    <meta name='ocr-system' content='CustomOCRPipeline docTR DBNet+CRNN' />",
        "    <meta name='ocr-capabilities' content='ocr_page ocr_line ocrx_word' />",
        "  </head>",
        "  <body>",
    ]

    for page in doc_result.pages:
        parts.append(
            f"    <div class='ocr_page' id='page_{page.page_number}' "
            f"title='bbox 0 0 {page.width} {page.height}; ppageno {page.page_number - 1}'>"
        )
        # Group ordered words by line_group while preserving order
        lines: Dict[int, list] = {}
        for word in page.ordered_words:
            lines.setdefault(word.line_group or 1, []).append(word)

        for line_idx, line_words in lines.items():
            lx1 = min(w.bbox_px[0] for w in line_words)
            ly1 = min(w.bbox_px[1] for w in line_words)
            lx2 = max(w.bbox_px[2] for w in line_words)
            ly2 = max(w.bbox_px[3] for w in line_words)
            parts.append(
                f"      <span class='ocr_line' id='line_{page.page_number}_{line_idx}' "
                f"title='bbox {lx1} {ly1} {lx2} {ly2}'>"
            )
            for word in line_words:
                wx1, wy1, wx2, wy2 = word.bbox_px
                wconf = max(0, min(100, int(round(word.confidence * 100))))
                safe_text = html.escape(word.text)
                parts.append(
                    f"        <span class='ocrx_word' id='word_{page.page_number}_{word.reading_rank}' "
                    f"title='bbox {wx1} {wy1} {wx2} {wy2}; x_wconf {wconf}'>{safe_text}</span>"
                )
            parts.append("      </span>")

        parts.append("    </div>")

    parts.extend(["  </body>", "</html>"])
    output_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return output_path


def verify_hocr(hocr_path: Path) -> Dict[str, Any]:
    """Parse generated hOCR XML and return page, line, and word element counts."""
    tree = ET.parse(hocr_path)
    root = tree.getroot()
    ns_prefix = "{http://www.w3.org/1999/xhtml}"
    pages = root.findall(f".//{ns_prefix}div[@class='ocr_page']")
    lines = root.findall(f".//{ns_prefix}span[@class='ocr_line']")
    words = root.findall(f".//{ns_prefix}span[@class='ocrx_word']")
    return {
        "valid_hocr": True,
        "pages": len(pages),
        "lines": len(lines),
        "words": len(words),
    }
