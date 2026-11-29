from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple
import cv2
import matplotlib
import numpy as np
from src.config import DATASET_RAW_DIR, INPUT_DIR, OUTPUT_DIR, ensure_project_directories
from src.logger import get_logger
from src.ocr_baseline import load_document
from src.output_exporter import (
    export_hocr,
    export_structured_json,
    verify_exported_json,
    verify_hocr,
)
from src.pipeline import CustomOCRPipeline, DocumentOCRResult, PipelineConfig
from src.preprocessing import to_ocr_rgb
from src.searchable_pdf import create_searchable_pdf, verify_searchable_pdf
from src.table_detector import (
    TABLE_DETECTION_LIMITATIONS,
    TableDetectionConfig,
    TableRegion,
    detect_tables,
    draw_table_overlay,
    save_table_overlay,
)
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
logger = get_logger("week11_postprocessing")
WEEK11_LIMITATIONS: List[str] = [
    *TABLE_DETECTION_LIMITATIONS,
    "Searchable PDF overlay uses Helvetica with Latin-1 character mapping; non-Latin Unicode glyphs fall back to '?' while preserving bounding geometry.",
    "Standard hOCR groups words using line_group indices and bbox pixel bounds without nested paragraph segmentation.",
]
@dataclass(frozen=True)
class Week11Config:
    target_documents: int = 5
    raw_scan_limit: int = 40
    prefer_gpu: bool = True
    output_dir: Path = OUTPUT_DIR / "week11"
def discover_table_documents(
    target_count: int = 5,
    scan_limit: int = 40,
    table_cfg: TableDetectionConfig | None = None,
) -> List[Tuple[Path, str]]:
    cfg = table_cfg or TableDetectionConfig()
    candidates: List[Tuple[Path, str]] = []
    priority_inputs = [
        (INPUT_DIR / "week3_table_doc.png", "week3_table_doc"),
        (INPUT_DIR / "sample_printed_document.png", "sample_printed_document"),
    ]
    for path, category in priority_inputs:
        if path.exists():
            candidates.append((path, category))
    if DATASET_RAW_DIR.exists():
        funsd_imgs = sorted(DATASET_RAW_DIR.glob("funsd_*.png"))[: scan_limit // 2]
        invoice_imgs = sorted(DATASET_RAW_DIR.glob("invoice_*"))[: scan_limit // 2]
        # Interleave forms and invoices so we sample both types quickly
        for idx in range(max(len(funsd_imgs), len(invoice_imgs))):
            if idx < len(funsd_imgs):
                candidates.append((funsd_imgs[idx], "funsd_form"))
            if idx < len(invoice_imgs):
                candidates.append((invoice_imgs[idx], "invoice"))
    selected: List[Tuple[Path, int, str]] = []
    seen_stems = set()
    for path, category in candidates:
        if path.stem in seen_stems:
            continue
        try:
            pages = load_document(path)
        except Exception:
            continue
        if not pages:
            continue

        det = detect_tables(pages[0], config=cfg)
        if det.tables:
            seen_stems.add(path.stem)
            # Prioritize existing table showcase doc first, then strongest table detections
            score = len(det.tables) * 100 + sum(t.intersections for t in det.tables)
            if path.stem in ("week3_table_doc", "sample_printed_document"):
                score += 10_000
            selected.append((path, score, category))
            if len(selected) >= target_count * 2:
                break

    selected.sort(key=lambda item: item[1], reverse=True)
    return [(path, cat) for path, _, cat in selected[:target_count]]


def _draw_ocr_boxes(image: np.ndarray, words: Sequence[Any]) -> np.ndarray:
    vis = to_ocr_rgb(image).copy()
    thickness = max(1, min(vis.shape[:2]) // 450)
    for w in words:
        x1, y1, x2, y2 = w.bbox_px
        color = (24, 145, 70) if w.confidence >= 0.75 else (230, 145, 25)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
    return vis
def _draw_combined_processed(
    image: np.ndarray,
    tables: Sequence[TableRegion],
    words: Sequence[Any],
) -> np.ndarray:
    vis = _draw_ocr_boxes(image, words)
    return draw_table_overlay(vis, tables, color=(215, 35, 35))
def save_postprocessing_gallery(
    page_image: np.ndarray,
    tables: Sequence[TableRegion],
    doc_result: DocumentOCRResult,
    pdf_verify: Dict[str, Any],
    output_path: Path,
    doc_name: str,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page0 = doc_result.pages[0]
    panel_orig = to_ocr_rgb(page_image)
    panel_tables = draw_table_overlay(page_image, tables)
    panel_ocr = _draw_ocr_boxes(page_image, page0.ordered_words)
    panel_combined = _draw_combined_processed(page_image, tables, page0.ordered_words)
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.2))
    panels = [
        (panel_orig, "1. Original Document"),
        (panel_tables, f"2. Detected Tables ({len(tables)})"),
        (panel_ocr, f"3. OCR Word Boxes ({len(page0.ordered_words)})"),
        (
            panel_combined,
            f"4. Processed Output\n(PDF chars={pdf_verify['extracted_char_count']})",
        ),
    ]
    for ax, (img, subtitle) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        f"Week 11 Post-Processing Gallery: {doc_name}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path
def _pick_search_terms(doc_result: DocumentOCRResult, max_terms: int = 3) -> List[str]:
    terms: List[str] = []
    if not doc_result.pages:
        return terms
    for w in doc_result.pages[0].ordered_words:
        tok = w.text.strip(".,:;!?()[]{}\"'")
        if len(tok) >= 4 and tok.isalnum() and tok not in terms:
            terms.append(tok)
            if len(terms) >= max_terms:
                break
    return terms
def _build_postprocessing_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "=== WEEK 11 POST-PROCESSING REPORT: LAYOUT, TABLES, SEARCHABLE PDF & EXPORTS ===",
        f"Detector Checkpoint   : {summary['det_model']}",
        f"Recognizer Checkpoint : {summary['reco_model']}",
        f"Compute Device        : {summary['device']}",
        f"Documents Processed   : {summary['documents_processed']}",
        f"Total Tables Detected : {summary['total_tables_detected']}",
        f"Searchable PDFs Built : {summary['searchable_pdfs_generated']}",
        f"JSON Files Validated  : {summary['json_exports_verified']}/{summary['documents_processed']}",
        f"hOCR Files Validated  : {summary['hocr_exports_verified']}/{summary['documents_processed']}",
        "",
        "PER-DOCUMENT RESULTS:",
    ]
    for row in summary["documents"]:
        hits_str = ", ".join(f"{k}={v}" for k, v in row["pdf_search_hits"].items()) or "none"
        lines.extend(
            [
                f"- {row['document']} ({row['category']}):",
                f"    Tables Detected      : {row['tables_detected']}",
                f"    OCR Words (JSON/hOCR): {row['json_word_count']} / {row['hocr_word_count']} "
                f"(mean conf={row['mean_confidence']:.4f})",
                f"    Searchable PDF       : {row['pdf_path']} "
                f"(extracted chars={row['pdf_extracted_chars']}, search hits: {hits_str})",
                f"    Table Overlay        : {row['table_overlay_path']}",
                f"    Gallery Preview      : {row['gallery_path']}",
                f"    JSON / hOCR          : {row['json_path']} | {row['hocr_path']}",
            ]
        )
    lines.extend(["", "REMAINING LIMITATIONS:"])
    for lim in summary["limitations"]:
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"
def run_week11_postprocessing(
    cfg: Week11Config | None = None,
    documents: Sequence[Tuple[Path, str]] | None = None,
) -> Dict[str, Any]:
    ensure_project_directories()
    wcfg = cfg or Week11Config()
    out_dir = wcfg.output_dir
    pdf_dir = out_dir / "searchable_pdfs"
    overlay_dir = out_dir / "table_overlays"
    json_dir = out_dir / "json"
    hocr_dir = out_dir / "hocr"
    for d in (out_dir, pdf_dir, overlay_dir, json_dir, hocr_dir):
        d.mkdir(parents=True, exist_ok=True)
    table_cfg = TableDetectionConfig()
    selected_docs = list(documents) if documents is not None else discover_table_documents(
        target_count=wcfg.target_documents,
        scan_limit=wcfg.raw_scan_limit,
        table_cfg=table_cfg,
    )
    if not selected_docs:
        raise RuntimeError("No documents found to process for Week 11.")

    pipeline = CustomOCRPipeline(
        PipelineConfig(
            apply_preprocessing=False,
            apply_reading_order=True,
            det_box_thresh=0.10,
            prefer_gpu=wcfg.prefer_gpu,
        )
    )
    doc_rows: List[Dict[str, Any]] = []
    total_tables = 0
    pdf_ok = 0
    json_ok = 0
    hocr_ok = 0

    for doc_path, category in selected_docs:
        stem = doc_path.stem
        raw_pages = load_document(doc_path)
        ocr_res = pipeline.run(raw_pages)
        ocr_res.source_path = str(doc_path)

        tables_by_page: List[List[TableRegion]] = []
        for p_img in raw_pages:
            det_res = detect_tables(p_img, config=table_cfg)
            tables_by_page.append(det_res.tables)

        page0_tables = tables_by_page[0]
        doc_table_count = sum(len(t) for t in tables_by_page)
        total_tables += doc_table_count

        table_overlay_path = save_table_overlay(
            raw_pages[0],
            page0_tables,
            overlay_dir / f"{stem}_tables.png",
        )

        pdf_out_path = create_searchable_pdf(
            raw_pages,
            ocr_res,
            pdf_dir / f"{stem}_searchable.pdf",
        )
        search_terms = _pick_search_terms(ocr_res, max_terms=3)
        pdf_check = verify_searchable_pdf(pdf_out_path, search_terms=search_terms)
        if pdf_check["valid_pdf"]:
            pdf_ok += 1

        json_out_path = export_structured_json(ocr_res, tables_by_page, json_dir / f"{stem}.json")
        json_check = verify_exported_json(json_out_path)
        if json_check["valid_json"]:
            json_ok += 1

        hocr_out_path = export_hocr(ocr_res, hocr_dir / f"{stem}.hocr")
        hocr_check = verify_hocr(hocr_out_path)
        if hocr_check["valid_hocr"]:
            hocr_ok += 1

        gallery_path = save_postprocessing_gallery(
            raw_pages[0],
            page0_tables,
            ocr_res,
            pdf_check,
            overlay_dir / f"{stem}_gallery.png",
            doc_name=doc_path.name,
        )

        doc_rows.append(
            {
                "document": doc_path.name,
                "source_path": str(doc_path),
                "category": category,
                "tables_detected": doc_table_count,
                "json_word_count": json_check["total_recognized_words"],
                "hocr_word_count": hocr_check["words"],
                "mean_confidence": json_check["mean_confidence"],
                "pdf_extracted_chars": pdf_check["extracted_char_count"],
                "pdf_search_hits": pdf_check["search_hits"],
                "pdf_path": str(pdf_out_path),
                "table_overlay_path": str(table_overlay_path),
                "gallery_path": str(gallery_path),
                "json_path": str(json_out_path),
                "hocr_path": str(hocr_out_path),
            }
        )
        logger.info(
            "Processed %s | tables=%d | words=%d | pdf_chars=%d",
            doc_path.name,
            doc_table_count,
            json_check["total_recognized_words"],
            pdf_check["extracted_char_count"],
        )

    summary: Dict[str, Any] = {
        "det_model": pipeline.det_label,
        "reco_model": pipeline.reco_label,
        "device": pipeline.device_info.device_name,
        "documents_processed": len(doc_rows),
        "total_tables_detected": total_tables,
        "searchable_pdfs_generated": pdf_ok,
        "json_exports_verified": json_ok,
        "hocr_exports_verified": hocr_ok,
        "documents": doc_rows,
        "limitations": WEEK11_LIMITATIONS,
    }

    (out_dir / "week11_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    report_txt = _build_postprocessing_report(summary)
    (out_dir / "postprocessing_report.txt").write_text(report_txt, encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary_out = run_week11_postprocessing()
    print((OUTPUT_DIR / "week11" / "postprocessing_report.txt").read_text(encoding="utf-8"))
    sys.exit(0)
