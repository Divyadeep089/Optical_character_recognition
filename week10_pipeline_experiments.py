import json
from pathlib import Path
import sys
from typing import Any, Dict, List
from demo.generate_week10_docs import ensure_week10_test_documents
from src.config import OUTPUT_DIR, REPORTS_DIR, ensure_project_directories
from src.logger import get_logger
from src.metrics import compute_cer, compute_wer
from src.ocr_baseline import load_document
from src.pipeline import (
    READING_ORDER_LIMITATIONS,
    CustomOCRPipeline,
    PipelineConfig,
    _group_words_into_lines,
    render_reading_order_comparison,
)
logger = get_logger("week10_experiments")
def _normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())
def _build_week10_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Week 10: Custom OCR Pipeline & Reading-Order Correction Report",
        "",
        f"**Detector:** `{summary['det_model']}`",
        f"**Recognizer:** `{summary['reco_model']}`",
        f"**Compute Device:** `{summary['device']}`",
        "",
        "## 1. Original OCR vs. Corrected Reading-Order Comparison",
        "",
        "| Document | Format | Columns Detected | Words | Reordered vs docTR | Naive Row-Order WER | docTR Default WER | Corrected WER |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["comparisons"]:
        lines.append(
            f"| `{row['name']}` | `{row['format']}` | {row['columns_detected']} | "
            f"{row['word_count']} | {row['reordered_tokens']} | "
            f"{row['naive_row_wer']:.4f} | {row['original_wer']:.4f} | {row['corrected_wer']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 2. Reading-Order Algorithm Design & Limitations",
            "",
            "The algorithm uses **Spanning-Band Partitioning + Recursive XY-Cut Gutter Segmentation**:",
            "- Wide spanning lines (titles, abstracts, newspaper mastheads) are kept above/below multi-column zones.",
            "- A vertical gutter is accepted only when BOTH left and right partitions contain >= 3 stacked lines and >= 5 words, preventing single-column documents or key-value lines from being misclassified as multi-column.",
            "",
            "**Documented Algorithm Limitations:**",
        ]
    )
    for lim in READING_ORDER_LIMITATIONS:
        lines.append(f"- {lim}")
    lines.extend(
        [
            "",
            "## 3. Saved Artifacts (`outputs/week10/`)",
            "",
            "- `outputs/week10/week10_summary.json` — Complete quantitative metrics and configuration",
            "- `outputs/week10/<doc>_ocr.json` & `<doc>_reading_order.txt` — Original vs corrected transcripts and coordinates",
            "- `outputs/week10/<doc>_reading_order_comparison.png` — Side-by-side visual reading-order paths",
        ]
    )
    return "\n".join(lines) + "\n"
def run_week10_experiments(
    output_dir: Path = OUTPUT_DIR / "week10",
    report_path: Path = REPORTS_DIR / "week10_pipeline_and_reading_order_report.md",
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = ensure_week10_test_documents()
    pipeline = CustomOCRPipeline(
        PipelineConfig(
            apply_preprocessing=False,
            apply_reading_order=True,
            det_box_thresh=0.10,
            prefer_gpu=prefer_gpu,
        )
    )
    prep_pipeline = CustomOCRPipeline(
        PipelineConfig(
            apply_preprocessing=True,
            apply_reading_order=True,
            det_box_thresh=0.10,
            prefer_gpu=prefer_gpu,
        )
    )
    comparisons: List[Dict[str, Any]] = []

    for doc_key, info in docs.items():
        expected = _normalize_whitespace(info["expected_text"])
        for fmt_key in ("png", "pdf"):
            file_path = Path(info[fmt_key])
            ocr_res = pipeline.run(file_path)
            page0 = ocr_res.pages[0]

            orig_norm = _normalize_whitespace(ocr_res.original_full_text)
            corr_norm = _normalize_whitespace(ocr_res.corrected_full_text)
            naive_lines = _group_words_into_lines(page0.original_words, y_tol_ratio=0.55)
            naive_norm = _normalize_whitespace(" ".join(w.text for ln in naive_lines for w in ln))

            naive_wer = compute_wer(naive_norm, expected)
            orig_cer = compute_cer(orig_norm, expected)
            corr_cer = compute_cer(corr_norm, expected)
            orig_wer = compute_wer(orig_norm, expected)
            corr_wer = compute_wer(corr_norm, expected)

            tag = f"{doc_key}_{fmt_key}"
            json_out = output_dir / f"{tag}_ocr.json"
            json_out.write_text(
                json.dumps(ocr_res.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            txt_out = output_dir / f"{tag}_reading_order.txt"
            txt_out.write_text(
                "=== ORIGINAL OCR READING ORDER ===\n"
                + ocr_res.original_full_text
                + "\n\n=== CORRECTED READING ORDER ===\n"
                + ocr_res.corrected_full_text
                + "\n",
                encoding="utf-8",
            )
            if fmt_key == "png":
                page_img = load_document(file_path)[0]
                render_reading_order_comparison(
                    page_image=page_img,
                    page_result=page0,
                    output_path=output_dir / f"{doc_key}_reading_order_comparison.png",
                    title=f"Week 10 Reading Order Comparison: {doc_key}",
                )
            comparisons.append(
                {
                    "name": doc_key,
                    "format": fmt_key,
                    "columns_detected": page0.layout_summary["columns_detected"],
                    "word_count": len(page0.ordered_words),
                    "reordered_tokens": page0.layout_summary["reordered_tokens"],
                    "naive_row_wer": round(naive_wer, 4),
                    "original_cer": round(orig_cer, 4),
                    "corrected_cer": round(corr_cer, 4),
                    "original_wer": round(orig_wer, 4),
                    "corrected_wer": round(corr_wer, 4),
                    "json_path": str(json_out),
                    "txt_path": str(txt_out),
                }
            )
    prep_res = prep_pipeline.run(docs["single_column"]["png"])
    prep_wer = compute_wer(
        _normalize_whitespace(prep_res.corrected_full_text),
        _normalize_whitespace(docs["single_column"]["expected_text"]),
    )
    summary = {
        "det_model": pipeline.det_label,
        "reco_model": pipeline.reco_label,
        "device": pipeline.device_info.device_name,
        "preprocessed_single_column_wer": round(prep_wer, 4),
        "comparisons": comparisons,
        "limitations": READING_ORDER_LIMITATIONS,
    }
    (output_dir / "week10_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    report_md = _build_week10_report(summary)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    (output_dir / "week10_report.md").write_text(report_md, encoding="utf-8")
    return summary
if __name__ == "__main__":
    out = run_week10_experiments()
    print("\n=== WEEK 10 PIPELINE & READING-ORDER SUMMARY ===")
    print(f"Detector   : {out['det_model']}")
    print(f"Recognizer : {out['reco_model']}")
    print(f"Device     : {out['device']}")
    for row in out["comparisons"]:
        print(
            f"  {row['name']:<24} ({row['format']}) | cols={row['columns_detected']} | "
            f"words={row['word_count']:>3d} | naive_WER={row['naive_row_wer']:.4f} | "
            f"docTR_WER={row['original_wer']:.4f} -> corrected_WER={row['corrected_wer']:.4f}"
        )
    sys.exit(0)
