"""Week 6 Baseline OCR Evaluation on Week 5 Validation Dataset (Real Ground Truth)."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
import numpy as np
from tqdm import tqdm

from src.config import OUTPUT_DIR, REPORTS_DIR, ensure_project_directories
from src.doctr_model import PretrainedDocTRRunner
from src.ground_truth_loader import prepare_week5_validation_ground_truth
from src.logger import get_logger
from src.metrics import (
    compute_cer,
    compute_f1,
    compute_precision,
    compute_recall,
    compute_wer,
    match_detection_boxes,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("week6_baseline_eval")


def _extract_predicted_words(exported_doc: Dict[str, Any], width: int, height: int) -> List[Dict[str, Any]]:
    """Extract reading-order words with clamped pixel bounding boxes from docTR export."""
    words: List[Dict[str, Any]] = []
    for page in exported_doc.get("pages", []):
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                for w in line.get("words", []):
                    geom = np.asarray(w["geometry"], dtype=float)
                    if geom.shape == (2, 2):
                        x1_n, y1_n = float(geom[0, 0]), float(geom[0, 1])
                        x2_n, y2_n = float(geom[1, 0]), float(geom[1, 1])
                    else:
                        x1_n, y1_n = float(geom[:, 0].min()), float(geom[:, 1].min())
                        x2_n, y2_n = float(geom[:, 0].max()), float(geom[:, 1].max())
                    x1 = max(0, min(width, int(round(x1_n * width))))
                    y1 = max(0, min(height, int(round(y1_n * height))))
                    x2 = max(0, min(width, int(round(x2_n * width))))
                    y2 = max(0, min(height, int(round(y2_n * height))))
                    words.append(
                        {
                            "text": str(w.get("value", "")).strip(),
                            "bbox_pixel": [x1, y1, x2, y2],
                            "confidence": float(w.get("confidence", 0.0)),
                        }
                    )
    return words


def generate_week6_charts(
    per_doc_rows: List[Dict[str, Any]],
    aggregate: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Path]:
    """Generate CER, WER, Precision/Recall, and Detection F1 charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    doc_indices = np.arange(1, len(per_doc_rows) + 1)
    short_labels = [r["image_filename"].replace(".png", "").replace("funsd_", "F") for r in per_doc_rows]

    # 1. CER Chart
    cer_vals = [r["page_cer"] * 100.0 for r in per_doc_rows]
    matched_cer_vals = [r["matched_word_cer"] * 100.0 for r in per_doc_rows]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(doc_indices - 0.18, cer_vals, width=0.35, color="#c53030", alpha=0.85, label="Page-Level CER (%)")
    ax.bar(doc_indices + 0.18, matched_cer_vals, width=0.35, color="#dd6b20", alpha=0.85, label="Matched-Box Word CER (%)")
    ax.axhline(aggregate["mean_page_cer"] * 100.0, color="#742a2a", linestyle="--", linewidth=1.5,
               label=f"Mean Page CER = {aggregate['mean_page_cer']*100:.2f}%")
    ax.axhline(aggregate["mean_matched_word_cer"] * 100.0, color="#9c4221", linestyle=":", linewidth=1.5,
               label=f"Mean Matched CER = {aggregate['mean_matched_word_cer']*100:.2f}%")
    ax.set_xticks(doc_indices)
    ax.set_xticklabels(short_labels, rotation=55, fontsize=8)
    ax.set_ylabel("Character Error Rate (%)")
    ax.set_title("Week 6 Baseline Character Error Rate (CER) on FUNSD Validation Set", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    cer_path = output_dir / "cer_chart.png"
    fig.savefig(cer_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. WER Chart
    wer_vals = [r["page_wer"] * 100.0 for r in per_doc_rows]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(doc_indices, wer_vals, width=0.58, color="#805ad5", alpha=0.88, label="Page-Level WER (%)")
    ax.axhline(aggregate["mean_page_wer"] * 100.0, color="#44337a", linestyle="--", linewidth=1.6,
               label=f"Mean Page WER = {aggregate['mean_page_wer']*100:.2f}%")
    ax.set_xticks(doc_indices)
    ax.set_xticklabels(short_labels, rotation=55, fontsize=8)
    ax.set_ylabel("Word Error Rate (%)")
    ax.set_title("Week 6 Baseline Word Error Rate (WER) on FUNSD Validation Set", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    wer_path = output_dir / "wer_chart.png"
    fig.savefig(wer_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Precision & Recall Chart
    prec_vals = [r["precision"] * 100.0 for r in per_doc_rows]
    rec_vals = [r["recall"] * 100.0 for r in per_doc_rows]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(doc_indices - 0.18, prec_vals, width=0.35, color="#2b6cb0", label="Precision (%)")
    ax.bar(doc_indices + 0.18, rec_vals, width=0.35, color="#38a169", label="Recall (%)")
    ax.axhline(aggregate["micro_precision"] * 100.0, color="#1a365d", linestyle="--", linewidth=1.4,
               label=f"Micro Precision = {aggregate['micro_precision']*100:.2f}%")
    ax.axhline(aggregate["micro_recall"] * 100.0, color="#22543d", linestyle=":", linewidth=1.4,
               label=f"Micro Recall = {aggregate['micro_recall']*100:.2f}%")
    ax.set_xticks(doc_indices)
    ax.set_xticklabels(short_labels, rotation=55, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Week 6 Detection Precision & Recall (IoU >= 0.5) Across Validation Docs", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    pr_path = output_dir / "precision_recall_chart.png"
    fig.savefig(pr_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Detection F1 Score Chart
    f1_vals = [r["f1"] * 100.0 for r in per_doc_rows]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(doc_indices, f1_vals, width=0.58, color="#319795", edgecolor="#234e52", label="Detection F1 (%)")
    ax.axhline(aggregate["micro_f1"] * 100.0, color="#234e52", linestyle="--", linewidth=1.6,
               label=f"Micro F1 = {aggregate['micro_f1']*100:.2f}% (TP={aggregate['total_tp']}, FP={aggregate['total_fp']}, FN={aggregate['total_fn']})")
    ax.set_xticks(doc_indices)
    ax.set_xticklabels(short_labels, rotation=55, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Week 6 Text Detection F1 Score (IoU >= 0.5) on FUNSD Validation Set", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    f1_path = output_dir / "detection_f1_chart.png"
    fig.savefig(f1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "cer_chart": cer_path,
        "wer_chart": wer_path,
        "precision_recall_chart": pr_path,
        "detection_f1_chart": f1_path,
    }


def _build_week6_report(
    summary: Dict[str, Any],
    per_doc_rows: List[Dict[str, Any]],
) -> str:
    """Format a Markdown baseline evaluation report using actual observed metrics."""
    agg = summary["aggregate_metrics"]
    lines = [
        "# Week 6: Pretrained Baseline OCR Evaluation Report",
        "",
        f"**Model:** docTR v{summary['doctr_version']} (`{summary['det_arch']}` + `{summary['reco_arch']}`, pretrained)",
        f"**Compute Device:** {summary['device']}",
        f"**Validation Dataset:** {summary['val_documents_evaluated']} FUNSD scanned forms from Week 5 80:20 validation split (official human-annotated ground truth)",
        f"**Detection Matching Criterion:** `IoU >= {summary['iou_threshold']}` (1-to-1 greedy optimal matching)",
        "",
        "---",
        "",
        "## 1. Aggregate Baseline Metrics",
        "",
        "| Metric | Value | Notes |",
        "| :--- | ---: | :--- |",
        f"| Documents Evaluated | {agg['documents_evaluated']} | Real FUNSD validation forms |",
        f"| Ground-Truth Words | {agg['total_gt_words']} | Official FUNSD non-empty words |",
        f"| Predicted Words | {agg['total_pred_words']} | Raw docTR predictions |",
        f"| True Positives (`TP`) | {agg['total_tp']} | Matched boxes (`IoU >= 0.5`) |",
        f"| False Positives (`FP`) | {agg['total_fp']} | Unmatched predicted boxes |",
        f"| False Negatives (`FN`) | {agg['total_fn']} | Missed ground-truth boxes |",
        f"| Micro Detection Precision | {agg['micro_precision']:.4f} | `TP / (TP + FP)` |",
        f"| Micro Detection Recall | {agg['micro_recall']:.4f} | `TP / (TP + FN)` |",
        f"| Micro Detection F1 Score | {agg['micro_f1']:.4f} | Harmonic mean of P and R |",
        f"| Mean Matched IoU | {agg['mean_matched_iou']:.4f} | Across `TP` pairs |",
        f"| Mean Page-Level CER | {agg['mean_page_cer']:.4f} | Full-page reading-order edit rate |",
        f"| Mean Page-Level WER | {agg['mean_page_wer']:.4f} | Full-page word edit rate |",
        f"| Mean Matched-Word CER | {agg['mean_matched_word_cer']:.4f} | Pure CRNN error on `TP` word boxes |",
        "",
        "---",
        "",
        "## 2. Worst / Challenging Validation Documents (Highest Page WER)",
        "",
        "| Image | GT Words | Pred Words | TP / FP / FN | Precision | Recall | F1 | Page CER | Page WER | Matched Word CER |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    top_hard = sorted(per_doc_rows, key=lambda r: r["page_wer"], reverse=True)[:10]
    for r in top_hard:
        lines.append(
            f"| `{r['image_filename']}` | {r['gt_words']} | {r['pred_words']} | "
            f"{r['tp']}/{r['fp']}/{r['fn']} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} | {r['page_cer']:.3f} | {r['page_wer']:.3f} | {r['matched_word_cer']:.3f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Generated Artifacts (`outputs/week6/`)",
            "",
            "- `outputs/week6/week6_baseline_metrics.json` — Complete JSON summary and per-document results",
            "- `outputs/week6/week6_per_document_metrics.csv` — Tabular per-document CSV metrics",
            "- `outputs/week6/cer_chart.png` — Page-level & matched-word CER chart",
            "- `outputs/week6/wer_chart.png` — Page-level WER chart",
            "- `outputs/week6/precision_recall_chart.png` — Detection Precision & Recall chart",
            "- `outputs/week6/detection_f1_chart.png` — Detection F1 Score chart",
        ]
    )
    return "\n".join(lines) + "\n"


def run_week6_baseline_evaluation(
    output_dir: Path = OUTPUT_DIR / "week6",
    report_path: Path = REPORTS_DIR / "week6_baseline_evaluation_report.md",
    iou_threshold: float = 0.5,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Evaluate pretrained docTR on Week 5 validation images against FUNSD ground truth."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_bundle = prepare_week5_validation_ground_truth()
    val_gt_docs = gt_bundle["val_ground_truth"]
    if not val_gt_docs:
        raise RuntimeError("No validation documents with word-level ground truth found.")

    runner = PretrainedDocTRRunner(
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        prefer_gpu=prefer_gpu,
    )

    per_doc_rows: List[Dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt_words = 0
    total_pred_words = 0
    matched_ious: List[float] = []
    matched_word_cers: List[float] = []

    for img_name, gt_doc in tqdm(
        sorted(val_gt_docs.items()),
        desc="Evaluating baseline OCR on val set",
        unit="doc",
    ):
        img_path = Path(gt_doc["image_path"])
        width = int(gt_doc["width"])
        height = int(gt_doc["height"])

        pred_out = runner.predict_image_file(img_path)
        pred_words = _extract_predicted_words(pred_out["exported"], width=width, height=height)
        gt_words = gt_doc["words"]

        pred_boxes = [w["bbox_pixel"] for w in pred_words]
        gt_boxes = [w["bbox_pixel"] for w in gt_words]
        match = match_detection_boxes(pred_boxes, gt_boxes, iou_threshold=iou_threshold)

        pred_full_text = " ".join(w["text"] for w in pred_words if w["text"])
        gt_full_text = gt_doc["full_text"]

        page_cer = compute_cer(pred_full_text, gt_full_text)
        page_wer = compute_wer(pred_full_text, gt_full_text)

        doc_matched_cers = [
            compute_cer(pred_words[p_idx]["text"], gt_words[g_idx]["text"])
            for p_idx, g_idx, _ in match.matched_pairs
        ]
        doc_matched_cer = (
            sum(doc_matched_cers) / len(doc_matched_cers) if doc_matched_cers else 1.0
        )

        total_tp += match.tp
        total_fp += match.fp
        total_fn += match.fn
        total_gt_words += len(gt_words)
        total_pred_words += len(pred_words)
        matched_ious.extend(iou for _, _, iou in match.matched_pairs)
        matched_word_cers.extend(doc_matched_cers)

        per_doc_rows.append(
            {
                "image_filename": img_name,
                "gt_words": len(gt_words),
                "pred_words": len(pred_words),
                "tp": match.tp,
                "fp": match.fp,
                "fn": match.fn,
                "precision": round(match.precision, 4),
                "recall": round(match.recall, 4),
                "f1": round(match.f1, 4),
                "mean_iou": round(match.mean_iou, 4),
                "page_cer": round(page_cer, 4),
                "page_wer": round(page_wer, 4),
                "matched_word_cer": round(doc_matched_cer, 4),
            }
        )

    micro_precision = compute_precision(total_tp, total_fp)
    micro_recall = compute_recall(total_tp, total_fn)
    micro_f1 = compute_f1(micro_precision, micro_recall)
    mean_matched_iou = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0
    mean_page_cer = sum(r["page_cer"] for r in per_doc_rows) / len(per_doc_rows)
    mean_page_wer = sum(r["page_wer"] for r in per_doc_rows) / len(per_doc_rows)
    mean_matched_word_cer = (
        sum(matched_word_cers) / len(matched_word_cers) if matched_word_cers else 1.0
    )

    aggregate = {
        "documents_evaluated": len(per_doc_rows),
        "total_gt_words": total_gt_words,
        "total_pred_words": total_pred_words,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "micro_precision": round(micro_precision, 4),
        "micro_recall": round(micro_recall, 4),
        "micro_f1": round(micro_f1, 4),
        "mean_matched_iou": round(mean_matched_iou, 4),
        "mean_page_cer": round(mean_page_cer, 4),
        "mean_page_wer": round(mean_page_wer, 4),
        "mean_matched_word_cer": round(mean_matched_word_cer, 4),
    }

    charts = generate_week6_charts(per_doc_rows, aggregate, output_dir=output_dir)

    summary = {
        "doctr_version": runner.doctr_version,
        "det_arch": runner.det_arch,
        "reco_arch": runner.reco_arch,
        "device": runner.device_info.device_name,
        "iou_threshold": iou_threshold,
        "val_documents_total": len(gt_bundle["split_info"]["val_images"]),
        "val_documents_evaluated": len(per_doc_rows),
        "val_documents_skipped_no_word_gt": gt_bundle["skipped_without_word_gt"],
        "aggregate_metrics": aggregate,
        "per_document_metrics": per_doc_rows,
        "charts": {k: str(v) for k, v in charts.items()},
    }

    json_path = output_dir / "week6_baseline_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = output_dir / "week6_per_document_metrics.csv"
    fieldnames = list(per_doc_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_doc_rows)

    md_text = _build_week6_report(summary, per_doc_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md_text, encoding="utf-8")
    (output_dir / "week6_baseline_report.md").write_text(md_text, encoding="utf-8")

    logger.info(
        "Week 6 evaluation complete (%d docs): P=%.4f R=%.4f F1=%.4f | Page CER=%.4f WER=%.4f | Matched Word CER=%.4f",
        len(per_doc_rows),
        micro_precision,
        micro_recall,
        micro_f1,
        mean_page_cer,
        mean_page_wer,
        mean_matched_word_cer,
    )
    return {
        "summary": summary,
        "json_path": json_path,
        "csv_path": csv_path,
        "report_path": report_path,
        "charts": charts,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options for Week 6 baseline evaluation."""
    parser = argparse.ArgumentParser(
        description="Week 6: Evaluate pretrained docTR OCR on the Week 5 validation set."
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for detection matching.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    res = run_week6_baseline_evaluation(
        iou_threshold=args.iou_threshold,
        prefer_gpu=not args.cpu,
    )
    agg = res["summary"]["aggregate_metrics"]
    print("\n=== WEEK 6 BASELINE EVALUATION SUMMARY ===")
    print(json.dumps(agg, indent=2))
    print(f"JSON   : {res['json_path']}")
    print(f"CSV    : {res['csv_path']}")
    print(f"Report : {res['report_path']}")
    sys.exit(0)
