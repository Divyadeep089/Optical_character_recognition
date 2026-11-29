"""JSON exporter for combined pseudo-labels and summary metadata (Week 5)."""

import json
from pathlib import Path
from typing import Any, Dict, Sequence

from src.logger import get_logger


logger = get_logger("annotation_exporter")


def export_pseudo_label_outputs(
    per_image_annotations: Sequence[Dict[str, Any]],
    failed_images: Sequence[Dict[str, Any]],
    confidence_report: Dict[str, Any],
    pseudo_labels_dir: Path,
    by_image_dir: Path,
    doctr_version: str,
    det_arch: str,
    reco_arch: str,
) -> Dict[str, Path]:
    """Write individual JSONs, combined pseudo_labels.json, and pseudo_label_summary.json."""
    pseudo_labels_dir.mkdir(parents=True, exist_ok=True)
    by_image_dir.mkdir(parents=True, exist_ok=True)

    # Ensure each document has its own up-to-date JSON file
    for doc in per_image_annotations:
        per_path = by_image_dir / f"{Path(doc['image']).stem}.json"
        if not per_path.exists():
            per_path.write_text(
                json.dumps(doc, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    total_words = sum(int(doc.get("word_count", len(doc.get("words", [])))) for doc in per_image_annotations)
    sources_breakdown: Dict[str, int] = {}
    for doc in per_image_annotations:
        src = str(doc.get("source_dataset", "unknown"))
        sources_breakdown[src] = sources_breakdown.get(src, 0) + 1

    combined_payload = {
        "metadata": {
            "ocr_engine": "docTR",
            "doctr_version": doctr_version,
            "det_arch": det_arch,
            "reco_arch": reco_arch,
            "pretrained": True,
            "is_preliminary_pseudo_label": True,
            "annotation_status": "pseudo_label",
            "warning": "Preliminary OCR pseudo-labels; not verified ground truth.",
            "total_documents": len(per_image_annotations),
            "failed_documents": len(failed_images),
            "total_words": total_words,
        },
        "documents": list(per_image_annotations),
    }

    combined_path = pseudo_labels_dir / "pseudo_labels.json"
    combined_path.write_text(
        json.dumps(combined_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_payload = {
        "ocr_engine": "docTR",
        "doctr_version": doctr_version,
        "det_arch": det_arch,
        "reco_arch": reco_arch,
        "pretrained": True,
        "is_preliminary_pseudo_label": True,
        "total_images_processed": len(per_image_annotations),
        "failed_images_count": len(failed_images),
        "total_recognized_words": total_words,
        "total_pseudo_labels_generated": total_words,
        "mean_words_per_document": round(total_words / len(per_image_annotations), 2)
        if per_image_annotations
        else 0.0,
        "sources_breakdown": sources_breakdown,
        "confidence_summary": {
            "global_mean_confidence": confidence_report.get("global_mean_confidence", 0.0),
            "distribution": confidence_report.get("confidence_distribution", {}),
            "questionable_documents_count": confidence_report.get("questionable_documents_count", 0),
        },
        "combined_json": str(combined_path),
        "per_image_dir": str(by_image_dir),
    }

    summary_path = pseudo_labels_dir / "pseudo_label_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Exported combined pseudo_labels.json (%d docs, %d words) and summary -> %s",
        len(per_image_annotations),
        total_words,
        pseudo_labels_dir,
    )
    return {
        "combined_json": combined_path,
        "summary_json": summary_path,
        "by_image_dir": by_image_dir,
    }
