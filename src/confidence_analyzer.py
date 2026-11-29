"""Confidence tier analysis for raw docTR pseudo-labels (Week 5)."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.logger import get_logger


logger = get_logger("confidence_analyzer")


@dataclass(frozen=True)
class ConfidenceThresholds:
    """Configurable thresholds separating High, Medium, and Low OCR confidence."""

    high_min: float = 0.85
    medium_min: float = 0.60
    doc_mean_warning_threshold: float = 0.80
    doc_low_ratio_warning_threshold: float = 0.25


def classify_confidence(score: float, thresholds: ConfidenceThresholds) -> str:
    """Classify a single word confidence score into high, medium, or low."""
    if score >= thresholds.high_min:
        return "high"
    if score >= thresholds.medium_min:
        return "medium"
    return "low"


def analyze_pseudo_label_confidence(
    per_image_annotations: Sequence[Dict[str, Any]],
    output_json_path: Path,
    thresholds: ConfidenceThresholds | None = None,
) -> Dict[str, Any]:
    """Analyze confidence tiers without deleting any raw predictions."""
    cfg = thresholds or ConfidenceThresholds()

    tier_counts = {"high": 0, "medium": 0, "low": 0}
    total_words = 0
    empty_text_words = 0
    all_confidences: List[float] = []
    questionable_documents: List[Dict[str, Any]] = []

    for doc in per_image_annotations:
        img_name = doc["image"]
        words = doc.get("words", [])
        doc_confs: List[float] = []
        doc_low = 0
        doc_empty = 0

        for word in words:
            conf = float(word.get("confidence", 0.0))
            text = str(word.get("text", ""))
            tier = classify_confidence(conf, cfg)
            tier_counts[tier] += 1
            total_words += 1
            all_confidences.append(conf)
            doc_confs.append(conf)

            if tier == "low":
                doc_low += 1
            if not text.strip():
                empty_text_words += 1
                doc_empty += 1

        doc_mean = sum(doc_confs) / len(doc_confs) if doc_confs else 0.0
        low_ratio = (doc_low / len(words)) if words else 1.0

        reasons: List[str] = []
        if len(words) == 0:
            reasons.append("zero_words_detected")
        if doc_mean < cfg.doc_mean_warning_threshold:
            reasons.append(f"low_mean_confidence ({doc_mean:.3f} < {cfg.doc_mean_warning_threshold:.2f})")
        if low_ratio > cfg.doc_low_ratio_warning_threshold and len(words) > 0:
            reasons.append(f"high_low_conf_ratio ({low_ratio:.2%})")
        if doc_empty > 0:
            reasons.append(f"empty_text_tokens ({doc_empty})")

        if reasons:
            questionable_documents.append(
                {
                    "image_filename": img_name,
                    "word_count": len(words),
                    "mean_confidence": round(doc_mean, 4),
                    "low_confidence_words": doc_low,
                    "low_confidence_ratio": round(low_ratio, 4),
                    "empty_text_words": doc_empty,
                    "reasons": reasons,
                }
            )

    mean_global = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
    report = {
        "thresholds": asdict(cfg),
        "policy": "All raw predictions preserved; low-confidence tokens flagged for manual review.",
        "total_documents_analyzed": len(per_image_annotations),
        "total_words": total_words,
        "empty_text_words": empty_text_words,
        "global_mean_confidence": round(mean_global, 4),
        "confidence_distribution": {
            "high": {
                "count": tier_counts["high"],
                "percentage": round((tier_counts["high"] / total_words) * 100, 2) if total_words else 0.0,
            },
            "medium": {
                "count": tier_counts["medium"],
                "percentage": round((tier_counts["medium"] / total_words) * 100, 2) if total_words else 0.0,
            },
            "low": {
                "count": tier_counts["low"],
                "percentage": round((tier_counts["low"] / total_words) * 100, 2) if total_words else 0.0,
            },
        },
        "questionable_documents_count": len(questionable_documents),
        "questionable_documents": questionable_documents,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Confidence analysis: %d words (high=%d, med=%d, low=%d), %d questionable docs -> %s",
        total_words,
        tier_counts["high"],
        tier_counts["medium"],
        tier_counts["low"],
        len(questionable_documents),
        output_json_path,
    )
    return report
