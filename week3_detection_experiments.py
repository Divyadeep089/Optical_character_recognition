"""Week 3 DBNet (db_resnet50) detection experiments and threshold analysis."""

import json
from pathlib import Path
from typing import Any, Dict

from demo.generate_sample_docs import ensure_sample_documents
from demo.generate_week3_test_docs import ensure_week3_test_documents
from src.config import INPUT_DIR, OUTPUT_DIR, ensure_project_directories
from src.detection import (
    DEFAULT_THRESHOLDS,
    load_detection_model,
    prepare_detection_images,
    run_threshold_sweep,
    save_detection_results,
)
from src.logger import get_logger
from src.preprocessing import PreprocessingConfig


logger = get_logger("week3_experiments")


def run_week3_experiments(
    output_dir: Path = OUTPUT_DIR / "week3",
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run DBNet detection across preprocessed & challenge documents at thresholds 0.3..0.9."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_samples = ensure_sample_documents(INPUT_DIR)
    challenge_docs = ensure_week3_test_documents(INPUT_DIR)

    predictor, device_info = load_detection_model(
        arch="db_resnet50",
        pretrained=True,
        box_thresh=0.1,
        bin_thresh=0.3,
        prefer_gpu=prefer_gpu,
    )

    test_cases = {
        "preprocessed_sample": (base_samples["png"], True),
        "small_dense_text": (challenge_docs["small_dense"], False),
        "table_document": (challenge_docs["tables"], False),
        "mixed_font_sizes": (challenge_docs["mixed_fonts"], False),
    }

    prep_cfg = PreprocessingConfig(nlm_h=8.0, gaussian_kernel_size=3)
    summary: Dict[str, Any] = {
        "architecture": "db_resnet50",
        "device": device_info.device_name,
        "device_type": device_info.device_type,
        "thresholds_tested": list(DEFAULT_THRESHOLDS),
        "documents": {},
    }

    for doc_key, (doc_path, use_prep) in test_cases.items():
        pages = prepare_detection_images(
            doc_path,
            apply_preprocessing=use_prep,
            preprocessing_config=prep_cfg,
        )
        sweep = run_threshold_sweep(predictor, pages, thresholds=DEFAULT_THRESHOLDS)
        saved = save_detection_results(
            sweep_results=sweep,
            pages=pages,
            output_dir=output_dir,
            prefix=doc_key,
            primary_threshold=0.3,
        )

        threshold_stats = {}
        for t in DEFAULT_THRESHOLDS:
            page_res = sweep[t][0]
            threshold_stats[str(t)] = {
                "region_count": page_res.count,
                "mean_confidence": round(page_res.mean_confidence, 4),
                "min_confidence": round(page_res.min_confidence, 4),
                "max_confidence": round(page_res.max_confidence, 4),
            }

        summary["documents"][doc_key] = {
            "input_path": str(doc_path),
            "preprocessed": use_prep,
            "threshold_stats": threshold_stats,
            "artifacts": {k: str(v) for k, v in saved.items()},
        }

    summary_path = output_dir / "week3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved Week 3 summary to %s", summary_path)
    return summary


if __name__ == "__main__":
    res = run_week3_experiments()
    print("\n=== WEEK 3 DBNet (db_resnet50) THRESHOLD EXPERIMENT ===")
    print(f"Device: {res['device']} ({res['device_type']})")
    for doc_name, info in res["documents"].items():
        counts = {t: stats["region_count"] for t, stats in info["threshold_stats"].items()}
        confs = {t: stats["mean_confidence"] for t, stats in info["threshold_stats"].items()}
        print(f"\n[{doc_name}] (preprocessed={info['preprocessed']})")
        print(f"  Region counts by threshold : {counts}")
        print(f"  Mean confidences           : {confs}")
