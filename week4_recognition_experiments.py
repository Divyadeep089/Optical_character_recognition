"""Week 4 CRNN (crnn_vgg16_bn) recognition experiments, benchmark, and error analysis."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np

from demo.generate_sample_docs import ensure_sample_documents
from demo.generate_week4_benchmark import (
    STRESS_WORDS,
    ensure_30_word_benchmark,
    render_word_crop,
)
from src.config import GROUND_TRUTH_DIR, INPUT_DIR, OUTPUT_DIR, WORD_CROPS_DIR, ensure_project_directories
from src.detection import detect_text_regions, load_detection_model, prepare_detection_images
from src.logger import get_logger
from src.recognition import (
    WordCrop,
    analyze_word_error,
    create_recognition_gallery,
    extract_word_crops,
    load_recognition_model,
    load_word_crop_image,
    recognize_crops,
    save_recognition_json,
    save_word_crops,
    summarize_benchmark_errors,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("week4_experiments")


def _plot_font_and_blur_charts(
    font_rows: List[Dict[str, Any]],
    blur_rows: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save accuracy and confidence charts for font size and blur stress tests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Font size panel
    f_labels = [f"{r['font_size_px']}px" for r in font_rows]
    f_acc = [r["word_accuracy"] * 100.0 for r in font_rows]
    f_conf = [r["mean_confidence"] * 100.0 for r in font_rows]
    x1 = np.arange(len(f_labels))
    axes[0].bar(x1 - 0.18, f_acc, width=0.35, label="Word Accuracy (%)", color="#2b6cb0")
    axes[0].bar(x1 + 0.18, f_conf, width=0.35, label="Mean Confidence (%)", color="#38a169")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(f_labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_title("CRNN Performance Across Font Sizes", fontweight="bold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()

    # Blur panel
    b_labels = [r["condition"] for r in blur_rows]
    b_acc = [r["word_accuracy"] * 100.0 for r in blur_rows]
    b_conf = [r["mean_confidence"] * 100.0 for r in blur_rows]
    x2 = np.arange(len(b_labels))
    axes[1].bar(x2 - 0.18, b_acc, width=0.35, label="Word Accuracy (%)", color="#dd6b20")
    axes[1].bar(x2 + 0.18, b_conf, width=0.35, label="Mean Confidence (%)", color="#805ad5")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(b_labels, rotation=12)
    axes[1].set_ylim(0, 112)
    axes[1].set_title("CRNN Performance Under Gaussian Blur", fontweight="bold")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Week 4 CRNN (crnn_vgg16_bn) Sensitivity Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_week4_experiments(
    output_dir: Path = OUTPUT_DIR / "week4",
    word_crops_root: Path = WORD_CROPS_DIR,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run Week 4 CRNN extraction, 30-word benchmark, error categorization, and stress tests."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pretrained CRNN recognizer + DBNet detector (for real document word crops)
    reco_predictor, device_info = load_recognition_model(
        arch="crnn_vgg16_bn",
        pretrained=True,
        batch_size=64,
        prefer_gpu=prefer_gpu,
    )
    det_predictor, _ = load_detection_model(
        arch="db_resnet50",
        pretrained=True,
        prefer_gpu=prefer_gpu,
    )

    # 2. Extract word crops from sample_printed_document.png and save inside word_crops/
    samples = ensure_sample_documents(INPUT_DIR)
    doc_pages = prepare_detection_images(samples["png"], apply_preprocessing=False)
    det_results = detect_text_regions(det_predictor, doc_pages, confidence_threshold=0.3, return_maps=False)

    doc_crops = extract_word_crops(doc_pages[0], det_results[0].boxes, padding_px=2)
    doc_crops = save_word_crops(doc_crops, output_dir=word_crops_root / "document_crops", prefix="doc_word")
    doc_preds = recognize_crops(reco_predictor, doc_crops)

    doc_json_path = save_recognition_json(
        doc_preds,
        output_path=output_dir / "document_word_predictions.json",
        metadata={
            "source_document": str(samples["png"]),
            "device": device_info.device_name,
        },
    )
    doc_gallery_items = [
        (c.image, r.predicted_text, r.confidence, None)
        for c, r in zip(doc_crops[:30], doc_preds[:30])
    ]
    doc_gallery_path = create_recognition_gallery(
        doc_gallery_items,
        output_path=output_dir / "document_crops_gallery.png",
        title="Week 4: CRNN Predictions on Extracted Document Word Crops (First 30)",
    )

    # 3. Evaluate 30-word benchmark against manually provided ground truth
    bench_manifest = ensure_30_word_benchmark(
        crops_dir=word_crops_root / "benchmark_30",
        gt_path=GROUND_TRUTH_DIR / "week4_30word_gt.json",
    )
    bench_crops = [
        WordCrop(
            crop_idx=item["crop_idx"],
            page_idx=0,
            bbox_px=(0, 0, 0, 0),
            image=load_word_crop_image(item["image_path"]),
            crop_path=Path(item["image_path"]),
        )
        for item in bench_manifest
    ]
    bench_preds = recognize_crops(reco_predictor, bench_crops)

    error_analyses = []
    gallery_items = []
    for item, crop, pred in zip(bench_manifest, bench_crops, bench_preds):
        analysis = analyze_word_error(
            ground_truth=item["ground_truth"],
            predicted_text=pred.predicted_text,
            confidence=pred.confidence,
        )
        error_analyses.append(
            {
                "crop_idx": item["crop_idx"],
                "font_size_px": item["font_size_px"],
                "blur_sigma": item["blur_sigma"],
                "crop_path": str(crop.crop_path),
                **analysis.to_dict(),
            }
        )
        gallery_items.append((crop.image, pred.predicted_text, pred.confidence, item["ground_truth"]))

    bench_summary = summarize_benchmark_errors(
        [
            analyze_word_error(r["ground_truth"], r["predicted_text"], r["confidence"])
            for r in error_analyses
        ]
    )
    bench_json_path = output_dir / "benchmark_30_results.json"
    bench_json_path.write_text(
        json.dumps(
            {
                "architecture": "crnn_vgg16_bn",
                "device": device_info.device_name,
                "summary": bench_summary,
                "per_word_results": error_analyses,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    bench_gallery_path = create_recognition_gallery(
        gallery_items,
        output_path=output_dir / "benchmark_30_gallery.png",
        title=(
            f"Week 4 30-Word Benchmark (Acc={bench_summary['word_accuracy']*100:.1f}% | "
            f"CER={bench_summary['character_error_rate']*100:.2f}%)"
        ),
        cols=5,
        max_items=30,
    )

    # 4. Stress tests: varying font sizes and blurred word images
    font_rows: List[Dict[str, Any]] = []
    for size_px in (8, 11, 16, 24, 32):
        crops = [
            WordCrop(
                crop_idx=i,
                page_idx=0,
                bbox_px=(0, 0, 0, 0),
                image=render_word_crop(word, font_size=size_px, blur_sigma=0.0),
            )
            for i, word in enumerate(STRESS_WORDS)
        ]
        preds = recognize_crops(reco_predictor, crops)
        analyses = [
            analyze_word_error(gt, p.predicted_text, p.confidence)
            for gt, p in zip(STRESS_WORDS, preds)
        ]
        agg = summarize_benchmark_errors(analyses)
        font_rows.append({"font_size_px": size_px, **agg})

    blur_rows: List[Dict[str, Any]] = []
    blur_conditions = [
        ("Sharp (sigma=0.0)", 0.0),
        ("Light Blur (0.8)", 0.8),
        ("Moderate Blur (1.4)", 1.4),
        ("Strong Blur (2.2)", 2.2),
    ]
    for label, sigma in blur_conditions:
        crops = [
            WordCrop(
                crop_idx=i,
                page_idx=0,
                bbox_px=(0, 0, 0, 0),
                image=render_word_crop(word, font_size=16, blur_sigma=sigma),
            )
            for i, word in enumerate(STRESS_WORDS)
        ]
        preds = recognize_crops(reco_predictor, crops)
        analyses = [
            analyze_word_error(gt, p.predicted_text, p.confidence)
            for gt, p in zip(STRESS_WORDS, preds)
        ]
        agg = summarize_benchmark_errors(analyses)
        blur_rows.append({"condition": label, "blur_sigma": sigma, **agg})

    stress_json_path = output_dir / "font_and_blur_experiments.json"
    stress_json_path.write_text(
        json.dumps(
            {
                "architecture": "crnn_vgg16_bn",
                "stress_words": STRESS_WORDS,
                "font_size_results": font_rows,
                "blur_results": blur_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    stress_chart_path = _plot_font_and_blur_charts(
        font_rows,
        blur_rows,
        output_path=output_dir / "font_and_blur_chart.png",
    )

    overall = {
        "device": device_info.device_name,
        "device_type": device_info.device_type,
        "document_crops_count": len(doc_crops),
        "document_crops_mean_conf": round(
            sum(r.confidence for r in doc_preds) / len(doc_preds), 4
        )
        if doc_preds
        else 0.0,
        "benchmark_30_summary": bench_summary,
        "font_size_results": font_rows,
        "blur_results": blur_rows,
        "artifacts": {
            "document_predictions_json": str(doc_json_path),
            "document_gallery": str(doc_gallery_path),
            "benchmark_30_json": str(bench_json_path),
            "benchmark_30_gallery": str(bench_gallery_path),
            "font_blur_json": str(stress_json_path),
            "font_blur_chart": str(stress_chart_path),
        },
    }
    (output_dir / "week4_summary.json").write_text(
        json.dumps(overall, indent=2), encoding="utf-8"
    )
    return overall


if __name__ == "__main__":
    summary = run_week4_experiments()
    print("\n=== WEEK 4 CRNN (crnn_vgg16_bn) RECOGNITION SUMMARY ===")
    print(f"Device              : {summary['device']} ({summary['device_type']})")
    print(
        f"Document Word Crops : {summary['document_crops_count']} crops | "
        f"mean_conf={summary['document_crops_mean_conf']:.4f}"
    )
    b = summary["benchmark_30_summary"]
    print(
        f"30-Word Benchmark   : Exact={b['exact_matches']}/{b['total_words']} "
        f"({b['word_accuracy']*100:.1f}%) | CER={b['character_error_rate']*100:.2f}% | "
        f"Mean Conf={b['mean_confidence']:.4f}"
    )
    print(f"Error Breakdown     : {b['error_categories']}")
    print("\nFont Size Sensitivity:")
    for r in summary["font_size_results"]:
        print(
            f"  {r['font_size_px']:>2d}px -> Acc={r['word_accuracy']*100:5.1f}% | "
            f"CER={r['character_error_rate']*100:5.2f}% | Conf={r['mean_confidence']:.4f}"
        )
    print("\nBlur Sensitivity:")
    for r in summary["blur_results"]:
        print(
            f"  {r['condition']:<20} -> Acc={r['word_accuracy']*100:5.1f}% | "
            f"CER={r['character_error_rate']*100:5.2f}% | Conf={r['mean_confidence']:.4f}"
        )
