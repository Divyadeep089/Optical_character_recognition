"""Week 9 visualization charts and plain-text summary report generator."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

from src.logger import get_logger


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("week9_report")


def generate_week9_charts(
    train_summary: Dict[str, Any],
    comparison_rows: List[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Path]:
    """Generate training_loss.png, cer_comparison.png, and wer_comparison.png."""
    output_dir.mkdir(parents=True, exist_ok=True)
    history = train_summary.get("history", [])

    # 1. Training & Validation Loss Chart
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    if history:
        epochs = [h["epoch"] for h in history]
        tr_losses = [h["train_loss"] for h in history]
        va_losses = [h["val_loss"] for h in history]
        ax.plot(epochs, tr_losses, marker="o", linewidth=2.2, color="#2b6cb0", label="Train CTC Loss")
        ax.plot(epochs, va_losses, marker="s", linewidth=2.2, color="#dd6b20", label="Val CTC Loss")
        if train_summary.get("initial_val_loss") is not None:
            ax.axhline(
                train_summary["initial_val_loss"],
                color="#718096",
                linestyle="--",
                label=f"Pretrained Val Loss ({train_summary['initial_val_loss']:.4f})",
            )
        for x, y in zip(epochs, tr_losses):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5)
        for x, y in zip(epochs, va_losses):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5)
        ax.set_xticks(epochs)
    ax.set_title("Week 9 CRNN (crnn_vgg16_bn) Fine-Tuning Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CTC Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    loss_path = output_dir / "training_loss.png"
    fig.savefig(loss_path, dpi=180)
    plt.close(fig)

    # Filter validation-set rows for primary CER and WER comparison charts
    val_rows = [r for r in comparison_rows if r.get("dataset") == "week7_val_5040"]
    if not val_rows:
        val_rows = comparison_rows

    labels = [r["model_name"] for r in val_rows]
    cer_vals = [float(r["cer"]) * 100.0 for r in val_rows]
    wer_vals = [float(r["wer"]) * 100.0 for r in val_rows]
    colors = ["#718096", "#2f855a", "#2b6cb0", "#805ad5"][: len(labels)]

    # 2. CER Comparison Chart
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bars = ax.bar(labels, cer_vals, color=colors, width=0.5, edgecolor="#1a202c")
    y_max = max(cer_vals) if cer_vals and max(cer_vals) > 0 else 5.0
    ax.set_ylim(0, y_max * 1.25)
    for bar, val in zip(bars, cer_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + y_max * 0.03, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.set_title("Week 9 Character Error Rate (CER %) Comparison (Validation Set)", fontweight="bold")
    ax.set_ylabel("CER (%) - Lower is Better")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    cer_path = output_dir / "cer_comparison.png"
    fig.savefig(cer_path, dpi=180)
    plt.close(fig)

    # 3. WER Comparison Chart
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bars = ax.bar(labels, wer_vals, color=colors, width=0.5, edgecolor="#1a202c")
    y_max_w = max(wer_vals) if wer_vals and max(wer_vals) > 0 else 10.0
    ax.set_ylim(0, y_max_w * 1.25)
    for bar, val in zip(bars, wer_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + y_max_w * 0.03, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.set_title("Week 9 Word Error Rate (WER %) Comparison (Validation Set)", fontweight="bold")
    ax.set_ylabel("WER (%) - Lower is Better")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    wer_path = output_dir / "wer_comparison.png"
    fig.savefig(wer_path, dpi=180)
    plt.close(fig)

    return {
        "training_loss": loss_path,
        "cer_comparison": cer_path,
        "wer_comparison": wer_path,
    }


def write_week9_text_report(
    dataset_validation: Dict[str, Any],
    sanity_summary: Dict[str, Any],
    train_summary: Dict[str, Any],
    pretrained_val: Dict[str, Any],
    finetuned_val: Dict[str, Any],
    pretrained_w4: Optional[Dict[str, Any]],
    finetuned_w4: Optional[Dict[str, Any]],
    alt_result: Optional[Dict[str, Any]],
    report_path: Path,
) -> Path:
    """Write comprehensive Week 9 plain-text evaluation & training report."""
    lines: List[str] = [
        "========================================================================",
        "WEEK 9: PRETRAINED CNN RECOGNITION MODEL FINE-TUNING REPORT",
        "========================================================================",
        f"Architecture            : {train_summary['arch']}",
        f"Compute Device          : {train_summary['device']} ({train_summary['device_type']})",
        f"Training Samples        : {dataset_validation['train']['valid_pairs']}",
        f"Validation Samples      : {dataset_validation['val']['valid_pairs']}",
        f"Dataset Valid           : {dataset_validation['dataset_valid']}",
        f"Unseen Val Chars        : {dataset_validation['val_chars_missing_from_train']}",
        "",
        "--- 1. SANITY TRAINING RUN ---",
        f"Samples (train/val)     : {sanity_summary['train_samples']} / {sanity_summary['val_samples']}",
        f"Completed Epochs        : {sanity_summary['completed_epochs']}/{sanity_summary['requested_epochs']}",
        f"Sanity History          : {sanity_summary['history']}",
        "",
        "--- 2. FULL CRNN FINE-TUNING RUN ---",
        f"Batch Size / LR         : {train_summary['final_batch_size']} / {train_summary['learning_rate']}",
        f"Completed Epochs        : {train_summary['completed_epochs']} / {train_summary['requested_epochs']}",
        f"Completed Full Schedule : {train_summary['completed_full_schedule']}",
        f"Interrupted by Budget   : {train_summary['interrupted_by_time_budget']}",
        f"Elapsed Time (s)        : {train_summary['elapsed_seconds']}",
        f"Pretrained Initial Loss : {train_summary['initial_val_loss']}",
        f"Best Val Loss           : {train_summary['best_val_loss']}",
        f"Best Checkpoint         : {train_summary['best_checkpoint']}",
        f"Latest Checkpoint       : {train_summary['latest_checkpoint']}",
        "",
        "Epoch-by-Epoch Loss History:",
    ]
    for h in train_summary["history"]:
        lines.append(
            f"  Epoch {h['epoch']}: train_loss={h['train_loss']:.4f}, val_loss={h['val_loss']:.4f}, "
            f"duration={h['epoch_seconds']}s"
        )

    lines.extend(
        [
            "",
            "--- 3. PRETRAINED vs FINE-TUNED EVALUATION (WEEK 7 VALIDATION SET) ---",
        ]
    )
    for tag, res in (("Pretrained crnn_vgg16_bn", pretrained_val), ("Fine-Tuned crnn_vgg16_bn", finetuned_val)):
        lines.append(
            f"  {tag:<26} | CER={res['cer']:.4f} | WER={res['wer']:.4f} | "
            f"Acc={res['recognition_accuracy']:.4f} ({res['exact_matches']}/{res['samples_evaluated']}) | "
            f"Speed={res['avg_inference_ms_per_crop']:.3f} ms/crop | Size={res['model_size_mb']} MB"
        )

    if alt_result is not None:
        av = alt_result["val_eval"]
        lines.append(
            f"  {av['model_name']:<26} | CER={av['cer']:.4f} | WER={av['wer']:.4f} | "
            f"Acc={av['recognition_accuracy']:.4f} ({av['exact_matches']}/{av['samples_evaluated']}) | "
            f"Speed={av['avg_inference_ms_per_crop']:.3f} ms/crop | Size={av['model_size_mb']} MB"
        )

    if pretrained_w4 and finetuned_w4:
        lines.extend(
            [
                "",
                "--- 4. WEEK 4 FIXED 30-WORD BENCHMARK ---",
                f"  Pretrained crnn_vgg16_bn : CER={pretrained_w4['cer']:.4f}, WER={pretrained_w4['wer']:.4f}, Acc={pretrained_w4['recognition_accuracy']:.4f} ({pretrained_w4['exact_matches']}/{pretrained_w4['samples_evaluated']})",
                f"  Fine-Tuned crnn_vgg16_bn : CER={finetuned_w4['cer']:.4f}, WER={finetuned_w4['wer']:.4f}, Acc={finetuned_w4['recognition_accuracy']:.4f} ({finetuned_w4['exact_matches']}/{finetuned_w4['samples_evaluated']})",
            ]
        )
        if alt_result and alt_result.get("week4_eval"):
            aw4 = alt_result["week4_eval"]
            lines.append(
                f"  {aw4['model_name']:<24} : CER={aw4['cer']:.4f}, WER={aw4['wer']:.4f}, Acc={aw4['recognition_accuracy']:.4f} ({aw4['exact_matches']}/{aw4['samples_evaluated']})"
            )

    lines.extend(
        [
            "",
            "--- 5. COMMON OCR ERROR INSPECTION (VALIDATION SET) ---",
            f"Pretrained Error Counts : {pretrained_val['error_inspection']['category_counts']}",
            f"Fine-Tuned Error Counts : {finetuned_val['error_inspection']['category_counts']}",
            "",
            "Sample Fine-Tuned Error Examples:",
        ]
    )
    for cat, examples in finetuned_val["error_inspection"]["examples"].items():
        lines.append(f"  [{cat}] (showing up to 3):")
        if not examples:
            lines.append("    (none)")
        for ex in examples[:3]:
            lines.append(
                f"    crop={ex['crop_name']} | GT={ex['ground_truth']!r} | Pred={ex['predicted_text']!r} | conf={ex['confidence']:.3f}"
            )

    lines.extend(
        [
            "",
            "--- 6. REMAINING WORK / NEXT STEPS ---",
            "- Continue multi-epoch CRNN fine-tuning with --resume if more epochs are desired.",
            "- Proceed to Week 10: Reading Order Correction (multi-column & layout sorting).",
            "========================================================================",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved Week 9 report to %s", report_path)
    return report_path
