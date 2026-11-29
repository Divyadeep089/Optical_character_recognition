"""Week 8 DBNet (db_resnet50) Fine-Tuning, LR Experiments, and Pretrained vs Fine-Tuned Evaluation."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib

from src.config import DETECTION_CHECKPOINTS_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_project_directories
from src.logger import get_logger
from src.train_detection import (
    DetectionTrainingConfig,
    evaluate_detector_f1,
    train_dbnet,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("week8_train_detection")


def _plot_week8_charts(
    lr_runs: List[Dict[str, Any]],
    full_run: Dict[str, Any],
    pretrained_eval: Dict[str, Any],
    finetuned_eval: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Path]:
    """Generate training loss, validation loss, epoch/LR comparison, and F1 comparison charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    full_hist = full_run["history"]
    epochs = [h["epoch"] for h in full_hist]
    tr_losses = [h["train_loss"] for h in full_hist]
    va_losses = [h["val_loss"] for h in full_hist]

    # 1. Training Loss Graph
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(epochs, tr_losses, marker="o", linewidth=2.2, color="#2b6cb0", label="Train Loss")
    for x, y in zip(epochs, tr_losses):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set_title(f"DBNet Training Loss (lr={full_run['config']['learning_rate']})", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    tr_path = output_dir / "training_loss_curve.png"
    fig.savefig(tr_path, dpi=180)
    plt.close(fig)

    # 2. Validation Loss Graph
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(epochs, va_losses, marker="s", linewidth=2.2, color="#dd6b20", label="Validation Loss")
    for x, y in zip(epochs, va_losses):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set_title(f"DBNet Validation Loss (lr={full_run['config']['learning_rate']})", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    va_path = output_dir / "validation_loss_curve.png"
    fig.savefig(va_path, dpi=180)
    plt.close(fig)

    # 3. Epoch Comparison + LR Experiment Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    axes[0].plot(epochs, tr_losses, marker="o", linewidth=2, color="#2b6cb0", label="Train Loss")
    axes[0].plot(epochs, va_losses, marker="s", linewidth=2, color="#dd6b20", label="Val Loss")
    axes[0].set_title(
        f"Epoch Comparison ({full_run['overfitting_analysis']['status']})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("DBNet Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    colors = ["#c53030", "#2b6cb0", "#2f855a"]
    for run, color in zip(lr_runs, colors):
        lr_val = run["config"]["learning_rate"]
        lr_epochs = [h["epoch"] for h in run["history"]]
        lr_val_losses = [h["val_loss"] for h in run["history"]]
        axes[1].plot(lr_epochs, lr_val_losses, marker="o", linewidth=2, color=color, label=f"lr={lr_val} (val)")
    axes[1].set_title("Learning Rate Experiment (0.01 vs 0.001 vs 0.0001)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    ep_path = output_dir / "epoch_and_lr_comparison.png"
    fig.savefig(ep_path, dpi=180)
    plt.close(fig)

    # 4. Pretrained vs Fine-Tuned Detection F1 Chart (Week 6 metric)
    metrics_names = ["Precision", "Recall", "F1 Score", "Mean IoU"]
    pre_vals = [
        pretrained_eval["precision"] * 100.0,
        pretrained_eval["recall"] * 100.0,
        pretrained_eval["f1"] * 100.0,
        pretrained_eval["mean_matched_iou"] * 100.0,
    ]
    ft_vals = [
        finetuned_eval["precision"] * 100.0,
        finetuned_eval["recall"] * 100.0,
        finetuned_eval["f1"] * 100.0,
        finetuned_eval["mean_matched_iou"] * 100.0,
    ]
    x = list(range(len(metrics_names)))
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar([i - 0.18 for i in x], pre_vals, width=0.35, color="#718096", label="Pretrained db_resnet50")
    b2 = ax.bar([i + 0.18 for i in x], ft_vals, width=0.35, color="#2f855a", label="Fine-Tuned db_resnet50")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Week 8: Pretrained vs Fine-Tuned DBNet (Week 6 IoU>=0.5 Metric)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    f1_path = output_dir / "pretrained_vs_finetuned_f1.png"
    fig.savefig(f1_path, dpi=180)
    plt.close(fig)

    return {
        "training_loss_curve": tr_path,
        "validation_loss_curve": va_path,
        "epoch_and_lr_comparison": ep_path,
        "pretrained_vs_finetuned_f1": f1_path,
    }


def _build_week8_report(results: Dict[str, Any]) -> str:
    """Create a Markdown report documenting all real Week 8 training & F1 results."""
    full_run = results["full_training_run"]
    ov = full_run["overfitting_analysis"]
    pre = results["pretrained_eval"]
    ft = results["finetuned_eval"]
    delta_f1 = round((ft["f1"] - pre["f1"]) * 100.0, 2)

    lines = [
        "# Week 8: DBNet (`db_resnet50`) Fine-Tuning & Evaluation Report",
        "",
        f"**Compute Device:** {full_run['device']} (`{full_run['device_type']}`)",
        f"**Training Samples:** {full_run['train_samples']} | **Validation Samples:** {full_run['val_samples']}",
        f"**Best Checkpoint:** `{full_run['best_checkpoint']}`",
        "",
        "## 1. Smoke Test (1-2 Epochs)",
        "",
        f"- Smoke run (`epochs={results['smoke_test_run']['config']['epochs']}`, `lr={results['smoke_test_run']['config']['learning_rate']}`) completed: "
        f"`train_loss`: `{results['smoke_test_run']['history'][0]['train_loss']:.4f}` -> `{results['smoke_test_run']['history'][-1]['train_loss']:.4f}`, "
        f"`val_loss`: `{results['smoke_test_run']['history'][0]['val_loss']:.4f}` -> `{results['smoke_test_run']['history'][-1]['val_loss']:.4f}`.",
        "",
        "## 2. Learning Rate Experiment (`0.01`, `0.001`, `0.0001`)",
        "",
        "| Learning Rate | Final Train Loss | Best Val Loss | Final Val Loss | Val F1 (IoU>=0.5) | Overfitting Check |",
        "| ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for lr_run in results["lr_experiments"]:
        o = lr_run["overfitting_analysis"]
        lines.append(
            f"| `{lr_run['config']['learning_rate']}` | {o['final_train_loss']:.4f} | "
            f"{o['best_val_loss']:.4f} | {o['final_val_loss']:.4f} | "
            f"{lr_run.get('val_f1', 0.0):.4f} | `{o['status']}` |"
        )

    lines.extend(
        [
            "",
            f"**Selected Best Learning Rate:** `{results['selected_best_lr']}`",
            "",
            "## 3. Full Fine-Tuning Epoch History",
            "",
            "| Epoch | Train Loss | Validation Loss | Learning Rate |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in full_run["history"]:
        lines.append(
            f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_loss']:.4f} | `{row['learning_rate']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Overfitting Analysis",
            "",
            f"- **Status:** `{ov['status']}` (`overfitting_detected={ov['overfitting_detected']}`)",
            f"- **Best Epoch:** `{ov['best_epoch']}` (`best_val_loss={ov['best_val_loss']:.4f}`)",
            f"- **Generalization Gap (`final_val - final_train`):** `{ov['generalization_gap']:+.4f}`",
            f"- **Validation Rebound (`final_val - best_val`):** `{ov['val_loss_rebound']:+.4f}`",
            "",
            "## 5. Pretrained vs. Fine-Tuned Detection Performance (Week 6 `IoU >= 0.5` Metric)",
            "",
            "| Model | TP | FP | FN | Precision | Recall | F1 Score | Mean Matched IoU |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Pretrained `db_resnet50` | {pre['tp']} | {pre['fp']} | {pre['fn']} | {pre['precision']:.4f} | {pre['recall']:.4f} | {pre['f1']:.4f} | {pre['mean_matched_iou']:.4f} |",
            f"| Fine-Tuned `db_resnet50` | {ft['tp']} | {ft['fp']} | {ft['fn']} | {ft['precision']:.4f} | {ft['recall']:.4f} | {ft['f1']:.4f} | {ft['mean_matched_iou']:.4f} |",
            "",
            f"- **Net Detection F1 Change:** `{delta_f1:+.2f}` percentage points.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_week8_pipeline(
    batch_size: int = 2,
    smoke_epochs: int = 2,
    lr_sweep_epochs: int = 3,
    full_epochs: int = 6,
    prefer_gpu: bool = True,
    output_dir: Path = OUTPUT_DIR / "week8",
    report_path: Path = REPORTS_DIR / "week8_detection_finetuning_report.md",
) -> Dict[str, Any]:
    """Run Week 8 smoke test, LR sweep, full fine-tuning, and F1 comparison."""
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Attach file handler so complete training log is captured inside outputs/week8/
    from src.logger import get_logger as _get_logger
    _get_logger("train_detection", log_file=output_dir / "week8_training.log")

    # 1. Small 2-epoch smoke test before running LR sweep & full training
    smoke_cfg = DetectionTrainingConfig(
        batch_size=batch_size,
        learning_rate=1e-4,
        epochs=smoke_epochs,
        max_train_samples=16,
        max_val_samples=8,
        prefer_gpu=prefer_gpu,
    )
    smoke_run = train_dbnet(smoke_cfg, run_name="smoke_2epoch")

    # 2. Learning rate experiments: 0.01, 0.001, 0.0001
    lr_candidates = (0.01, 0.001, 0.0001)
    lr_experiments: List[Dict[str, Any]] = []
    for lr_val in lr_candidates:
        lr_cfg = DetectionTrainingConfig(
            batch_size=batch_size,
            learning_rate=lr_val,
            epochs=lr_sweep_epochs,
            prefer_gpu=prefer_gpu,
        )
        lr_tag = str(lr_val).replace(".", "p")
        lr_res = train_dbnet(lr_cfg, run_name=f"lr_{lr_tag}")
        lr_eval = evaluate_detector_f1(
            checkpoint_path=Path(lr_res["best_checkpoint"]),
            iou_threshold=0.5,
            prefer_gpu=prefer_gpu,
        )
        lr_res["val_f1"] = lr_eval["f1"]
        lr_res["val_precision"] = lr_eval["precision"]
        lr_res["val_recall"] = lr_eval["recall"]
        logger.info("LR=%g -> best_val_loss=%.4f | val_F1=%.4f", lr_val, lr_res["overfitting_analysis"]["best_val_loss"], lr_eval["f1"])
        lr_experiments.append(lr_res)

    # Select best LR by highest validation F1 (tie-broken by lowest best_val_loss)
    best_lr_run = max(
        lr_experiments,
        key=lambda r: (r["val_f1"], -r["overfitting_analysis"]["best_val_loss"]),
    )
    best_lr = float(best_lr_run["config"]["learning_rate"])
    logger.info("Selected best learning rate from sweep: %g (val_F1=%.4f)", best_lr, best_lr_run["val_f1"])

    # 3. Full fine-tuning run at selected best LR
    full_cfg = DetectionTrainingConfig(
        batch_size=batch_size,
        learning_rate=best_lr,
        epochs=full_epochs,
        prefer_gpu=prefer_gpu,
    )
    full_run = train_dbnet(
        full_cfg,
        run_name="full_db_resnet50",
        save_best_as="best_db_resnet50.pt",
    )

    # 4. Evaluate pretrained vs fine-tuned using Week 6 detection F1 metric
    pretrained_eval = evaluate_detector_f1(
        checkpoint_path=None,
        iou_threshold=0.5,
        prefer_gpu=prefer_gpu,
    )
    finetuned_eval = evaluate_detector_f1(
        checkpoint_path=Path(full_run["best_checkpoint"]),
        iou_threshold=0.5,
        prefer_gpu=prefer_gpu,
    )

    charts = _plot_week8_charts(
        lr_runs=lr_experiments,
        full_run=full_run,
        pretrained_eval=pretrained_eval,
        finetuned_eval=finetuned_eval,
        output_dir=output_dir,
    )

    results = {
        "smoke_test_run": smoke_run,
        "lr_experiments": lr_experiments,
        "selected_best_lr": best_lr,
        "full_training_run": full_run,
        "pretrained_eval": {k: v for k, v in pretrained_eval.items() if k != "per_document"},
        "finetuned_eval": {k: v for k, v in finetuned_eval.items() if k != "per_document"},
        "charts": {k: str(v) for k, v in charts.items()},
    }

    (output_dir / "week8_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_text = _build_week8_report(results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md_text, encoding="utf-8")
    (output_dir / "week8_report.md").write_text(md_text, encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options for Week 8 DBNet fine-tuning."""
    parser = argparse.ArgumentParser(description="Week 8: Fine-tune DBNet (db_resnet50).")
    parser.add_argument("--batch-size", type=int, default=2, help="Training batch size.")
    parser.add_argument("--smoke-epochs", type=int, default=2, help="Initial smoke-test epochs.")
    parser.add_argument("--lr-epochs", type=int, default=3, help="Epochs per LR experiment.")
    parser.add_argument("--epochs", type=int, default=6, help="Full training epochs.")
    parser.add_argument("--cpu", action="store_true", help="Run reduced CPU fallback experiment.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    out = run_week8_pipeline(
        batch_size=args.batch_size,
        smoke_epochs=args.smoke_epochs,
        lr_sweep_epochs=args.lr_epochs,
        full_epochs=args.epochs,
        prefer_gpu=not args.cpu,
    )
    print("\n=== WEEK 8 DBNet FINE-TUNING SUMMARY ===")
    print(f"Selected Best LR     : {out['selected_best_lr']}")
    print(f"Overfitting Analysis : {out['full_training_run']['overfitting_analysis']}")
    print(f"Pretrained F1        : {out['pretrained_eval']['f1']:.4f} (P={out['pretrained_eval']['precision']:.4f}, R={out['pretrained_eval']['recall']:.4f})")
    print(f"Fine-Tuned F1        : {out['finetuned_eval']['f1']:.4f} (P={out['finetuned_eval']['precision']:.4f}, R={out['finetuned_eval']['recall']:.4f})")
    print(f"Best Checkpoint      : {out['full_training_run']['best_checkpoint']}")
    sys.exit(0)
