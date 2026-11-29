import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from src.architecture_comparison import (
    evaluate_alternative_architecture,
    export_recognition_comparison_csv,
)
from src.config import (
    DATASET_DIR,
    GROUND_TRUTH_DIR,
    OUTPUT_DIR,
    RECOGNITION_CHECKPOINTS_DIR,
    ensure_project_directories,
)
from src.logger import get_logger
from src.recognition_evaluator import (
    evaluate_on_week4_benchmark,
    evaluate_recognizer_on_dataset,
    load_recognition_predictor_for_eval,
)
from src.recognition_trainer import (
    CRNNTrainingConfig,
    check_gpu_environment,
    train_crnn_model,
    validate_recognition_dataset,
)
from src.week9_report import generate_week9_charts, write_week9_text_report


logger = get_logger("week9_recognition_training")


def run_week9_pipeline(
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    time_budget_seconds: float = 420.0,
    resume: bool = False,
    skip_alternative_arch: bool = False,
    prefer_gpu: bool = True,
    output_dir: Path = OUTPUT_DIR / "week9",
) -> Dict[str, Any]:
    
    pipeline_t0 = time.monotonic()
    ensure_project_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    device_info = check_gpu_environment(prefer_gpu=prefer_gpu)
    print(f"Compute Device: {device_info.device_name} ({device_info.device_type})")
    dataset_val = validate_recognition_dataset(
        train_img_dir=DATASET_DIR / "reco_train_data" / "train" / "images",
        train_label_path=DATASET_DIR / "reco_train_data" / "train" / "labels.json",
        val_img_dir=DATASET_DIR / "reco_train_data" / "val" / "images",
        val_label_path=DATASET_DIR / "reco_train_data" / "val" / "labels.json",
    )
    if not dataset_val["dataset_valid"]:
        raise RuntimeError(f"Recognition dataset validation failed: {dataset_val}")
    sanity_cfg = CRNNTrainingConfig(
        checkpoint_dir=RECOGNITION_CHECKPOINTS_DIR / "sanity",
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=1,
        max_train_samples=64,
        max_val_samples=32,
        time_budget_seconds=60.0,
        prefer_gpu=prefer_gpu,
    )
    sanity_summary = train_crnn_model(sanity_cfg, run_name="sanity_crnn")
    train_cfg = CRNNTrainingConfig(
        checkpoint_dir=RECOGNITION_CHECKPOINTS_DIR,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=epochs,
        time_budget_seconds=time_budget_seconds,
        resume=resume,
        prefer_gpu=prefer_gpu,
    )
    train_summary = train_crnn_model(train_cfg, run_name="crnn_vgg16_bn")

    best_ckpt_path = (
        Path(train_summary["best_checkpoint"])
        if train_summary.get("best_checkpoint")
        else None
    )
    if best_ckpt_path is None or not best_ckpt_path.exists():
        raise RuntimeError("No fine-tuned checkpoint was produced within the time budget.")
    pre_pred, pre_meta = load_recognition_predictor_for_eval(
        arch="crnn_vgg16_bn",
        checkpoint_path=None,
        batch_size=64,
        prefer_gpu=prefer_gpu,
    )
    pre_val_eval = evaluate_recognizer_on_dataset(
        predictor=pre_pred,
        model_name="pretrained_crnn_vgg16_bn",
        model_meta=pre_meta,
    )
    pre_w4_eval = evaluate_on_week4_benchmark(
        predictor=pre_pred,
        model_name="pretrained_crnn_vgg16_bn",
        model_meta=pre_meta,
    )

    ft_pred, ft_meta = load_recognition_predictor_for_eval(
        arch="crnn_vgg16_bn",
        checkpoint_path=best_ckpt_path,
        batch_size=64,
        prefer_gpu=prefer_gpu,
    )
    ft_val_eval = evaluate_recognizer_on_dataset(
        predictor=ft_pred,
        model_name="finetuned_crnn_vgg16_bn",
        model_meta=ft_meta,
    )
    ft_w4_eval = evaluate_on_week4_benchmark(
        predictor=ft_pred,
        model_name="finetuned_crnn_vgg16_bn",
        model_meta=ft_meta,
    )

    alt_result = None
    elapsed_so_far = time.monotonic() - pipeline_t0
    if not skip_alternative_arch and elapsed_so_far < 480.0:
        alt_result = evaluate_alternative_architecture(
            candidates=("vitstr_small", "parseq"),
            prefer_gpu=prefer_gpu,
        )
    comparison_rows: List[Dict[str, Any]] = [
        {"dataset": "week7_val_5040", **pre_val_eval},
        {"dataset": "week7_val_5040", **ft_val_eval},
    ]
    if alt_result is not None:
        comparison_rows.append({"dataset": "week7_val_5040", **alt_result["val_eval"]})

    if pre_w4_eval and ft_w4_eval:
        comparison_rows.append({"dataset": "week4_30word", **pre_w4_eval})
        comparison_rows.append({"dataset": "week4_30word", **ft_w4_eval})
        if alt_result and alt_result.get("week4_eval"):
            comparison_rows.append({"dataset": "week4_30word", **alt_result["week4_eval"]})

    csv_path = export_recognition_comparison_csv(
        comparison_rows,
        csv_path=output_dir / "recognition_comparison.csv",
    )
    charts = generate_week9_charts(
        train_summary=train_summary,
        comparison_rows=comparison_rows,
        output_dir=output_dir,
    )
    report_path = write_week9_text_report(
        dataset_validation=dataset_val,
        sanity_summary=sanity_summary,
        train_summary=train_summary,
        pretrained_val=pre_val_eval,
        finetuned_val=ft_val_eval,
        pretrained_w4=pre_w4_eval,
        finetuned_w4=ft_w4_eval,
        alt_result=alt_result,
        report_path=output_dir / "week9_report.txt",
    )

    summary_payload = {
        "total_pipeline_seconds": round(time.monotonic() - pipeline_t0, 2),
        "dataset_validation": dataset_val,
        "sanity_run": sanity_summary,
        "training_summary": train_summary,
        "pretrained_val_eval": pre_val_eval,
        "finetuned_val_eval": ft_val_eval,
        "pretrained_week4_eval": pre_w4_eval,
        "finetuned_week4_eval": ft_w4_eval,
        "alternative_architecture": alt_result,
        "artifacts": {
            "csv": str(csv_path),
            "report_txt": str(report_path),
            **{k: str(v) for k, v in charts.items()},
        },
    }
    (output_dir / "week9_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Week 9: Fine-tune pretrained crnn_vgg16_bn within 10-minute budget."
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of fine-tuning epochs (1-2 recommended).")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (default: 1e-4).")
    parser.add_argument("--time-budget", type=float, default=420.0, help="Training time budget in seconds.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_crnn_vgg16_bn.pt.")
    parser.add_argument("--skip-alt", action="store_true", help="Skip alternative architecture evaluation.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    res = run_week9_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        time_budget_seconds=args.time_budget,
        resume=args.resume,
        skip_alternative_arch=args.skip_alt,
        prefer_gpu=not args.cpu,
    )
    tr = res["training_summary"]
    pv = res["pretrained_val_eval"]
    fv = res["finetuned_val_eval"]
    print("\n=== WEEK 9 CRNN FINE-TUNING SUMMARY ===")
    print(f"Architecture          : {tr['arch']}")
    print(f"GPU / Device          : {tr['device']} ({tr['device_type']})")
    print(f"Samples (train / val) : {tr['train_samples']} / {tr['val_samples']}")
    print(f"Completed Epochs      : {tr['completed_epochs']} / {tr['requested_epochs']}")
    print(f"Initial Val Loss      : {tr['initial_val_loss']} | Best Val Loss: {tr['best_val_loss']}")
    print(f"Pretrained Val        : CER={pv['cer']:.4f}, WER={pv['wer']:.4f}, Acc={pv['recognition_accuracy']:.4f}, ms/crop={pv['avg_inference_ms_per_crop']}")
    print(f"Fine-Tuned Val        : CER={fv['cer']:.4f}, WER={fv['wer']:.4f}, Acc={fv['recognition_accuracy']:.4f}, ms/crop={fv['avg_inference_ms_per_crop']}")
    print(f"Best Checkpoint       : {tr['best_checkpoint']}")
    print(f"Total Runtime (s)     : {res['total_pipeline_seconds']}")
    sys.exit(0)
