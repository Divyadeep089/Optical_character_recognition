"""Week 9 unit and integration tests for CRNN validation, fine-tuning, resume, and evaluation."""

from pathlib import Path

from src.architecture_comparison import export_recognition_comparison_csv
from src.config import DATASET_DIR
from src.recognition_evaluator import (
    evaluate_recognizer_on_dataset,
    inspect_common_recognition_errors,
    load_recognition_predictor_for_eval,
)
from src.recognition_trainer import (
    CRNNTrainingConfig,
    train_crnn_model,
    validate_recognition_dataset,
)
from src.week9_report import generate_week9_charts


def test_recognition_dataset_validation() -> None:
    """Week 7 recognition dataset should pass validation with full vocabulary coverage."""
    rep = validate_recognition_dataset(
        train_img_dir=DATASET_DIR / "reco_train_data" / "train" / "images",
        train_label_path=DATASET_DIR / "reco_train_data" / "train" / "labels.json",
        val_img_dir=DATASET_DIR / "reco_train_data" / "val" / "images",
        val_label_path=DATASET_DIR / "reco_train_data" / "val" / "labels.json",
    )
    assert rep["dataset_valid"] is True
    assert rep["train"]["valid_pairs"] >= 20000
    assert rep["val"]["valid_pairs"] >= 5000


def test_common_error_inspection_buckets() -> None:
    """Error inspector must classify 0/O, 1/l/I, missing, extra, and other mismatches."""
    records = [
        {"crop_name": "a.png", "ground_truth": "2026", "predicted_text": "2O26", "confidence": 0.8},
        {"crop_name": "b.png", "ground_truth": "123", "predicted_text": "l23", "confidence": 0.8},
        {"crop_name": "c.png", "ground_truth": "DOCUMENT", "predicted_text": "DOCUMNT", "confidence": 0.7},
        {"crop_name": "d.png", "ground_truth": "TEST", "predicted_text": "TEEST", "confidence": 0.7},
        {"crop_name": "e.png", "ground_truth": "CAT", "predicted_text": "DOG", "confidence": 0.6},
    ]
    res = inspect_common_recognition_errors(records)
    assert res["total_incorrect_words"] == 5
    assert res["category_counts"]["zero_vs_O_confusion"] == 1
    assert res["category_counts"]["one_l_I_confusion"] == 1
    assert res["category_counts"]["missing_characters"] == 1
    assert res["category_counts"]["extra_characters"] == 1
    assert res["category_counts"]["other_incorrect_words"] == 1


def test_crnn_mini_training_resume_eval_and_outputs(tmp_path: Path) -> None:
    """CRNN training should save checkpoints, resume from epoch 1 to 2, and generate reports."""
    ckpt_dir = tmp_path / "ckpts"
    cfg1 = CRNNTrainingConfig(
        checkpoint_dir=ckpt_dir,
        batch_size=16,
        learning_rate=1e-4,
        epochs=1,
        max_train_samples=32,
        max_val_samples=16,
        time_budget_seconds=120.0,
        prefer_gpu=True,
    )
    res1 = train_crnn_model(cfg1, run_name="unit_crnn")
    assert res1["completed_epochs"] == 1
    assert Path(res1["latest_checkpoint"]).exists()
    assert Path(res1["best_checkpoint"]).exists()

    # Resume for epoch 2
    cfg2 = CRNNTrainingConfig(
        checkpoint_dir=ckpt_dir,
        batch_size=16,
        learning_rate=1e-4,
        epochs=2,
        max_train_samples=32,
        max_val_samples=16,
        time_budget_seconds=120.0,
        resume=True,
        prefer_gpu=True,
    )
    res2 = train_crnn_model(cfg2, run_name="unit_crnn")
    assert res2["completed_epochs"] == 2
    assert len(res2["history"]) == 2
    assert (ckpt_dir / "epoch_01_unit_crnn.pt").exists()
    assert (ckpt_dir / "epoch_02_unit_crnn.pt").exists()

    pred, meta = load_recognition_predictor_for_eval(
        arch="crnn_vgg16_bn",
        checkpoint_path=Path(res2["best_checkpoint"]),
        batch_size=16,
        prefer_gpu=True,
    )
    ev = evaluate_recognizer_on_dataset(
        predictor=pred,
        model_name="unit_finetuned",
        model_meta=meta,
        max_samples=16,
    )
    assert ev["samples_evaluated"] == 16
    assert 0.0 <= ev["cer"] <= 1.0

    rows = [{"dataset": "week7_val_5040", **ev}]
    csv_path = export_recognition_comparison_csv(rows, tmp_path / "comp.csv")
    charts = generate_week9_charts(res2, rows, tmp_path)
    assert csv_path.exists()
    assert charts["training_loss"].exists()
    assert charts["cer_comparison"].exists()
    assert charts["wer_comparison"].exists()
