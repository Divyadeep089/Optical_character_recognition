"""Week 8 unit and integration tests for DBNet (db_resnet50) fine-tuning."""

from pathlib import Path

from src.config import DATASET_DIR
from src.train_detection import (
    DetectionTrainingConfig,
    EpochMetrics,
    detect_overfitting,
    evaluate_detector_f1,
    get_cpu_reduced_config,
    train_dbnet,
)


def test_overfitting_detector_classifications() -> None:
    """Overfitting analyzer must distinguish healthy, mild, and overfitting curves."""
    healthy = [
        EpochMetrics(epoch=1, train_loss=1.20, val_loss=1.25, learning_rate=1e-4),
        EpochMetrics(epoch=2, train_loss=0.95, val_loss=1.02, learning_rate=1e-4),
        EpochMetrics(epoch=3, train_loss=0.80, val_loss=0.90, learning_rate=1e-4),
    ]
    assert detect_overfitting(healthy)["status"] == "no_overfitting"

    overfit = [
        EpochMetrics(epoch=1, train_loss=1.20, val_loss=1.15, learning_rate=1e-3),
        EpochMetrics(epoch=2, train_loss=0.85, val_loss=1.20, learning_rate=1e-3),
        EpochMetrics(epoch=3, train_loss=0.50, val_loss=1.35, learning_rate=1e-3),
    ]
    res = detect_overfitting(overfit)
    assert res["status"] == "overfitting_detected"
    assert res["overfitting_detected"] is True
    assert res["best_epoch"] == 1


def test_cpu_reduced_config_fallback() -> None:
    """CPU fallback helper should scale down input resolution, epochs, and sample counts."""
    base = DetectionTrainingConfig(batch_size=4, epochs=8, prefer_gpu=True)
    cpu_cfg = get_cpu_reduced_config(base)
    assert cpu_cfg.prefer_gpu is False
    assert cpu_cfg.input_size == (512, 512)
    assert cpu_cfg.epochs <= 2
    assert cpu_cfg.max_train_samples == 24


def test_dbnet_1_epoch_training_checkpoint_and_f1_eval(tmp_path: Path) -> None:
    """Run a real 1-epoch mini DBNet fine-tune, save checkpoint, and verify Week 6 F1 eval."""
    cfg = DetectionTrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        batch_size=2,
        learning_rate=1e-4,
        epochs=1,
        max_train_samples=4,
        max_val_samples=2,
        prefer_gpu=True,
    )
    res = train_dbnet(cfg, run_name="unit_test_1ep", save_best_as="unit_best.pt")
    assert len(res["history"]) == 1
    assert res["history"][0]["train_loss"] > 0.0
    assert res["history"][0]["val_loss"] > 0.0

    ckpt_path = Path(res["best_checkpoint"])
    assert ckpt_path.exists() and ckpt_path.stat().st_size > 1_000_000

    # Verify the saved checkpoint loads cleanly into detection_predictor for F1 eval
    eval_res = evaluate_detector_f1(
        checkpoint_path=ckpt_path,
        val_img_dir=DATASET_DIR / "det_train_data" / "val" / "images",
        val_label_path=DATASET_DIR / "det_train_data" / "val" / "labels.json",
        iou_threshold=0.5,
        prefer_gpu=True,
    )
    assert eval_res["documents_evaluated"] == 34
    assert 0.0 <= eval_res["f1"] <= 1.0
