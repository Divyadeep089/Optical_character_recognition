"""Week 2 unit and integration tests for src/preprocessing.py."""

from pathlib import Path

import numpy as np
import pytest

from demo.generate_sample_docs import ensure_sample_documents
from src.ocr_baseline import load_ocr_model
from src.preprocessing import (
    PreprocessingConfig,
    adaptive_gaussian_threshold,
    binarize_image,
    create_pipeline_comparison_figure,
    deskew_image,
    estimate_skew_angle,
    gaussian_denoise,
    load_image,
    otsu_threshold,
    preprocess_document,
    remove_noise_nlm,
    rotate_image,
    to_grayscale,
    to_ocr_rgb,
)
from week2_preprocessing_experiments import create_degraded_scan, evaluate_ocr_on_image


@pytest.fixture(scope="module")
def sample_clean_image(tmp_path_factory: Path) -> np.ndarray:
    """Load a crisp sample printed document image once per test module."""
    tmp_dir = tmp_path_factory.mktemp("week2_samples")
    samples = ensure_sample_documents(tmp_dir)
    return load_image(samples["png"])


def test_load_and_grayscale(tmp_path: Path, sample_clean_image: np.ndarray) -> None:
    """Image loader should decode RGB arrays and grayscale should return 2D uint8."""
    assert sample_clean_image.ndim == 3 and sample_clean_image.shape[2] == 3
    gray = to_grayscale(sample_clean_image)
    assert gray.ndim == 2
    assert gray.dtype == np.uint8

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


@pytest.mark.parametrize("h_val", [5, 10, 20])
def test_nlm_denoising_strengths(sample_clean_image: np.ndarray, h_val: int) -> None:
    """NLM denoising should accept h=5, 10, 20 and reduce noise variance."""
    gray = to_grayscale(sample_clean_image)
    rng = np.random.default_rng(7)
    noisy = np.clip(gray.astype(np.float32) + rng.normal(0, 15, gray.shape), 0, 255).astype(np.uint8)
    denoised = remove_noise_nlm(noisy, h=h_val)
    assert denoised.shape == gray.shape
    assert denoised.dtype == np.uint8

    # Mean absolute error vs clean should be lower after denoising
    mae_noisy = float(np.mean(np.abs(noisy.astype(np.float32) - gray.astype(np.float32))))
    mae_denoised = float(np.mean(np.abs(denoised.astype(np.float32) - gray.astype(np.float32))))
    assert mae_denoised < mae_noisy


def test_gaussian_and_thresholding_methods(sample_clean_image: np.ndarray) -> None:
    """Gaussian denoise, Otsu, and Adaptive Gaussian thresholding should produce binary outputs."""
    gray = to_grayscale(sample_clean_image)
    blurred = gaussian_denoise(gray, kernel_size=3)
    assert blurred.shape == gray.shape

    otsu_bin = otsu_threshold(blurred)
    adaptive_bin = adaptive_gaussian_threshold(blurred, block_size=31, c=12)
    assert set(np.unique(otsu_bin)).issubset({0, 255})
    assert set(np.unique(adaptive_bin)).issubset({0, 255})

    assert np.array_equal(binarize_image(blurred, method="otsu"), otsu_bin)
    assert np.array_equal(binarize_image(blurred, method="adaptive"), adaptive_bin)

    with pytest.raises(ValueError):
        gaussian_denoise(gray, kernel_size=4)
    with pytest.raises(ValueError):
        adaptive_gaussian_threshold(gray, block_size=10)


@pytest.mark.parametrize("rot_deg", [5.0, 15.0, 30.0])
def test_rotation_and_deskew_accuracy(sample_clean_image: np.ndarray, rot_deg: float) -> None:
    """Deskewing should accurately recover rotations of 5, 15, and 30 degrees."""
    rotated = rotate_image(sample_clean_image, angle_deg=rot_deg, expand=True, border_value=255)
    est_corr = estimate_skew_angle(rotated)
    # Correction angle should closely cancel applied positive rotation
    assert abs(rot_deg + est_corr) <= 1.2, f"Expected ~{-rot_deg}, got {est_corr}"

    deskewed, applied = deskew_image(rotated)
    assert abs(rot_deg + applied) <= 1.2
    assert deskewed.ndim == 3


def test_full_pipeline_intermediates_and_ocr_integration(
    tmp_path: Path,
    sample_clean_image: np.ndarray,
) -> None:
    """Full pipeline should save all intermediates, comparison chart, and integrate with docTR."""
    degraded = create_degraded_scan(sample_clean_image, rotation_deg=5.0, noise_sigma=16.0, seed=11)
    intermediates_dir = tmp_path / "intermediates"
    res = preprocess_document(
        degraded,
        config=PreprocessingConfig(nlm_h=10.0, binarization_method="adaptive"),
        save_dir=intermediates_dir,
        prefix="test",
    )

    assert len(res.saved_paths) == 8
    for saved_file in res.saved_paths.values():
        assert saved_file.exists() and saved_file.stat().st_size > 0

    comp_fig = create_pipeline_comparison_figure(
        res.comparison_stages(),
        tmp_path / "pipeline_comparison.png",
    )
    assert comp_fig.exists() and comp_fig.stat().st_size > 0

    # Verify docTR integration on preprocessed output
    predictor, _ = load_ocr_model(
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        pretrained=True,
        prefer_gpu=True,
    )
    rgb_deskewed = to_ocr_rgb(res.deskewed)
    assert rgb_deskewed.ndim == 3 and rgb_deskewed.shape[2] == 3
    ocr_metrics = evaluate_ocr_on_image(predictor, rgb_deskewed)
    assert ocr_metrics["word_count"] >= 40
    assert ocr_metrics["mean_confidence"] > 0.70
