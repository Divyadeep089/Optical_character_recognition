"""Image preprocessing and document normalization module (Week 2)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Literal, Tuple

import cv2
import matplotlib
import numpy as np

from src.logger import get_logger


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logger = get_logger("preprocessing")

BinarizationMethod = Literal["otsu", "adaptive"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration parameters for the Week 2 document preprocessing pipeline."""

    nlm_h: float = 10.0
    nlm_template_window_size: int = 7
    nlm_search_window_size: int = 21
    gaussian_kernel_size: int = 3
    gaussian_sigma: float = 0.0
    binarization_method: BinarizationMethod = "otsu"
    adaptive_block_size: int = 31
    adaptive_c: int = 12
    deskew_max_angle: float = 45.0
    deskew_min_angle_threshold: float = 0.25


@dataclass
class PreprocessingResult:
    """Container holding all intermediate images and metadata from preprocessing."""

    original: np.ndarray
    grayscale: np.ndarray
    denoised: np.ndarray
    gaussian_denoised: np.ndarray
    otsu_binary: np.ndarray
    adaptive_binary: np.ndarray
    thresholded: np.ndarray
    deskewed: np.ndarray
    correction_angle_deg: float
    saved_paths: Dict[str, Path] = field(default_factory=dict)

    def comparison_stages(self) -> Dict[str, np.ndarray]:
        """Return the 5 core comparison stages required for visualization."""
        return {
            "Original Image": self.original,
            "Grayscale Image": self.grayscale,
            "Denoised Image": self.denoised,
            "Thresholded Image": self.thresholded,
            "Deskewed Image": self.deskewed,
        }


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 NumPy array."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image (or pass through grayscale) to single-channel uint8."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def remove_noise_nlm(
    gray: np.ndarray,
    h: float = 10.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """Remove noise using OpenCV Non-Local Means denoising on a grayscale image."""
    gray_2d = to_grayscale(gray)
    return cv2.fastNlMeansDenoising(
        gray_2d,
        None,
        h=float(h),
        templateWindowSize=template_window_size,
        searchWindowSize=search_window_size,
    )


def gaussian_denoise(
    gray: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian smoothing to suppress high-frequency pixel noise."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")
    gray_2d = to_grayscale(gray)
    return cv2.GaussianBlur(gray_2d, (kernel_size, kernel_size), sigmaX=sigma)


def otsu_threshold(gray: np.ndarray) -> np.ndarray:
    """Binarize a grayscale image using global Otsu automatic thresholding."""
    gray_2d = to_grayscale(gray)
    _, binary = cv2.threshold(
        gray_2d,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return binary


def adaptive_gaussian_threshold(
    gray: np.ndarray,
    block_size: int = 31,
    c: int = 12,
) -> np.ndarray:
    """Binarize a grayscale image using local Adaptive Gaussian thresholding."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}")
    gray_2d = to_grayscale(gray)
    return cv2.adaptiveThreshold(
        gray_2d,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block_size,
        C=c,
    )


def binarize_image(
    gray: np.ndarray,
    method: BinarizationMethod = "otsu",
    block_size: int = 31,
    c: int = 12,
) -> np.ndarray:
    """Binarize a grayscale document image with either Otsu or Adaptive Gaussian."""
    if method == "otsu":
        return otsu_threshold(gray)
    if method == "adaptive":
        return adaptive_gaussian_threshold(gray, block_size=block_size, c=c)
    raise ValueError(f"Unsupported binarization method: {method!r}")


def rotate_image(
    image: np.ndarray,
    angle_deg: float,
    expand: bool = True,
    border_value: int | Tuple[int, int, int] = 255,
) -> np.ndarray:
    """Rotate an image counter-clockwise by angle_deg with clean border fill."""
    if abs(angle_deg) < 1e-6:
        return image.copy()

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    if expand:
        cos_val = abs(rot_matrix[0, 0])
        sin_val = abs(rot_matrix[0, 1])
        new_w = int(np.ceil((h * sin_val) + (w * cos_val)))
        new_h = int(np.ceil((h * cos_val) + (w * sin_val)))
        rot_matrix[0, 2] += (new_w / 2.0) - center[0]
        rot_matrix[1, 2] += (new_h / 2.0) - center[1]
        dsize = (new_w, new_h)
    else:
        dsize = (w, h)

    if image.ndim == 3 and isinstance(border_value, int):
        fill: Any = (border_value, border_value, border_value)
    else:
        fill = border_value

    return cv2.warpAffine(
        image,
        rot_matrix,
        dsize,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def _projection_score(binary_fg: np.ndarray, angle_deg: float) -> float:
    """Score horizontal text alignment via row-sum variance at a candidate angle."""
    rotated = rotate_image(binary_fg, angle_deg, expand=True, border_value=0)
    row_sums = rotated.sum(axis=1, dtype=np.float64)
    return float(np.var(row_sums))


def estimate_skew_angle(image: np.ndarray, max_angle: float = 45.0) -> float:
    """Estimate the counter-clockwise correction angle (degrees) to deskew text lines.

    Uses a coarse-to-fine horizontal projection profile variance search over
    [-max_angle, +max_angle]. When text lines are perfectly horizontal, row-wise
    foreground pixel sums achieve maximum variance between text lines and whitespace.
    """
    gray = to_grayscale(image)
    binary = otsu_threshold(gray)
    # Invert so foreground ink pixels = 1 and background = 0
    fg_mask = (255 - binary) // 255

    # Downscale large pages for fast, consistent skew estimation
    max_dim = max(fg_mask.shape[:2])
    if max_dim > 500:
        scale = 500.0 / max_dim
        fg_mask = cv2.resize(
            fg_mask.astype(np.uint8),
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_NEAREST,
        )

    # Slightly dilate horizontally to connect characters into continuous line bands
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    fg_band = cv2.dilate(fg_mask.astype(np.uint8), kernel, iterations=1)

    if int(fg_band.sum()) == 0:
        return 0.0

    # Coarse sweep (1.0 degree step)
    coarse_angles = np.arange(-max_angle, max_angle + 0.5, 1.0)
    best_angle = 0.0
    best_score = -1.0
    for angle in coarse_angles:
        score = _projection_score(fg_band, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    # Fine sweep (0.1 degree step around the coarse optimum)
    fine_angles = np.arange(best_angle - 1.5, best_angle + 1.55, 0.1)
    for angle in fine_angles:
        if abs(angle) > max_angle:
            continue
        score = _projection_score(fg_band, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(float(best_angle), 2)


def deskew_image(
    image: np.ndarray,
    max_angle: float = 45.0,
    min_angle_threshold: float = 0.25,
) -> Tuple[np.ndarray, float]:
    """Detect skew and rotate the image back to horizontal alignment."""
    correction_angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(correction_angle) < min_angle_threshold:
        return image.copy(), 0.0

    border_val: Any = (255, 255, 255) if image.ndim == 3 else 255
    deskewed = rotate_image(
        image,
        angle_deg=correction_angle,
        expand=True,
        border_value=border_val,
    )
    return deskewed, correction_angle


def to_ocr_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure an image is 3-channel RGB uint8 for docTR OCR inference."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    raise ValueError(f"Unsupported image shape for OCR conversion: {image.shape}")


def save_image(image: np.ndarray, output_path: Path) -> Path:
    """Save an RGB or grayscale uint8 image cleanly using OpenCV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3 and image.shape[2] == 3:
        to_write = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        to_write = image
    if not cv2.imwrite(str(output_path), to_write):
        raise IOError(f"Failed to write image to {output_path}")
    return output_path


def save_intermediate_images(
    stages: Dict[str, np.ndarray],
    output_dir: Path,
    prefix: str = "step",
) -> Dict[str, Path]:
    """Persist each named preprocessing stage image to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    for idx, (label, img) in enumerate(stages.items(), start=1):
        slug = label.lower().replace(" ", "_").replace("-", "_")
        path = output_dir / f"{prefix}_{idx:02d}_{slug}.png"
        saved[label] = save_image(img, path)
    return saved


def create_pipeline_comparison_figure(
    stages: Dict[str, np.ndarray],
    output_path: Path,
    title: str = "Week 2 Preprocessing Pipeline Comparison",
) -> Path:
    """Plot side-by-side comparison of Original, Grayscale, Denoised, Thresholded, and Deskewed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(stages.items())
    fig, axes = plt.subplots(1, len(items), figsize=(4.4 * len(items), 6.2))
    if len(items) == 1:
        axes = [axes]

    for ax, (stage_name, img) in zip(axes, items):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(stage_name, fontsize=11, pad=8)
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved preprocessing comparison figure to %s", output_path)
    return output_path


def create_grid_comparison_figure(
    panels: Iterable[Tuple[str, np.ndarray]],
    output_path: Path,
    title: str,
    cols: int = 3,
) -> Path:
    """Save an N-panel image grid comparison for parameter experiments."""
    panel_list = list(panels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = int(np.ceil(len(panel_list) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.6 * rows), squeeze=False)

    for idx, ax in enumerate(axes.flat):
        if idx < len(panel_list):
            label, img = panel_list[idx]
            if img.ndim == 2:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(img)
            ax.set_title(label, fontsize=10, pad=6)
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def preprocess_document(
    image_or_path: str | Path | np.ndarray,
    config: PreprocessingConfig | None = None,
    save_dir: Path | None = None,
    prefix: str = "week2",
) -> PreprocessingResult:
    """Run the full Week 2 preprocessing pipeline and optionally save all intermediates."""
    cfg = config or PreprocessingConfig()
    original = (
        load_image(image_or_path)
        if isinstance(image_or_path, (str, Path))
        else image_or_path.copy()
    )

    grayscale = to_grayscale(original)
    gaussian_img = gaussian_denoise(
        grayscale,
        kernel_size=cfg.gaussian_kernel_size,
        sigma=cfg.gaussian_sigma,
    )
    denoised = remove_noise_nlm(
        gaussian_img,
        h=cfg.nlm_h,
        template_window_size=cfg.nlm_template_window_size,
        search_window_size=cfg.nlm_search_window_size,
    )
    otsu_bin = otsu_threshold(denoised)
    adaptive_bin = adaptive_gaussian_threshold(
        denoised,
        block_size=cfg.adaptive_block_size,
        c=cfg.adaptive_c,
    )
    thresholded = (
        otsu_bin if cfg.binarization_method == "otsu" else adaptive_bin
    )
    deskewed, correction_angle = deskew_image(
        thresholded,
        max_angle=cfg.deskew_max_angle,
        min_angle_threshold=cfg.deskew_min_angle_threshold,
    )

    result = PreprocessingResult(
        original=original,
        grayscale=grayscale,
        denoised=denoised,
        gaussian_denoised=gaussian_img,
        otsu_binary=otsu_bin,
        adaptive_binary=adaptive_bin,
        thresholded=thresholded,
        deskewed=deskewed,
        correction_angle_deg=correction_angle,
    )

    if save_dir is not None:
        all_intermediates = {
            "Original Image": original,
            "Grayscale Image": grayscale,
            "Gaussian Denoised": gaussian_img,
            "NLM Denoised": denoised,
            "Otsu Threshold": otsu_bin,
            "Adaptive Gaussian Threshold": adaptive_bin,
            "Selected Thresholded": thresholded,
            "Deskewed Image": deskewed,
        }
        result.saved_paths = save_intermediate_images(
            all_intermediates,
            output_dir=save_dir,
            prefix=prefix,
        )

    return result
