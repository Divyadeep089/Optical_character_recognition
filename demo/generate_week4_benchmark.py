"""Generate the 30-word printed benchmark and font/blur test crops for Week 4."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import GROUND_TRUTH_DIR, WORD_CROPS_DIR, ensure_project_directories
from src.logger import get_logger


logger = get_logger("week4_benchmark_gen")

# 30 diverse benchmark entries covering normal printed words, acronyms, numbers,
# punctuation, mixed case, plus small and slightly blurred realistic scan cases.
BENCHMARK_30_SPECS: List[Tuple[str, int, float]] = [
    ("NORTHSTAR", 22, 0.0),
    ("RECOGNITION", 20, 0.0),
    ("PyTorch", 20, 0.0),
    ("DBNet", 20, 0.0),
    ("CRNN-VGG16", 18, 0.0),
    ("DOC-2026-001", 18, 0.0),
    ("$148,920", 18, 0.0),
    ("99.38%", 18, 0.0),
    ("algorithm", 18, 0.0),
    ("Binarization", 18, 0.0),
    ("deskewing", 16, 0.0),
    ("threshold", 16, 0.0),
    ("confidence", 16, 0.0),
    ("bounding", 16, 0.0),
    ("histogram", 16, 0.0),
    ("convolution", 14, 0.0),
    ("recurrent", 14, 0.0),
    ("sequence", 14, 0.0),
    ("alignment", 14, 0.0),
    ("evaluation", 14, 0.0),
    ("January", 14, 0.6),
    ("12/31/2026", 14, 0.6),
    ("CPU/GPU", 14, 0.7),
    ("ResNet-50", 13, 0.7),
    ("gradient", 12, 0.8),
    ("matrix", 11, 0.9),
    ("accuracy", 11, 1.0),
    ("printed", 10, 1.0),
    ("document", 9, 1.2),
    ("microprint", 8, 1.3),
]

STRESS_WORDS: List[str] = [
    "DOCUMENT",
    "Recognition",
    "DBNet-50",
    "2026",
    "accuracy",
    "invoice",
    "$450.75",
    "PyTorch",
    "pipeline",
    "threshold",
]


def _load_ttf_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean sans-serif TrueType font on Windows or fall back to Pillow default."""
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size_px)
    return ImageFont.load_default()


def render_word_crop(
    text: str,
    font_size: int = 18,
    blur_sigma: float = 0.0,
    padding: int = 8,
) -> np.ndarray:
    """Render a crisp (or optionally blurred) single-word RGB image."""
    font = _load_ttf_font(font_size)
    dummy = Image.new("RGB", (10, 10), (255, 255, 255))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = max(8, bbox[2] - bbox[0])
    text_h = max(8, bbox[3] - bbox[1])

    canvas_w = text_w + 2 * padding
    canvas_h = text_h + 2 * padding
    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((padding - bbox[0], padding - bbox[1]), text, fill=(15, 15, 15), font=font)

    arr = np.array(img, dtype=np.uint8)
    if blur_sigma > 0.0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return arr


def ensure_30_word_benchmark(
    crops_dir: Path = WORD_CROPS_DIR / "benchmark_30",
    gt_path: Path = GROUND_TRUTH_DIR / "week4_30word_gt.json",
) -> List[Dict[str, Any]]:
    """Create the 30-word image benchmark and ground-truth JSON manifest."""
    ensure_project_directories()
    crops_dir.mkdir(parents=True, exist_ok=True)
    gt_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    for idx, (text, font_size, blur_sigma) in enumerate(BENCHMARK_30_SPECS):
        img_rgb = render_word_crop(text, font_size=font_size, blur_sigma=blur_sigma)
        img_path = crops_dir / f"bench_{idx:02d}.png"
        cv2.imwrite(str(img_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        manifest.append(
            {
                "crop_idx": idx,
                "ground_truth": text,
                "font_size_px": font_size,
                "blur_sigma": blur_sigma,
                "image_path": str(img_path),
            }
        )

    gt_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Created 30-word benchmark in %s and %s", crops_dir, gt_path)
    return manifest


if __name__ == "__main__":
    items = ensure_30_word_benchmark()
    print(f"Generated {len(items)} benchmark word crops.")
