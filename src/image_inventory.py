"""Image validation and CSV inventory builder for raw dataset images (Week 5)."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from src.config import DATASET_DIR, DATASET_RAW_DIR
from src.dataset_downloader import RAW_METADATA_FILENAME, SUPPORTED_IMAGE_EXTS
from src.logger import get_logger


logger = get_logger("image_inventory")

INVENTORY_COLUMNS = [
    "image_filename",
    "source_dataset",
    "source_reference",
    "license",
    "width",
    "height",
    "file_size_bytes",
    "image_format",
    "sha256",
]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a raw image without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_image_inventory(
    raw_dir: Path = DATASET_RAW_DIR,
    metadata_path: Path = DATASET_DIR / RAW_METADATA_FILENAME,
    inventory_csv_path: Path = DATASET_DIR / "image_inventory.csv",
) -> Dict[str, Any]:
    """Inspect all raw images, validate readability, and write dataset/image_inventory.csv."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    meta_lookup: Dict[str, Dict[str, Any]] = {}
    if metadata_path.exists():
        meta_lookup = json.loads(metadata_path.read_text(encoding="utf-8"))

    rows: List[Dict[str, Any]] = []
    invalid_images: List[Dict[str, str]] = []
    seen_hashes: Dict[str, str] = {}
    duplicate_files: List[Dict[str, str]] = []

    raw_files = sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )

    for img_path in raw_files:
        try:
            with Image.open(img_path) as im:
                im.load()
                width, height = im.size
                img_format = str(im.format or img_path.suffix.lstrip(".").upper())
        except Exception as exc:
            logger.error("Corrupted or unreadable image %s: %s", img_path.name, exc)
            invalid_images.append({"image_filename": img_path.name, "error": str(exc)})
            continue

        file_size = img_path.stat().st_size
        digest = _sha256_file(img_path)
        if digest in seen_hashes:
            duplicate_files.append(
                {"image_filename": img_path.name, "duplicate_of": seen_hashes[digest]}
            )
        else:
            seen_hashes[digest] = img_path.name

        meta = meta_lookup.get(img_path.name, {})
        rows.append(
            {
                "image_filename": img_path.name,
                "source_dataset": meta.get("source_dataset", "unknown"),
                "source_reference": meta.get("source_reference", "local"),
                "license": meta.get("license", "unspecified"),
                "width": width,
                "height": height,
                "file_size_bytes": file_size,
                "image_format": img_format,
                "sha256": digest,
            }
        )

    inventory_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with inventory_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INVENTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        "Wrote inventory CSV (%d valid, %d invalid, %d duplicates) -> %s",
        len(rows),
        len(invalid_images),
        len(duplicate_files),
        inventory_csv_path,
    )
    return {
        "inventory_csv": str(inventory_csv_path),
        "total_files_scanned": len(raw_files),
        "valid_images": len(rows),
        "invalid_images": invalid_images,
        "duplicate_files": duplicate_files,
        "rows": rows,
    }
