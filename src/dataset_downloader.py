"""Public printed-document dataset downloader (FUNSD + MIT Invoices) for Week 5."""

import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List
import zipfile

from huggingface_hub import hf_hub_download
from PIL import Image
import pyarrow.parquet as pq
import requests

from src.config import DATASET_DIR, DATASET_RAW_DIR, ensure_project_directories
from src.logger import get_logger


logger = get_logger("dataset_downloader")

FUNSD_ZIP_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
FUNSD_LICENSE = "Non-commercial research / educational use (FUNSD, ICDAR 2019)"

INVOICES_HF_REPO = "katanaml-org/invoices-donut-data-v1"
INVOICES_PARQUET_FILE = "data/test-00000-of-00001-56af6bd5ff7eb34d.parquet"
INVOICES_LICENSE = "MIT"

DATASET_WORKING_DIR = DATASET_DIR / "working"
RAW_METADATA_FILENAME = "raw_sources_metadata.json"
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for in-memory image bytes."""
    return hashlib.sha256(data).hexdigest()


def _detect_extension_from_bytes(image_bytes: bytes) -> str:
    """Detect canonical file extension from image header bytes without re-encoding."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        fmt = (img.format or "PNG").upper()
    if fmt == "JPEG":
        return ".jpg"
    return f".{fmt.lower()}"


def _download_funsd_archive(cache_dir: Path) -> Path:
    """Download FUNSD dataset.zip into a cache directory if not already cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "funsd_dataset.zip"
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
        logger.info("Using cached FUNSD archive: %s", zip_path)
        return zip_path

    logger.info("Downloading FUNSD archive from %s ...", FUNSD_ZIP_URL)
    response = requests.get(FUNSD_ZIP_URL, stream=True, timeout=60)
    response.raise_for_status()

    tmp_path = zip_path.with_suffix(".zip.part")
    with tmp_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp_path.replace(zip_path)
    logger.info("Downloaded FUNSD archive (%d bytes)", zip_path.stat().st_size)
    return zip_path


def _extract_funsd_images(
    zip_path: Path,
    raw_dir: Path,
    limit: int,
    seen_hashes: set[str],
    records: Dict[str, Dict[str, Any]],
) -> int:
    """Extract up to `limit` original FUNSD form PNGs into raw_dir unchanged."""
    added = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(
            m
            for m in zf.namelist()
            if m.lower().endswith(".png")
            and "/images/" in m.lower()
            and not m.startswith("__MACOSX/")
            and not Path(m).name.startswith("._")
        )
        for member in members:
            if added >= limit:
                break
            raw_bytes = zf.read(member)
            digest = _sha256_bytes(raw_bytes)
            if digest in seen_hashes:
                continue

            # Validate decodability before saving
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.verify()

            out_name = f"funsd_{added + 1:04d}.png"
            out_path = raw_dir / out_name
            while out_path.exists():
                added += 1
                out_name = f"funsd_{added + 1:04d}.png"
                out_path = raw_dir / out_name
            out_path.write_bytes(raw_bytes)

            seen_hashes.add(digest)
            records[out_name] = {
                "image_filename": out_name,
                "source_dataset": "FUNSD",
                "source_reference": f"{FUNSD_ZIP_URL}#{member}",
                "license": FUNSD_LICENSE,
                "sha256": digest,
            }
            added += 1
    return added


def _extract_invoice_images(
    raw_dir: Path,
    limit: int,
    seen_hashes: set[str],
    records: Dict[str, Dict[str, Any]],
) -> int:
    """Download MIT-licensed printed invoices from HuggingFace and save exact image bytes."""
    parquet_path = hf_hub_download(
        repo_id=INVOICES_HF_REPO,
        filename=INVOICES_PARQUET_FILE,
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path, columns=["image"])
    rows = table.to_pylist()

    added = 0
    for idx, row in enumerate(rows):
        if added >= limit:
            break
        img_dict = row.get("image") or {}
        raw_bytes = img_dict.get("bytes")
        if not raw_bytes:
            continue

        digest = _sha256_bytes(raw_bytes)
        ext = _detect_extension_from_bytes(raw_bytes)
        out_name = f"invoice_{idx + 1:04d}{ext}"
        out_path = raw_dir / out_name

        # Backfill provenance if file already exists from an earlier interrupted run
        if digest in seen_hashes:
            if out_path.exists() and out_name not in records:
                records[out_name] = {
                    "image_filename": out_name,
                    "source_dataset": "katanaml-org/invoices-donut-data-v1",
                    "source_reference": f"https://huggingface.co/datasets/{INVOICES_HF_REPO}/blob/main/{INVOICES_PARQUET_FILE}#row={idx}",
                    "license": INVOICES_LICENSE,
                    "sha256": digest,
                }
            continue

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()

        if not out_path.exists():
            out_path.write_bytes(raw_bytes)

        seen_hashes.add(digest)
        records[out_name] = {
            "image_filename": out_name,
            "source_dataset": "katanaml-org/invoices-donut-data-v1",
            "source_reference": f"https://huggingface.co/datasets/{INVOICES_HF_REPO}/blob/main/{INVOICES_PARQUET_FILE}#row={idx}",
            "license": INVOICES_LICENSE,
            "sha256": digest,
        }
        added += 1
    return added


def sync_working_directory(
    raw_dir: Path = DATASET_RAW_DIR,
    working_dir: Path = DATASET_WORKING_DIR,
) -> int:
    """Copy original raw images to dataset/working/ without modifying raw_dir."""
    working_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(raw_dir.iterdir()):
        if not src.is_file() or src.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        dst = working_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
            copied += 1
    return copied


def download_printed_document_dataset(
    raw_dir: Path = DATASET_RAW_DIR,
    working_dir: Path = DATASET_WORKING_DIR,
    metadata_path: Path = DATASET_DIR / RAW_METADATA_FILENAME,
    cache_dir: Path = DATASET_DIR / ".download_cache",
    target_count: int = 200,
    invoice_quota: int = 26,
) -> Dict[str, Any]:
    """Download 150-300 real printed-document images (Invoices + FUNSD forms) into dataset/raw/.

    Never overwrites existing originals in dataset/raw/, records full source/license
    provenance in raw_sources_metadata.json, and stages working copies in dataset/working/.
    """
    ensure_project_directories()
    raw_dir.mkdir(parents=True, exist_ok=True)
    working_dir.mkdir(parents=True, exist_ok=True)

    existing_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    existing_meta: Dict[str, Dict[str, Any]] = {}
    if metadata_path.exists():
        existing_meta = json.loads(metadata_path.read_text(encoding="utf-8"))

    if len(existing_files) >= target_count and len(existing_meta) >= target_count:
        copied = sync_working_directory(raw_dir=raw_dir, working_dir=working_dir)
        logger.info(
            "Resumed existing raw collection (%d images in %s); synced %d working copies.",
            len(existing_files),
            raw_dir,
            copied,
        )
        return {
            "downloaded_now": 0,
            "total_raw_images": len(existing_files),
            "working_copies_synced": copied,
            "metadata_path": str(metadata_path),
            "sources": sorted({v["source_dataset"] for v in existing_meta.values()}),
        }

    seen_hashes: set[str] = {
        _sha256_bytes(p.read_bytes()) for p in existing_files
    }
    records: Dict[str, Dict[str, Any]] = dict(existing_meta)

    needed_total = max(0, target_count - len(existing_files))
    invoices_added = 0
    funsd_added = 0

    if needed_total > 0:
        inv_target = min(invoice_quota, needed_total)
        if inv_target > 0:
            invoices_added = _extract_invoice_images(
                raw_dir=raw_dir,
                limit=inv_target,
                seen_hashes=seen_hashes,
                records=records,
            )
            logger.info("Extracted %d MIT invoice images.", invoices_added)

        remaining = max(0, target_count - (len(existing_files) + invoices_added))
        if remaining > 0:
            zip_path = _download_funsd_archive(cache_dir=cache_dir)
            funsd_added = _extract_funsd_images(
                zip_path=zip_path,
                raw_dir=raw_dir,
                limit=remaining,
                seen_hashes=seen_hashes,
                records=records,
            )
            logger.info("Extracted %d FUNSD form images.", funsd_added)

    metadata_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    copied = sync_working_directory(raw_dir=raw_dir, working_dir=working_dir)

    final_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    return {
        "downloaded_now": invoices_added + funsd_added,
        "invoices_added": invoices_added,
        "funsd_added": funsd_added,
        "total_raw_images": len(final_files),
        "working_copies_synced": copied,
        "metadata_path": str(metadata_path),
        "sources": sorted({v["source_dataset"] for v in records.values()}),
    }
