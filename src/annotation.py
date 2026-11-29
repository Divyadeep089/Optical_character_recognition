"""Annotation management module for manual correction and ground-truth export (Week 5)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

from src.config import GROUND_TRUTH_DIR
from src.logger import get_logger
from src.preprocessing import load_image


logger = get_logger("annotation")

VALID_ANNOTATION_STATUSES = {"pseudo_label", "in_review", "corrected", "verified"}


def _validate_norm_bbox(bbox_norm: Sequence[float]) -> List[float]:
    """Validate and round a [x_min, y_min, x_max, y_max] normalized bounding box."""
    if len(bbox_norm) != 4:
        raise ValueError(f"Expected 4 coordinates [x_min, y_min, x_max, y_max], got {bbox_norm}")
    x1, y1, x2, y2 = (float(v) for v in bbox_norm)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            f"Normalized bbox must satisfy 0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1, got {bbox_norm}"
        )
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _norm_to_px(bbox_norm: Sequence[float], width: int, height: int) -> List[int]:
    """Convert normalized [x_min, y_min, x_max, y_max] to pixel [x1, y1, x2, y2]."""
    return [
        int(round(bbox_norm[0] * width)),
        int(round(bbox_norm[1] * height)),
        int(round(bbox_norm[2] * width)),
        int(round(bbox_norm[3] * height)),
    ]


def _px_to_norm(bbox_px: Sequence[int], width: int, height: int) -> List[float]:
    """Convert pixel [x1, y1, x2, y2] to normalized [x_min, y_min, x_max, y_max]."""
    if len(bbox_px) != 4:
        raise ValueError(f"Expected 4 pixel coordinates [x1, y1, x2, y2], got {bbox_px}")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions ({width}x{height})")
    x1, y1, x2, y2 = (int(v) for v in bbox_px)
    return _validate_norm_bbox([x1 / width, y1 / height, x2 / width, y2 / height])


class AnnotationManager:
    """Manage preliminary pseudo-labels, manual corrections, and docTR ground-truth export."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self.data = data
        self.data.setdefault("metadata", {})
        self.data.setdefault("images", {})

    @classmethod
    def from_json(cls, json_path: str | Path) -> "AnnotationManager":
        """Load pseudo-labels or an existing annotations workspace from JSON."""
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Annotation JSON file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload)

    def save(self, json_path: str | Path) -> Path:
        """Persist current annotation state back to JSON."""
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data["metadata"]["summary"] = self.get_summary()
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved annotations workspace to %s", path)
        return path

    def list_images(self, status: Optional[str] = None) -> List[str]:
        """List image names, optionally filtered by annotation_status."""
        images = self.data.get("images", {})
        if status is None:
            return sorted(images.keys())
        return sorted(
            name for name, info in images.items() if info.get("annotation_status") == status
        )

    def get_image_annotation(self, image_name: str) -> Dict[str, Any]:
        """Retrieve annotation dictionary for a single image."""
        images = self.data.get("images", {})
        if image_name not in images:
            raise KeyError(f"Image '{image_name}' not found in annotations.")
        return images[image_name]

    def _find_word(self, image_name: str, word_id: int) -> Dict[str, Any]:
        """Locate a word entry by word_id inside an image record."""
        img_entry = self.get_image_annotation(image_name)
        for word in img_entry.get("words", []):
            if word.get("word_id") == word_id:
                return word
        raise KeyError(f"word_id={word_id} not found in '{image_name}'.")

    def set_image_status(self, image_name: str, status: str) -> Dict[str, Any]:
        """Update image-level annotation status (e.g., 'in_review', 'corrected', 'verified')."""
        if status not in VALID_ANNOTATION_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Valid options: {sorted(VALID_ANNOTATION_STATUSES)}"
            )
        img_entry = self.get_image_annotation(image_name)
        img_entry["annotation_status"] = status
        img_entry["is_preliminary"] = status == "pseudo_label"
        return img_entry

    def correct_word_text(
        self,
        image_name: str,
        word_id: int,
        new_text: str,
        mark_verified: bool = False,
    ) -> Dict[str, Any]:
        """Correct a recognized word's text and record provenance."""
        word = self._find_word(image_name, word_id)
        if "original_text" not in word:
            word["original_text"] = word["text"]
        word["text"] = new_text
        word["manually_corrected"] = True
        word["needs_review"] = False
        word["confidence"] = 1.0

        img_entry = self.get_image_annotation(image_name)
        if mark_verified:
            self.set_image_status(image_name, "verified")
        elif img_entry.get("annotation_status") == "pseudo_label":
            self.set_image_status(image_name, "corrected")
        return word

    def correct_word_bbox(
        self,
        image_name: str,
        word_id: int,
        new_bbox_norm: Optional[Sequence[float]] = None,
        new_bbox_px: Optional[Sequence[int]] = None,
        mark_verified: bool = False,
    ) -> Dict[str, Any]:
        """Correct a word's bounding box via normalized [0..1] or pixel coordinates."""
        if (new_bbox_norm is None) == (new_bbox_px is None):
            raise ValueError("Provide exactly one of new_bbox_norm or new_bbox_px.")

        img_entry = self.get_image_annotation(image_name)
        width = int(img_entry["width"])
        height = int(img_entry["height"])
        word = self._find_word(image_name, word_id)

        if "original_bbox_norm" not in word:
            word["original_bbox_norm"] = list(word["bbox_norm"])

        if new_bbox_norm is not None:
            norm_box = _validate_norm_bbox(new_bbox_norm)
            px_box = _norm_to_px(norm_box, width, height)
        else:
            assert new_bbox_px is not None
            norm_box = _px_to_norm(new_bbox_px, width, height)
            px_box = [int(v) for v in new_bbox_px]

        word["bbox_norm"] = norm_box
        word["bbox_px"] = px_box
        word["bbox_corrected"] = True
        word["needs_review"] = False

        if mark_verified:
            self.set_image_status(image_name, "verified")
        elif img_entry.get("annotation_status") == "pseudo_label":
            self.set_image_status(image_name, "corrected")
        return word

    def add_word(
        self,
        image_name: str,
        text: str,
        bbox_norm: Sequence[float],
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """Insert a missing word annotation into an image."""
        img_entry = self.get_image_annotation(image_name)
        width = int(img_entry["width"])
        height = int(img_entry["height"])
        norm_box = _validate_norm_bbox(bbox_norm)
        existing_ids = [int(w["word_id"]) for w in img_entry.get("words", [])]
        next_id = (max(existing_ids) + 1) if existing_ids else 0

        new_word = {
            "word_id": next_id,
            "text": text,
            "confidence": round(float(confidence), 4),
            "bbox_norm": norm_box,
            "bbox_px": _norm_to_px(norm_box, width, height),
            "needs_review": False,
            "manually_corrected": True,
            "bbox_corrected": True,
        }
        img_entry["words"].append(new_word)
        img_entry["word_count"] = len(img_entry["words"])
        if img_entry.get("annotation_status") == "pseudo_label":
            self.set_image_status(image_name, "corrected")
        return new_word

    def delete_word(self, image_name: str, word_id: int) -> None:
        """Remove a false-positive word annotation from an image."""
        img_entry = self.get_image_annotation(image_name)
        words = img_entry.get("words", [])
        filtered = [w for w in words if w.get("word_id") != word_id]
        if len(filtered) == len(words):
            raise KeyError(f"word_id={word_id} not found in '{image_name}'.")
        img_entry["words"] = filtered
        img_entry["word_count"] = len(filtered)
        if img_entry.get("annotation_status") == "pseudo_label":
            self.set_image_status(image_name, "corrected")

    def render_review_image(self, image_name: str, output_path: Path) -> Path:
        """Draw word IDs and boxes onto a copy of the image for manual review."""
        img_entry = self.get_image_annotation(image_name)
        raw_path = Path(img_entry["raw_path"])
        rgb = load_image(raw_path).copy()

        for word in img_entry.get("words", []):
            x1, y1, x2, y2 = word["bbox_px"]
            if word.get("manually_corrected") or word.get("bbox_corrected"):
                color = (24, 150, 72)
            elif word.get("needs_review"):
                color = (220, 45, 45)
            else:
                color = (30, 110, 210)
            cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                rgb,
                f"#{word['word_id']}",
                (x1, max(12, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return output_path

    def get_summary(self) -> Dict[str, Any]:
        """Compute image, split, word, and annotation-status statistics."""
        images = self.data.get("images", {})
        status_counts = {s: 0 for s in sorted(VALID_ANNOTATION_STATUSES)}
        split_counts = {"train": 0, "val": 0, "unassigned": 0}
        total_words = 0
        corrected_words = 0
        bbox_corrected_words = 0
        review_flagged_words = 0

        for info in images.values():
            st = info.get("annotation_status", "pseudo_label")
            status_counts[st] = status_counts.get(st, 0) + 1
            sp = info.get("split", "unassigned")
            split_counts[sp] = split_counts.get(sp, 0) + 1
            for w in info.get("words", []):
                total_words += 1
                if w.get("manually_corrected"):
                    corrected_words += 1
                if w.get("bbox_corrected"):
                    bbox_corrected_words += 1
                if w.get("needs_review"):
                    review_flagged_words += 1

        return {
            "total_images": len(images),
            "training_images": split_counts["train"],
            "validation_images": split_counts["val"],
            "unassigned_images": split_counts["unassigned"],
            "total_recognized_words": total_words,
            "corrected_words": corrected_words,
            "bbox_corrected_words": bbox_corrected_words,
            "words_flagged_for_review": review_flagged_words,
            "annotation_status_counts": status_counts,
        }

    def export_ground_truth_json(
        self,
        output_dir: Path = GROUND_TRUTH_DIR,
        include_unverified: bool = False,
    ) -> Dict[str, Path]:
        """Export master ground truth plus docTR DetectionDataset-compatible JSON files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        allowed_statuses = (
            VALID_ANNOTATION_STATUSES if include_unverified else {"corrected", "verified"}
        )

        master_images: Dict[str, Any] = {}
        doctr_det_train: Dict[str, Any] = {}
        doctr_det_val: Dict[str, Any] = {}

        for img_name, info in sorted(self.data.get("images", {}).items()):
            if info.get("annotation_status") not in allowed_statuses:
                continue

            master_images[img_name] = info
            polygons = [
                [
                    [w["bbox_norm"][0], w["bbox_norm"][1]],
                    [w["bbox_norm"][2], w["bbox_norm"][1]],
                    [w["bbox_norm"][2], w["bbox_norm"][3]],
                    [w["bbox_norm"][0], w["bbox_norm"][3]],
                ]
                for w in info.get("words", [])
            ]
            doctr_entry = {
                "img_dimensions": [int(info["height"]), int(info["width"])],
                "img_hash": info.get("sha256", ""),
                "polygons": polygons,
            }
            if info.get("split") == "val":
                doctr_det_val[img_name] = doctr_entry
            else:
                doctr_det_train[img_name] = doctr_entry

        master_path = output_dir / "ground_truth.json"
        det_train_path = output_dir / "doctr_detection_train.json"
        det_val_path = output_dir / "doctr_detection_val.json"

        master_payload = {
            "metadata": {
                "include_unverified": include_unverified,
                "exported_images": len(master_images),
                "summary": self.get_summary(),
            },
            "images": master_images,
        }
        master_path.write_text(
            json.dumps(master_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        det_train_path.write_text(
            json.dumps(doctr_det_train, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        det_val_path.write_text(
            json.dumps(doctr_det_val, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info(
            "Exported ground truth (%d images: %d train, %d val) to %s",
            len(master_images),
            len(doctr_det_train),
            len(doctr_det_val),
            output_dir,
        )
        return {
            "master_ground_truth": master_path,
            "doctr_detection_train": det_train_path,
            "doctr_detection_val": det_val_path,
        }
