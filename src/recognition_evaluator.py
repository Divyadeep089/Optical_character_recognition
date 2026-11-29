"""Recognition model evaluation and common OCR error inspection (Week 9)."""

from difflib import SequenceMatcher
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from doctr.models import recognition_predictor
import numpy as np
import torch

from src.config import DATASET_DIR, GROUND_TRUTH_DIR, get_compute_device
from src.logger import get_logger
from src.metrics import compute_cer, compute_wer
from src.preprocessing import load_image


logger = get_logger("recognition_evaluator")


def compute_model_size_mb(model: torch.nn.Module, checkpoint_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute parameter count and model footprint in MB."""
    total_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    mem_mb = round((param_bytes + buffer_bytes) / (1024**2), 2)
    file_mb = (
        round(checkpoint_path.stat().st_size / (1024**2), 2)
        if checkpoint_path is not None and checkpoint_path.exists()
        else None
    )
    return {
        "total_parameters": total_params,
        "in_memory_mb": mem_mb,
        "checkpoint_file_mb": file_mb,
    }


def load_recognition_predictor_for_eval(
    arch: str = "crnn_vgg16_bn",
    checkpoint_path: Optional[Path] = None,
    batch_size: int = 64,
    prefer_gpu: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load either pretrained docTR recognizer or a fine-tuned checkpoint."""
    device_info = get_compute_device(prefer_gpu=prefer_gpu)
    device = torch.device(device_info.device_type)

    if checkpoint_path is None:
        predictor = recognition_predictor(arch=arch, pretrained=True, batch_size=batch_size)
    else:
        predictor = recognition_predictor(
            arch=arch,
            pretrained=False,
            pretrained_backbone=False,
            batch_size=batch_size,
        )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        predictor.model.load_state_dict(ckpt["model_state_dict"])

    predictor = predictor.to(device)
    predictor.eval()
    size_info = compute_model_size_mb(predictor.model, checkpoint_path=checkpoint_path)
    return predictor, {"device": device_info.device_name, **size_info}


def inspect_common_recognition_errors(
    records: Sequence[Dict[str, Any]],
    max_examples_per_category: int = 10,
) -> Dict[str, Any]:
    """Categorize real prediction mismatches into common OCR confusion buckets."""
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "zero_vs_O_confusion": [],
        "one_l_I_confusion": [],
        "missing_characters": [],
        "extra_characters": [],
        "other_incorrect_words": [],
    }
    counts = {k: 0 for k in buckets}

    for rec in records:
        gt = rec["ground_truth"]
        pred = rec["predicted_text"]
        if pred == gt:
            continue

        matcher = SequenceMatcher(None, gt, pred, autojunk=False)
        has_zero_o = False
        has_1_l_i = False
        has_missing = False
        has_extra = False

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace":
                g_sub = gt[i1:i2]
                p_sub = pred[j1:j2]
                for g_ch, p_ch in zip(g_sub, p_sub):
                    if {g_ch, p_ch} <= {"0", "O", "o"}:
                        has_zero_o = True
                    if {g_ch, p_ch} <= {"1", "l", "I", "|"}:
                        has_1_l_i = True
                if len(g_sub) > len(p_sub):
                    has_missing = True
                elif len(p_sub) > len(g_sub):
                    has_extra = True
            elif tag == "delete":
                has_missing = True
            elif tag == "insert":
                has_extra = True

        example = {
            "crop_name": rec.get("crop_name", ""),
            "ground_truth": gt,
            "predicted_text": pred,
            "confidence": rec.get("confidence", 0.0),
        }

        matched_bucket = False
        for flag, key in (
            (has_zero_o, "zero_vs_O_confusion"),
            (has_1_l_i, "one_l_I_confusion"),
            (has_missing, "missing_characters"),
            (has_extra, "extra_characters"),
        ):
            if flag:
                counts[key] += 1
                matched_bucket = True
                if len(buckets[key]) < max_examples_per_category:
                    buckets[key].append(example)

        if not matched_bucket:
            counts["other_incorrect_words"] += 1
            if len(buckets["other_incorrect_words"]) < max_examples_per_category:
                buckets["other_incorrect_words"].append(example)

    return {
        "total_incorrect_words": sum(1 for r in records if r["predicted_text"] != r["ground_truth"]),
        "category_counts": counts,
        "examples": buckets,
    }


def evaluate_recognizer_on_dataset(
    predictor: Any,
    model_name: str,
    model_meta: Dict[str, Any],
    img_dir: Path = DATASET_DIR / "reco_train_data" / "val" / "images",
    labels_path: Path = DATASET_DIR / "reco_train_data" / "val" / "labels.json",
    max_samples: Optional[int] = None,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate a recognition predictor on image-text pairs and record CER/WER/speed."""
    labels_dict: Dict[str, str] = json.loads(labels_path.read_text(encoding="utf-8"))
    items = sorted(labels_dict.items())
    if max_samples is not None:
        items = items[:max_samples]

    crop_names: List[str] = []
    gt_texts: List[str] = []
    images: List[np.ndarray] = []

    for name, gt in items:
        img_path = img_dir / name
        if not img_path.exists():
            continue
        images.append(load_image(img_path))
        crop_names.append(name)
        gt_texts.append(str(gt))

    # Warm up 1 small batch so CUDA kernels do not skew average inference timing
    if images:
        _ = predictor(images[: min(4, len(images))])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    raw_preds: List[Tuple[str, float]] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        raw_preds.extend(predictor(batch))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_infer_sec = time.perf_counter() - t0

    records: List[Dict[str, Any]] = []
    cer_sum = 0.0
    wer_sum = 0.0
    exact_matches = 0
    conf_sum = 0.0

    for name, gt, (pred_text, conf) in zip(crop_names, gt_texts, raw_preds):
        pred_str = str(pred_text)
        c_val = compute_cer(pred_str, gt)
        w_val = compute_wer(pred_str, gt)
        cer_sum += c_val
        wer_sum += w_val
        conf_sum += float(conf)
        if pred_str == gt:
            exact_matches += 1
        records.append(
            {
                "crop_name": name,
                "ground_truth": gt,
                "predicted_text": pred_str,
                "confidence": round(float(conf), 4),
                "cer": round(c_val, 4),
            }
        )

    n = len(records)
    avg_ms = (total_infer_sec * 1000.0 / n) if n else 0.0
    error_inspection = inspect_common_recognition_errors(records)

    return {
        "model_name": model_name,
        "samples_evaluated": n,
        "cer": round(cer_sum / n, 4) if n else 0.0,
        "wer": round(wer_sum / n, 4) if n else 0.0,
        "recognition_accuracy": round(exact_matches / n, 4) if n else 0.0,
        "exact_matches": exact_matches,
        "mean_confidence": round(conf_sum / n, 4) if n else 0.0,
        "total_inference_seconds": round(total_infer_sec, 3),
        "avg_inference_ms_per_crop": round(avg_ms, 3),
        "model_size_mb": model_meta.get("in_memory_mb"),
        "checkpoint_file_mb": model_meta.get("checkpoint_file_mb"),
        "total_parameters": model_meta.get("total_parameters"),
        "device": model_meta.get("device"),
        "error_inspection": error_inspection,
    }


def evaluate_on_week4_benchmark(
    predictor: Any,
    model_name: str,
    model_meta: Dict[str, Any],
    gt_manifest_path: Path = GROUND_TRUTH_DIR / "week4_30word_gt.json",
) -> Optional[Dict[str, Any]]:
    """Evaluate a recognizer on the fixed 30-word benchmark from Week 4 if present."""
    if not gt_manifest_path.exists():
        return None
    manifest = json.loads(gt_manifest_path.read_text(encoding="utf-8"))
    images: List[np.ndarray] = []
    gts: List[str] = []
    names: List[str] = []

    for item in manifest:
        p = Path(item["image_path"])
        if p.exists():
            images.append(load_image(p))
            gts.append(str(item["ground_truth"]))
            names.append(p.name)

    t0 = time.perf_counter()
    preds = predictor(images)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    records: List[Dict[str, Any]] = []
    cer_sum = 0.0
    wer_sum = 0.0
    exact = 0
    for name, gt, (pred_text, conf) in zip(names, gts, preds):
        pred_str = str(pred_text)
        c_val = compute_cer(pred_str, gt)
        w_val = compute_wer(pred_str, gt)
        cer_sum += c_val
        wer_sum += w_val
        if pred_str == gt:
            exact += 1
        records.append(
            {
                "crop_name": name,
                "ground_truth": gt,
                "predicted_text": pred_str,
                "confidence": round(float(conf), 4),
            }
        )

    n = len(records)
    return {
        "model_name": model_name,
        "samples_evaluated": n,
        "cer": round(cer_sum / n, 4) if n else 0.0,
        "wer": round(wer_sum / n, 4) if n else 0.0,
        "recognition_accuracy": round(exact / n, 4) if n else 0.0,
        "exact_matches": exact,
        "avg_inference_ms_per_crop": round((elapsed * 1000.0 / n) if n else 0.0, 3),
        "model_size_mb": model_meta.get("in_memory_mb"),
        "error_inspection": inspect_common_recognition_errors(records),
    }
