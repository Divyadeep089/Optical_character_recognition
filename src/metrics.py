"""Evaluation metrics for OCR recognition (CER, WER) and text detection (IoU, P, R, F1)."""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


Box = Sequence[float]


@dataclass(frozen=True)
class DetectionMatchResult:
    """1-to-1 bounding box matching metrics at a given IoU threshold."""

    iou_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_iou: float
    matched_pairs: List[Tuple[int, int, float]]


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    len_a = len(seq_a)
    len_b = len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    # Keep O(min(len_a, len_b)) space with two 1D DP rows
    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev_row = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row.append(
                min(
                    prev_row[j] + 1,        # deletion
                    curr_row[j - 1] + 1,    # insertion
                    prev_row[j - 1] + cost, # substitution / match
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def compute_cer(prediction: str, ground_truth: str) -> float:
    """Compute Character Error Rate (CER) using character-level edit distance.

    Edge cases:
    - Both empty -> 0.0
    - Empty ground truth with non-empty prediction -> 1.0
    - Empty prediction with non-empty ground truth -> 1.0
    """
    pred = prediction or ""
    gt = ground_truth or ""
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    if len(pred) == 0:
        return 1.0
    edits = levenshtein_distance(pred, gt)
    return edits / len(gt)


# Clean alias matching standard sanity check notation: CER("helo", "hello") == 0.2
CER = compute_cer


def compute_wer(prediction: str, ground_truth: str) -> float:
    """Compute Word Error Rate (WER) using whitespace-tokenized word edit distance.

    Edge cases:
    - Both empty -> 0.0
    - Empty ground truth with non-empty prediction -> 1.0
    - Empty prediction with non-empty ground truth -> 1.0
    """
    pred_words = (prediction or "").strip().split()
    gt_words = (ground_truth or "").strip().split()
    if len(gt_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    if len(pred_words) == 0:
        return 1.0
    edits = levenshtein_distance(pred_words, gt_words)
    return edits / len(gt_words)


WER = compute_wer


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection over Union (IoU) for [x_min, y_min, x_max, y_max] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Bounding boxes must each have 4 coordinates [x_min, y_min, x_max, y_max].")

    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area <= 0.0:
        return 0.0

    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def compute_precision(tp: int, fp: int) -> float:
    """Compute precision = TP / (TP + FP), returning 0.0 when TP + FP == 0."""
    denom = tp + fp
    return (tp / denom) if denom > 0 else 0.0


def compute_recall(tp: int, fn: int) -> float:
    """Compute recall = TP / (TP + FN), returning 0.0 when TP + FN == 0."""
    denom = tp + fn
    return (tp / denom) if denom > 0 else 0.0


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 score = 2 * P * R / (P + R), returning 0.0 when P + R == 0."""
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def match_detection_boxes(
    pred_boxes: Sequence[Box],
    gt_boxes: Sequence[Box],
    iou_threshold: float = 0.5,
) -> DetectionMatchResult:
    """Perform greedy 1-to-1 IoU matching between predicted and ground-truth boxes."""
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    if n_pred == 0 and n_gt == 0:
        return DetectionMatchResult(
            iou_threshold=iou_threshold,
            tp=0,
            fp=0,
            fn=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            mean_iou=1.0,
            matched_pairs=[],
        )
    if n_pred == 0:
        return DetectionMatchResult(
            iou_threshold=iou_threshold,
            tp=0,
            fp=0,
            fn=n_gt,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            mean_iou=0.0,
            matched_pairs=[],
        )
    if n_gt == 0:
        return DetectionMatchResult(
            iou_threshold=iou_threshold,
            tp=0,
            fp=n_pred,
            fn=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            mean_iou=0.0,
            matched_pairs=[],
        )

    candidates: List[Tuple[float, int, int]] = []
    for p_idx, p_box in enumerate(pred_boxes):
        for g_idx, g_box in enumerate(gt_boxes):
            iou = compute_iou(p_box, g_box)
            if iou >= iou_threshold:
                candidates.append((iou, p_idx, g_idx))

    # Match highest-IoU pairs first to enforce strict 1-to-1 assignment
    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matched_pairs: List[Tuple[int, int, float]] = []

    for iou, p_idx, g_idx in candidates:
        if p_idx not in matched_preds and g_idx not in matched_gts:
            matched_preds.add(p_idx)
            matched_gts.add(g_idx)
            matched_pairs.append((p_idx, g_idx, iou))

    tp = len(matched_pairs)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = compute_precision(tp, fp)
    recall = compute_recall(tp, fn)
    f1 = compute_f1(precision, recall)
    mean_iou = (sum(m[2] for m in matched_pairs) / tp) if tp > 0 else 0.0

    return DetectionMatchResult(
        iou_threshold=iou_threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_iou=mean_iou,
        matched_pairs=matched_pairs,
    )
