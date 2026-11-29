# Week 10: Custom OCR Pipeline & Reading-Order Correction Report

**Detector:** `finetuned:best_db_resnet50.pt`
**Recognizer:** `finetuned:best_crnn_vgg16_bn.pt`
**Compute Device:** `NVIDIA GeForce RTX 4050 Laptop GPU`

## 1. Original OCR vs. Corrected Reading-Order Comparison

| Document | Format | Columns Detected | Words | Reordered vs docTR | Naive Row-Order WER | docTR Default WER | Corrected WER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_column` | `png` | 1 | 63 | 0 | 0.0469 | 0.0469 | 0.0469 |
| `single_column` | `pdf` | 1 | 63 | 0 | 0.0469 | 0.0469 | 0.0469 |
| `academic_two_column` | `png` | 2 | 157 | 0 | 0.6899 | 0.0380 | 0.0380 |
| `academic_two_column` | `pdf` | 2 | 157 | 0 | 0.6899 | 0.0380 | 0.0380 |
| `newspaper_three_column` | `png` | 3 | 100 | 0 | 0.8200 | 0.0400 | 0.0400 |
| `newspaper_three_column` | `pdf` | 3 | 100 | 0 | 0.8200 | 0.0400 | 0.0400 |

## 2. Reading-Order Algorithm Design & Limitations

The algorithm uses **Spanning-Band Partitioning + Recursive XY-Cut Gutter Segmentation**:
- Wide spanning lines (titles, abstracts, newspaper mastheads) are kept above/below multi-column zones.
- A vertical gutter is accepted only when BOTH left and right partitions contain >= 3 stacked lines and >= 5 words, preventing single-column documents or key-value lines from being misclassified as multi-column.

**Documented Algorithm Limitations:**
- Severely skewed pages that bypass deskewing preprocessing can misalign horizontal projection bands across column gutters.
- Dense bordered tables with 3+ vertically stacked rows per cell may be segmented as mini-columns rather than row-major table cells (addressed in Week 11 Table Detection).
- Horizontal rules, bleed-through artifacts, or margin stamps bridging a column gutter can block vertical gutter detection.
- Irregular wrap-around or L-shaped magazine layouts around embedded figures can approximate rectangular XY-cut boundaries imperfectly.

## 3. Saved Artifacts (`outputs/week10/`)

- `outputs/week10/week10_summary.json` — Complete quantitative metrics and configuration
- `outputs/week10/<doc>_ocr.json` & `<doc>_reading_order.txt` — Original vs corrected transcripts and coordinates
- `outputs/week10/<doc>_reading_order_comparison.png` — Side-by-side visual reading-order paths
