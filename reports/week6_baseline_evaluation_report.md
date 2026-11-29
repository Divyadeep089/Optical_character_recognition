# Week 6: Pretrained Baseline OCR Evaluation Report

**Model:** docTR v1.2.0 (`db_resnet50` + `crnn_vgg16_bn`, pretrained)
**Compute Device:** NVIDIA GeForce RTX 4050 Laptop GPU
**Validation Dataset:** 34 FUNSD scanned forms from Week 5 80:20 validation split (official human-annotated ground truth)
**Detection Matching Criterion:** `IoU >= 0.5` (1-to-1 greedy optimal matching)

---

## 1. Aggregate Baseline Metrics

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Documents Evaluated | 34 | Real FUNSD validation forms |
| Ground-Truth Words | 5066 | Official FUNSD non-empty words |
| Predicted Words | 4790 | Raw docTR predictions |
| True Positives (`TP`) | 4104 | Matched boxes (`IoU >= 0.5`) |
| False Positives (`FP`) | 686 | Unmatched predicted boxes |
| False Negatives (`FN`) | 962 | Missed ground-truth boxes |
| Micro Detection Precision | 0.8568 | `TP / (TP + FP)` |
| Micro Detection Recall | 0.8101 | `TP / (TP + FN)` |
| Micro Detection F1 Score | 0.8328 | Harmonic mean of P and R |
| Mean Matched IoU | 0.7397 | Across `TP` pairs |
| Mean Page-Level CER | 0.1744 | Full-page reading-order edit rate |
| Mean Page-Level WER | 0.3870 | Full-page word edit rate |
| Mean Matched-Word CER | 0.0395 | Pure CRNN error on `TP` word boxes |

---

## 2. Worst / Challenging Validation Documents (Highest Page WER)

| Image | GT Words | Pred Words | TP / FP / FN | Precision | Recall | F1 | Page CER | Page WER | Matched Word CER |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `funsd_0060.png` | 141 | 124 | 103/21/38 | 0.831 | 0.731 | 0.777 | 0.682 | 0.896 | 0.053 |
| `funsd_0036.png` | 199 | 147 | 119/28/80 | 0.809 | 0.598 | 0.688 | 0.620 | 0.849 | 0.068 |
| `funsd_0058.png` | 145 | 148 | 132/16/13 | 0.892 | 0.910 | 0.901 | 0.617 | 0.835 | 0.035 |
| `funsd_0169.png` | 254 | 243 | 213/30/41 | 0.876 | 0.839 | 0.857 | 0.683 | 0.791 | 0.049 |
| `funsd_0155.png` | 154 | 145 | 131/14/23 | 0.903 | 0.851 | 0.876 | 0.434 | 0.591 | 0.045 |
| `funsd_0108.png` | 171 | 122 | 102/20/69 | 0.836 | 0.597 | 0.696 | 0.204 | 0.541 | 0.044 |
| `funsd_0029.png` | 125 | 98 | 83/15/42 | 0.847 | 0.664 | 0.744 | 0.123 | 0.496 | 0.054 |
| `funsd_0040.png` | 76 | 70 | 65/5/11 | 0.929 | 0.855 | 0.890 | 0.105 | 0.461 | 0.101 |
| `funsd_0144.png` | 71 | 71 | 48/23/23 | 0.676 | 0.676 | 0.676 | 0.151 | 0.437 | 0.037 |
| `funsd_0140.png` | 66 | 82 | 63/19/3 | 0.768 | 0.955 | 0.851 | 0.152 | 0.424 | 0.055 |

---

## 3. Generated Artifacts (`outputs/week6/`)

- `outputs/week6/week6_baseline_metrics.json` — Complete JSON summary and per-document results
- `outputs/week6/week6_per_document_metrics.csv` — Tabular per-document CSV metrics
- `outputs/week6/cer_chart.png` — Page-level & matched-word CER chart
- `outputs/week6/wer_chart.png` — Page-level WER chart
- `outputs/week6/precision_recall_chart.png` — Detection Precision & Recall chart
- `outputs/week6/detection_f1_chart.png` — Detection F1 Score chart
