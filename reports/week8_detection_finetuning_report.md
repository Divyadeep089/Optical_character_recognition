# Week 8: DBNet (`db_resnet50`) Fine-Tuning & Evaluation Report

**Compute Device:** NVIDIA GeForce RTX 4050 Laptop GPU (`cuda`)
**Training Samples:** 140 | **Validation Samples:** 34
**Best Checkpoint:** `C:\Users\Lenovo\.gemini\antigravity\scratch\printed_document_ocr_project\checkpoints\detection\best_db_resnet50.pt`

## 1. Smoke Test (1-2 Epochs)

- Smoke run (`epochs=2`, `lr=0.0001`) completed: `train_loss`: `0.8049` -> `0.7700`, `val_loss`: `0.7845` -> `0.7527`.

## 2. Learning Rate Experiment (`0.01`, `0.001`, `0.0001`)

| Learning Rate | Final Train Loss | Best Val Loss | Final Val Loss | Val F1 (IoU>=0.5) | Overfitting Check |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `0.01` | 0.3477 | 0.3440 | 0.3440 | 0.3872 | `no_overfitting` |
| `0.001` | 0.3298 | 0.3240 | 0.3240 | 0.5020 | `no_overfitting` |
| `0.0001` | 0.4319 | 0.3829 | 0.3829 | 0.4756 | `no_overfitting` |

**Selected Best Learning Rate:** `0.001`

## 3. Full Fine-Tuning Epoch History

| Epoch | Train Loss | Validation Loss | Learning Rate |
| ---: | ---: | ---: | ---: |
| 1 | 0.4291 | 0.3334 | `0.001` |
| 2 | 0.3298 | 0.3241 | `0.001` |
| 3 | 0.3178 | 0.3151 | `0.001` |
| 4 | 0.3114 | 0.3191 | `0.001` |
| 5 | 0.3063 | 0.3122 | `0.001` |

## 4. Overfitting Analysis

- **Status:** `no_overfitting` (`overfitting_detected=False`)
- **Best Epoch:** `5` (`best_val_loss=0.3122`)
- **Generalization Gap (`final_val - final_train`):** `+0.0059`
- **Validation Rebound (`final_val - best_val`):** `+0.0000`

## 5. Pretrained vs. Fine-Tuned Detection Performance (Week 6 `IoU >= 0.5` Metric)

| Model | TP | FP | FN | Precision | Recall | F1 Score | Mean Matched IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrained `db_resnet50` | 4103 | 661 | 963 | 0.8613 | 0.8099 | 0.8348 | 0.7397 |
| Fine-Tuned `db_resnet50` | 2863 | 2032 | 2203 | 0.5849 | 0.5651 | 0.5748 | 0.6263 |

- **Net Detection F1 Change:** `-26.00` percentage points.
