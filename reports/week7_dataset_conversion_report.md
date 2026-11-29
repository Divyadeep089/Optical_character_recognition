# Week 7: Deep Learning Training Dataset Conversion Report

**Source Ground-Truth JSON:** `C:\Users\Lenovo\.gemini\antigravity\scratch\printed_document_ocr_project\ground_truth\corrected_ground_truth.json`
**Train/Val Leakage Free:** `True` (0 overlapping filenames, 0 overlapping SHA-256 hashes, 0 overlapping recognition document prefixes)

## 1. 5-Image Smoke Conversion Check

- Detection smoke split: train=`4` docs (`767` polygons), val=`1` doc (`167` polygons)
- Recognition smoke split: train=`762` crops, val=`166` crops
- Smoke leakage-free: `True`

## 2. Full Detection Dataset (`dataset/det_train_data/`)

| Split | Images | Polygons | Avg Polygons/Image | Invalid Boxes Skipped | docTR `DetectionDataset` Loaded |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `train` | 140 | 22239 | 158.85 | 0 | `True` (`len=140`) |
| `val` | 34 | 5066 | 149.0 | 0 | `True` (`len=34`) |

## 3. Full Recognition Dataset (`dataset/reco_train_data/`)

| Split | Word Crops | Avg Word Length | Min/Max Length | Skipped OOV/Space | Skipped Tiny Crops | docTR `RecognitionDataset` Loaded |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| `train` | 22035 | 5.12 | 1/30 | 204 | 0 | `True` (`len=22035`) |
| `val` | 5040 | 4.93 | 1/15 | 26 | 0 | `True` (`len=5040`) |

## 4. Visual Inspection Artifacts (`outputs/week7/`)

- `outputs/week7/det_polygon_inspection.png` — Converted 4-point detection polygons overlaid on sample images
- `outputs/week7/reco_crops_inspection.png` — 25 extracted word crops paired with ground-truth recognition labels
- `outputs/week7/week7_dataset_stats.json` — Complete conversion statistics and leakage check JSON
