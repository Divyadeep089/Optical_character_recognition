# Printed Document OCR System using Deep Learning (docTR)

An intelligent end-to-end Optical Character Recognition (OCR) system for extracting structured text, tables, and searchable PDFs from printed documents, scanned PDFs, and document images.

---

## Project Objectives

1. Image preprocessing (denoising, contrast enhancement, deskewing, binarization)
2. Text detection using **DBNet** (Differentiable Binarization Network)
3. Text recognition using **CRNN** (Convolutional Recurrent Neural Network)
4. Dataset preparation & ground-truth formatting
5. Quantitative model evaluation (IoU, Precision/Recall/F1, CER, WER)
6. Model fine-tuning (DBNet & CRNN with real checkpoints and CPU/GPU support)
7. Reading order correction (multi-column & layout-aware sorting)
8. Table detection & structured extraction
9. Searchable PDF generation (ReportLab invisible text overlay)
10. Interactive web application using **Streamlit**

---

## Project Structure

```text
printed_document_ocr_project/
│
├── main.py                  # Unified CLI entry point
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation & weekly log
│
├── input_documents/         # Input images and PDFs for processing
├── outputs/                 # OCR outputs, visualizations, and searchable PDFs
├── word_crops/              # Extracted word crops for recognition & inspection
│
├── dataset/
│   ├── raw/                 # Raw document images/annotations
│   ├── train/               # Training split
│   └── val/                 # Validation split
│
├── ground_truth/            # Ground-truth annotations for evaluation & training
├── checkpoints/
│   ├── detection/           # Fine-tuned DBNet checkpoints
│   └── recognition/         # Fine-tuned CRNN checkpoints
│
├── src/                     # Modular application & ML source code
├── demo/                    # Sample demo scripts and assets
├── tests/                   # Automated pytest unit & integration tests
└── reports/                 # Evaluation metrics and project reports
```

---

## Environment Setup

This project uses Python 3.10+ (verified on Python 3.14) with an isolated virtual environment (`.venv`).

### 1. Create and activate the virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch (GPU CUDA or CPU fallback)

For NVIDIA GPU (recommended when CUDA is available):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

For CPU-only systems:

```powershell
pip install torch torchvision
```

### 3. Install remaining dependencies

```powershell
pip install -r requirements.txt
```

### 4. Verify environment & run Week 1 baseline OCR

```powershell
python main.py --check-env
python week1_first_run.py
pytest -v
```

Running `week1_first_run.py` loads pretrained `db_resnet50` (detection) and `crnn_vgg16_bn` (recognition), processes a JPG, PNG, or PDF document (auto-generating samples in `input_documents/` if needed), and writes `outputs/week1_output.json`, `outputs/week1_output.txt`, and `outputs/week1_visualization.png`.

---

## 13-Week Development Roadmap

| Week | Focus Area | Status |
| :--- | :--- | :--- |
| **Week 1** | Environment Inspection, Project Scaffolding, Config, Logging & docTR API Verification | Completed |
| **Week 2** | Image Preprocessing Pipeline (Grayscale, Denoising, Deskewing, Otsu/Adaptive Thresholding) | Completed |
| **Week 3** | Text Detection with DBNet (`db_resnet50`), Confidence Threshold Sweep & Challenge Benchmarks | Completed |
| **Week 4** | Text Recognition with CRNN (`crnn_vgg16_bn`), Word Crops, 30-Word Benchmark & Error Analysis | Completed |
| **Week 5** | Dataset Preparation (`150-300` docs), Pseudo-Labeling, Annotation Manager & 80:20 Split | Completed |
| **Week 6** | Baseline OCR Evaluation (`src/metrics.py`: CER, WER, IoU@0.5, Precision, Recall, F1) on Val Set | Completed |
| **Week 7** | Training Dataset Conversion (`det_train_data` & `reco_train_data`, Polygons, Word Crops, Leakage Checks) | Completed |
| **Week 8** | Fine-Tuning DBNet (`db_resnet50`), LR Sweep (`0.01/0.001/0.0001`), Overfitting Check & F1 Eval | Completed |
| **Week 9** | Pretrained CRNN (`crnn_vgg16_bn`) Fine-Tuning, Resume Checkpointing & Architecture Comparison | Completed |
| **Week 10** | Custom OCR Pipeline (`src/pipeline.py`), Fine-Tuned DBNet+CRNN & Reading-Order Correction | Completed |
| **Week 11** | Post-Processing: Morphological Table Detection, Searchable PDFs, Structured JSON & hOCR | Completed |
| **Week 12** | Streamlit Web Application (`main.py`), Interactive OCR, Exports & Evaluation Dashboard | Completed |
| **Week 13** | Streamlit Web Application, Integration Testing & Final Report | Pending |

---

## DBNet Architecture Concepts (`db_resnet50` — Week 3)

DBNet (**Real-time Scene Text Detection with Differentiable Binarization**) uses a ResNet-50 + Feature Pyramid Network (FPN) backbone to predict text regions at pixel level and convert them into clean word bounding boxes:

1. **Probability Map ($P$):**
   A dense 2D heatmap ($H \times W$) where each pixel value $P_{i,j} \in [0, 1]$ estimates the probability that pixel $(i, j)$ belongs to a shrunk text region interior.
2. **Threshold Map ($T$):**
   A spatially adaptive 2D map ($H \times W$) predicted alongside $P$ that learns tighter separation thresholds near text boundaries and looser thresholds inside character interiors, helping separate closely spaced lines and dense text.
3. **Differentiable Binarization ($\hat{B}$):**
   Standard hard thresholding $B_{i,j} = \mathbb{I}[P_{i,j} \ge T_{i,j}]$ is non-differentiable and cannot pass gradients back through the network. DBNet replaces it during training with a smooth sigmoid approximation:
   $$\hat{B}_{i,j} = \frac{1}{1 + \exp\bigl(-k (P_{i,j} - T_{i,j})\bigr)}$$
   with steepness factor $k$ (typically $k = 50$), allowing the binarization step itself to be optimized end-to-end with gradient descent.
4. **Bounding Boxes:**
   During inference, connected contours are extracted from the binarized probability map (above `bin_thresh`), expanded back outward from shrunk cores to full word bounds using Vatti polygon unclipping, converted into rectangular boxes `(x_min, y_min, x_max, y_max)`, and scored by the mean pixel probability inside each region. Because the score is a spatial mean across the box, docTR's `DBPostProcessor` defaults to `box_thresh = 0.1` and `bin_thresh = 0.3`—higher thresholds (`0.5`, `0.7`, `0.9`) progressively filter out small or low-contrast detections.

---

## CRNN & CTC Recognition Concepts (`crnn_vgg16_bn` — Week 4)

1. **CNN (Convolutional Neural Network):**
   A spatial feature extractor (here a VGG16 backbone with Batch Normalization, `vgg16_bn`) that scans a resized word crop (e.g. `32 x 128`) and compresses its height to 1 while preserving horizontal time steps $T$, turning visual glyph shapes into a sequence of feature vectors.
2. **RNN (Recurrent Neural Network):**
   Bidirectional LSTM layers positioned after the CNN that read the horizontal feature sequence left-to-right and right-to-left, capturing contextual dependencies between neighboring characters (e.g., distinguishing `l`, `1`, and `I` from surrounding letters).
3. **CRNN (Convolutional Recurrent Neural Network):**
   The unified end-to-end architecture (`CNN -> Map-to-Sequence -> BiLSTM -> Linear Classifier`) that maps a variable-width word image directly to per-frame character probability distributions without requiring character-level segmentation boxes.
4. **CTC Loss (Connectionist Temporal Classification):**
   An alignment-free training loss that sums probabilities over all valid frame-to-character alignments between the $T$ output time steps of the RNN and the shorter target word string, enabling training from word-level text labels alone.
5. **Blank Token ($\epsilon$ / `-`):**
   A special non-character symbol inserted into the CTC vocabulary. It separates genuinely repeated adjacent characters (such as `oo` in `"book"`, encoded as `b o <blank> o k`) from a single character spanning multiple consecutive frames (`b b <blank> o o` collapsing to `bo`).
6. **Sequence Decoding:**
   During inference, greedy CTC decoding takes the highest-probability token at every time step $t = 1 \dots T$, collapses consecutive identical tokens into one, and strips all blank tokens to yield the final predicted word string along with its aggregate confidence score.

---

## Dataset Preparation & Pseudo-Labeling Guide (Week 5)

1. **Automated Collection & Pseudo-Labeling Pipeline (`week5_dataset_builder.py`):**
   ```powershell
   python week5_dataset_builder.py
   ```
   This executes all 10 Week 5 steps in order:
   - Downloads **200 real printed-document images** (`174` scanned forms from **FUNSD** + `26` MIT-licensed invoices from **katanaml-org/invoices-donut-data-v1**) into `dataset/raw/` without altering originals.
   - Creates `dataset/working/` copies and builds `dataset/image_inventory.csv` with source, URL/reference, license, resolution, file size, format, and SHA-256 hash.
   - Loads pretrained docTR (`db_resnet50` + `crnn_vgg16_bn`), runs a single-document smoke test, and generates resumable word-level pseudo-labels in `dataset/pseudo_labels/pseudo_labels.json`, `dataset/pseudo_labels/pseudo_labels_by_image/`, and `dataset/pseudo_labels/pseudo_label_summary.json`.
   - Renders confidence-coded annotated previews into `outputs/pseudo_label_previews/`.
   - Evaluates confidence tiers (`High >= 0.85`, `Medium [0.60, 0.85)`, `Low < 0.60`) into `outputs/week5_confidence_report.json` without discarding low-confidence predictions.
   - Validates bounding boxes, confidence ranges, duplicates, and image/JSON consistency into `outputs/week5_validation_report.json` and `outputs/week5_questionable_documents.csv`.
2. **Manual Review & Ground-Truth Export (`src/annotation.py`):**
   Preliminary pseudo-labels are explicitly flagged (`is_preliminary_pseudo_label: true`) and are not treated as verified ground truth until reviewed/corrected via `AnnotationManager`.

---

## Training Dataset & Annotation Format (`docTR v1.2.0` — Week 7)

Run `python week7_prepare_training_data.py` to convert verified ground-truth JSON (`ground_truth/corrected_ground_truth.json`) into docTR-native training & validation directories:

```text
dataset/
├── det_train_data/
│   ├── train/
│   │   ├── images/
│   │   └── labels.json
│   └── val/
│       ├── images/
│       └── labels.json
└── reco_train_data/
    ├── train/
    │   ├── images/
    │   └── labels.json
    └── val/
        ├── images/
        └── labels.json
```

### Detection Annotation Schema (`det_train_data/{split}/labels.json`)
Compatible with `doctr.datasets.DetectionDataset(img_folder=..., label_path=...)`. `DetectionDataset` converts coordinates to `[0.0, 1.0]` internally via `pre_transform_multiclass`, so `labels.json` stores pixel-space 4-point clockwise polygons:

```json
{
  "funsd_0001.png": {
    "img_dimensions": [1000, 754],
    "img_hash": "<sha256>",
    "polygons": [
      [[103, 85], [127, 85], [127, 100], [103, 100]]
    ]
  }
}
```

### Recognition Annotation Schema (`reco_train_data/{split}/labels.json`)
Compatible with `doctr.datasets.RecognitionDataset(img_folder=..., labels_path=...)`. Maps each extracted single-word crop filename inside `images/` to its exact UTF-8 ground-truth string (filtered to `crnn_vgg16_bn`'s supported vocabulary):

```json
{
  "funsd_0001_word_0000.png": "ATT.",
  "funsd_0001_word_0001.png": "GEN."
}
```

---

## Custom OCR Pipeline & Reading-Order Correction (Week 10)

`src/pipeline.py` integrates the fine-tuned DBNet detector (`checkpoints/detection/best_db_resnet50.pt`) and fine-tuned CRNN recognizer (`checkpoints/recognition/best_crnn_vgg16_bn.pt`) into `CustomOCRPipeline` (built on docTR `OCRPredictor`), supporting images (`png`, `jpg`), multi-page PDFs, optional Week 2 preprocessing, and layout-aware `correct_reading_order`:

- **Single-Column Stability:** Vertical gutters are accepted only when both partitions contain at least 3 vertically stacked lines and 5 words (`min_col_lines=3`, `min_col_words=5`), keeping single-column paragraphs and key-value headers in strict top-to-bottom order.
- **2-Column Academic & Multi-Column Newspaper Layouts:** Spanning bands (titles, abstracts, mastheads) stay above/below multi-column regions, and recursive XY-cut gutter segmentation orders each column completely top-to-bottom before moving left-to-right.

### Reading-Order Algorithm Limitations
- Severely skewed pages that bypass deskewing preprocessing can misalign horizontal projection bands across column gutters.
- Dense bordered tables with 3+ vertically stacked rows per cell may be segmented as mini-columns rather than row-major table cells (addressed in Week 11 Table Detection).
- Horizontal rules, bleed-through artifacts, or margin stamps bridging a column gutter can block vertical gutter detection.
- Irregular wrap-around or L-shaped magazine layouts around embedded figures can approximate rectangular XY-cut boundaries imperfectly.

