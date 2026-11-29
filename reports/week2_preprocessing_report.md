# Week 2: Image Preprocessing Techniques & Experimental Report

**Compute Device:** NVIDIA GeForce RTX 4050 Laptop GPU (`cuda`)
**OCR Model Used:** docTR (`db_resnet50` + `crnn_vgg16_bn`)

---

## 1. Preprocessing Techniques Implemented (`src/preprocessing.py`)

1. **Image Loading (`load_image`)**: Reads document images via OpenCV and converts BGR to standard RGB uint8 arrays.
2. **Grayscale Conversion (`to_grayscale`)**: Reduces 3-channel RGB color to single-channel luminance, removing color variance and simplifying downstream thresholding.
3. **Gaussian Denoising (`gaussian_denoise`)**: Applies a localized Gaussian kernel (`cv2.GaussianBlur`) to attenuate high-frequency sensor speckle before edge/threshold steps.
4. **Non-Local Means Denoising (`remove_noise_nlm`)**: Uses `cv2.fastNlMeansDenoising` to average similar patches across the image while preserving sharp character strokes. Controlled by filter strength `h`.
5. **Otsu Thresholding (`otsu_threshold`)**: Computes a single global optimal threshold separating foreground ink from background paper by maximizing inter-class variance.
6. **Adaptive Gaussian Thresholding (`adaptive_gaussian_threshold`)**: Computes local thresholds using a Gaussian-weighted neighborhood mean (`block_size=31, C=12`), handling uneven scanner lighting and shadows.
7. **Image Binarization (`binarize_image`)**: Unified interface selecting either Otsu or Adaptive Gaussian binarization.
8. **Document Deskewing (`estimate_skew_angle`, `deskew_image`)**: Performs a coarse-to-fine horizontal projection profile variance sweep over `[-45°, +45°]` on foreground text bands to detect tilt and restore horizontal alignment.
9. **Image Rotation Correction (`rotate_image`)**: Applies `cv2.getRotationMatrix2D` and `cv2.warpAffine` with bicubic interpolation and expanded canvas bounds so rotated corners are never clipped.

---

## 2. Experiment 1: Non-Local Means Denoising (`h = 5, 10, 20`)

Tested on a Gaussian-noisy scan (`sigma = 18`) derived from `sample_printed_document.png`:

| Filter Strength (`h`) | PSNR vs Clean (dB) | Laplacian Sharpness | OCR Words Detected | Mean OCR Confidence |
| :--- | ---: | ---: | ---: | ---: |
| `h = 5` | 26.23 | 3762.15 | 111 | 0.9843 |
| `h = 10` | 29.92 | 2052.18 | 112 | 0.9866 |
| `h = 20` | 29.97 | 1968.37 | 112 | 0.9935 |

- **Observation:** `h = 5` preserves maximum stroke sharpness (`Laplacian Sharpness`) while removing light noise; `h = 10` raises PSNR further without harming character edges; `h = 20` smooths background noise most aggressively at the cost of softer thin strokes.

---

## 3. Experiment 2: Otsu vs. Adaptive Gaussian Thresholding

Tested on an unevenly illuminated, noisy, skewed document (`degraded_sample_scan.png`):

| Method | Foreground Ink Ratio | OCR Words Detected | Mean OCR Confidence |
| :--- | ---: | ---: | ---: |
| Otsu (Global) | 0.0353 | 113 | 0.9888 |
| Adaptive Gaussian (Local) | 0.0361 | 113 | 0.9912 |

- **Observation:** Global Otsu thresholding can misclassify darker shaded regions on uneven scans, whereas Adaptive Gaussian thresholding isolates text strokes cleanly across varying illumination.

---

## 4. Experiment 3: Document Rotation & Deskewing (`5°`, `15°`, `30°`)

| Applied Rotation | Estimated Correction | Residual Error | Words (Before -> After) | Mean Confidence (Before -> After) |
| ---: | ---: | ---: | :---: | :---: |
| `+5.0°` | `-5.00°` | `0.00°` | 113 -> 112 | 0.9943 -> 0.9983 |
| `+15.0°` | `-15.00°` | `0.00°` | 113 -> 109 | 0.8495 -> 0.9979 |
| `+30.0°` | `-30.00°` | `0.00°` | 112 -> 109 | 0.4757 -> 0.9821 |

---

## 5. End-to-End OCR Confidence Comparison (Before vs. After Preprocessing)

Evaluated on `degraded_sample_scan.png` (5° skew, uneven illumination, `sigma = 16` noise; estimated deskew correction `-5.10°`):

| Input Variant | Words Detected | High-Conf Words (>=0.90) | Mean OCR Confidence |
| :--- | ---: | ---: | ---: |
| Clean Reference Document | 112 | 110 | 0.9957 |
| Raw Degraded Scan (Before Preprocessing) | 113 | 110 | 0.9914 |
| Denoised + Deskewed Grayscale | 112 | 110 | 0.9938 |
| Full Binary (Adaptive) + Deskewed | 112 | 110 | 0.9855 |

---

## 6. Generated Artifacts in `outputs/week2/`

- `outputs/week2/pipeline_comparison.png` — Side-by-side comparison of Original, Grayscale, Denoised, Thresholded, and Deskewed images
- `outputs/week2/denoising_h_comparison.png` — Visual comparison for `h = 5, 10, 20`
- `outputs/week2/thresholding_comparison.png` — Visual comparison of Otsu vs. Adaptive Gaussian thresholding
- `outputs/week2/rotation_deskew_comparison.png` — Before/after deskewing at `5°`, `15°`, and `30°`
- `outputs/week2/intermediates/` — Individual PNG outputs saved after every operation
- `outputs/week2/week2_experiments.json` — Complete JSON metrics from all runs
