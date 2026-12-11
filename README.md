# Advanced Vehicle License Plate Detection Using OpenCV and Haar Cascade

## Project Overview

A modular, CPU-friendly **Vehicle License Plate Detection System** built using **Python, OpenCV, Haar Cascade Classifiers (`haarcascade_russian_plate_number.xml`), and Digital Image Processing**. The system extends an instructor-provided baseline notebook with quantitative image quality analysis, adaptive preprocessing selection, multi-configuration parameter optimization, configurable geometric filtering, IoU-based Non-Maximum Suppression (NMS), high-resolution cropped plate extraction and enhancement, interactive Jupyter controls, automated pytest validation, and single-page A4 academic PDF reporting.

> **Current Workspace Status (`IMPLEMENTED_NOT_VALIDATED`):** All source modules, tests, configuration, governance templates, and the 35-section notebook are implemented. End-to-end execution on real vehicle images requires placing the instructor's `haarcascade_russian_plate_number.xml`, `baseline/License plate Detection.ipynb`, and your 20+ validation/test images into the repository and running `pytest` + `License_Plate_Detection.ipynb` locally.

---

## Student and Author Information

| Attribute | Value |
|---|---|
| **Student Name** | JEYAARIKARAN P |
| **Department** | Artificial Intelligence and Machine Learning |
| **Institution** | Saveetha Engineering College |
| **Subject** | Digital Image Processing |
| **Environment** | Jupyter Notebook / Anaconda (Windows CPU) |

---

## Key Features

- **Robust Image Acquisition:** Supports `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`; handles missing/corrupted/unsupported files gracefully; preserves unaltered originals; enforces BGR-to-RGB conversion for Matplotlib.
- **Image Quality Analysis:** Computes mean brightness, contrast standard deviation, Laplacian variance sharpness, and high-pass MAD noise estimate.
- **7 Preprocessing Filters + Adaptive Selection:** Gaussian Blur, Median Filter, Bilateral Filter, Histogram Equalization, CLAHE, Gamma Correction, Unsharp Masking, and quality-driven adaptive selection.
- **Validation-Driven Parameter Optimization:** Benchmarks `Baseline` and `A`–`F` `detectMultiScale()` configurations on a dedicated validation split.
- **False-Positive Reduction:** Configurable width, height, aspect ratio, area-ratio filtering, and IoU-based Non-Maximum Suppression ranked by cascade stage weights (never misrepresented as confidence percentages).
- **Multi-Scale & Multi-Vehicle Extraction:** Resolution-normalized detection with exact coordinate mapping back to original dimensions, plus boundary-clamped cropping and 9-stage plate enhancement.
- **Interactive Dashboard & Analytics:** `ipywidgets` tuning dashboard (with static fallback) and 11+ publication-resolution Matplotlib evaluation charts.
- **Academic Reporting:** Automated single-page A4 `reports/Project_Report.pdf` generated exclusively from genuine execution results (`evaluation/evaluation_report.json`).

---

## Technology Stack

- **Language:** Python 3.11+
- **Computer Vision & Image Processing:** OpenCV (`opencv-python`), Pillow
- **Numerical & Data Analysis:** NumPy, Pandas, JSON, Pathlib, Time
- **Visualization & UI:** Matplotlib, Jupyter Notebook, IPyWidgets
- **Testing:** Pytest

---

## System Architecture

```text
Vehicle Input Image
        ↓
Input Validation
        ↓
Image Quality Analysis
        ↓
Grayscale Conversion
        ↓
Adaptive Image Preprocessing
        ↓
Haar Cascade Classifier (haarcascade_russian_plate_number.xml)
        ↓
Multi-Scale License Plate Detection
        ↓
Geometric Filtering (Width, Height, Aspect Ratio, Area)
        ↓
Non-Maximum Suppression (IoU-based)
        ↓
Bounding Box Visualization
        ↓
License Plate Region Extraction
        ↓
License Plate Enhancement (CLAHE, Otsu/Adaptive Threshold, Morphology)
        ↓
Output Storage & Quantitative Evaluation (IoU >= 0.50)
        ↓
Final Report Generation (reports/Project_Report.pdf)
```

---

## Haar Cascade Working Principle

1. **Haar-like Features:** Evaluates intensity differences between adjacent rectangular regions to detect high-contrast horizontal plate edges and dense vertical character strokes.
2. **Integral Image:** Enables constant-time $O(1)$ rectangular sum computation across any sliding window size.
3. **AdaBoost:** Combines selected weak rectangular features into weighted strong classifiers.
4. **Cascade Architecture:** Rejects obvious background windows in early stages while passing candidate plate regions deeper, scanning across multiple image pyramid scales (`scaleFactor`).

---

## Project Directory Structure

```text
Advanced-License-Plate-Detection/
│
├── License_Plate_Detection.ipynb
├── haarcascade_russian_plate_number.xml   # (Place instructor/OpenCV XML here)
├── README.md
├── requirements.txt
├── .gitignore
│
├── baseline/
│   ├── README.md
│   └── License plate Detection.ipynb      # (Place unmodified instructor notebook here)
│
├── config/
│   └── detection_config.json
│
├── src/
│   ├── __init__.py
│   ├── config_loader.py
│   ├── acquisition.py
│   ├── preprocessing.py
│   ├── detector.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── report_generator.py
│
├── input_images/
│   ├── README.md
│   ├── dataset_sources.csv
│   ├── validation/
│   └── test/
│
├── annotations/
│   ├── validation_annotations.csv
│   └── test_annotations.csv
│
├── outputs/
│   ├── grayscale/
│   ├── preprocessed/
│   ├── baseline_detected/
│   ├── improved_detected/
│   ├── cropped/
│   ├── enhanced/
│   └── visualizations/
│
├── evaluation/
│   ├── detection_results.csv
│   ├── parameter_comparison.csv
│   ├── preprocessing_comparison.csv
│   ├── performance_summary.csv
│   └── evaluation_report.json
│
├── reports/
│   ├── Project_Report.pdf                 # (Generated after notebook execution)
│   └── Sample_Results.png                 # (Generated after notebook execution)
│
└── tests/
    └── test_detection_pipeline.py
```

---

## Installation Instructions (Windows & Anaconda)

```bash
cd Advanced-License-Plate-Detection
conda create -n plate_detection python=3.11 -y
conda activate plate_detection
pip install -r requirements.txt
jupyter notebook
```

---

## Dataset Preparation & Governance

1. Copy the unmodified instructor files into the project:
   - `haarcascade_russian_plate_number.xml` -> project root (`./haarcascade_russian_plate_number.xml`)
   - `License plate Detection.ipynb` -> `./baseline/License plate Detection.ipynb`
2. Input dataset (`input_images/test/`): uses strictly the **3 user-provided Indian vehicle photos** (logged in `input_images/dataset_sources.csv`):
   - `india_01_ciaz_bh_plate_night.jpg` — Rear-view Indian BH-series plate in night lighting
   - `india_02_creta_ev_green_plate_daylight.jpg` — Rear-angle Indian green EV plate in daylight
   - `india_03_multi_vehicle_traffic_daylight.jpg` — Multi-vehicle Indian road traffic front view in daylight
3. Log manually verified ground-truth boxes in `annotations/validation_annotations.csv` and `annotations/test_annotations.csv`. Ensure zero duplicate filenames across splits.

---

## Execution Instructions

1. **Run Automated Unit & Integration Tests:**
   ```bash
   pytest -v
   ```
2. **Run the Full Pipeline Script (Headless / CLI):**
   ```bash
   python scripts/run_full_pipeline.py --copy-opencv-cascade
   ```
   *(Remove `--copy-opencv-cascade` if you already placed the instructor's `haarcascade_russian_plate_number.xml` in the project root.)*
3. **Execute the Full Interactive Notebook Pipeline:**
   - Launch `jupyter notebook`, open `License_Plate_Detection.ipynb`, and run **Kernel -> Restart & Run All**.
   - Outputs are automatically written to `outputs/`, `evaluation/`, and `reports/`.

---

## Complete Implementation Code

### Option A: Running Using the Modular `src/` Package

The cleanest way to run the full validated pipeline in Python (outside Jupyter) is directly via the modular `src/` package:

```python
from pathlib import Path
import pandas as pd

from src import (
    crop_license_plates,
    enhance_license_plate,
    ensure_project_directories,
    evaluate_dataset_results,
    export_evaluation_results,
    generate_one_page_report,
    load_annotations_csv,
    load_config,
    load_haar_cascade,
    load_images_from_directory,
    plot_analytics_suite,
    plot_sample_results_gallery,
    render_detections_image,
    resolve_project_paths,
    run_detection_pipeline,
    run_parameter_optimization,
    run_preprocessing_comparison,
    save_image_safe,
)

PROJECT_ROOT = Path(".").resolve()
config = load_config(PROJECT_ROOT / "config" / "detection_config.json")
paths = resolve_project_paths(config, PROJECT_ROOT)
ensure_project_directories(paths)

cascade = load_haar_cascade(paths["cascade_xml"], allow_opencv_fallback=False)
supported_exts = config["input"]["supported_extensions"]
q_thresh = config["preprocessing"]["quality_thresholds"]

val_records, _ = load_images_from_directory(paths["validation_images_dir"], supported_exts, q_thresh)
test_records, _ = load_images_from_directory(paths["test_images_dir"], supported_exts, q_thresh)
val_ann = load_annotations_csv(paths["validation_annotations"])
test_ann = load_annotations_csv(paths["test_annotations"])

# 1. Select preprocessing & parameters on validation split
preproc_df, best_preproc = run_preprocessing_comparison(val_records, cascade, config, val_ann or None)
param_df, best_param = run_parameter_optimization(val_records, cascade, config, best_preproc, val_ann or None)

# 2. Evaluate Baseline vs. Improved on held-out test split
eval_records = test_records if test_records else val_records
eval_ann = test_ann if test_records else val_ann

baseline_results, improved_results, gallery = [], [], []
for rec in eval_records:
    b_res, b_gray, _ = run_detection_pipeline(
        rec.image_bgr, cascade, config, filename=rec.filename,
        preprocessing_method="grayscale", param_config_name="Baseline",
        apply_geometric_filter=False, apply_nms=False, use_multiscale_resize=False,
    )
    i_res, _, i_prep = run_detection_pipeline(
        rec.image_bgr, cascade, config, filename=rec.filename,
        preprocessing_method=best_preproc, param_config_name=best_param,
        apply_geometric_filter=True, apply_nms=True, use_multiscale_resize=True,
        quality_metrics=rec.quality,
    )
    baseline_results.append(b_res)
    improved_results.append(i_res)

    i_vis = render_detections_image(
        rec.image_bgr, i_res.final_detections, filename=rec.filename,
        processing_time_ms=i_res.total_time_ms, config_name=f"{best_param}/{i_res.resolved_preprocessing}",
    )
    save_image_safe(b_gray, paths["outputs_dir"] / "grayscale" / f"{rec.stem}_gray.png")
    save_image_safe(i_prep, paths["outputs_dir"] / "preprocessed" / f"{rec.stem}_{best_preproc}.png")
    save_image_safe(i_vis, paths["outputs_dir"] / "improved_detected" / f"{rec.stem}_improved.png")

    for crop in crop_license_plates(
        rec.image_bgr, i_res.final_detections, padding=4,
        output_dir=paths["outputs_dir"] / "cropped", stem=rec.stem,
    ):
        enhance_license_plate(
            crop["crop_bgr"], config=config,
            output_dir=paths["outputs_dir"] / "enhanced", stem=rec.stem, plate_id=crop["plate_id"],
        )
    gallery.append((f"{rec.filename} ({len(i_res.final_detections)} plates)", i_vis))

# 3. Export metrics, charts & one-page A4 PDF report
iou_thresh = float(config["evaluation"]["iou_threshold"])
base_sum, _ = evaluate_dataset_results(baseline_results, eval_ann or None, iou_thresh)
imp_sum, imp_df = evaluate_dataset_results(improved_results, eval_ann or None, iou_thresh)
summary_df = pd.DataFrame([{"pipeline": "Baseline", **base_sum}, {"pipeline": "Improved", **imp_sum}])

export_evaluation_results(
    paths["evaluation_dir"], imp_df, param_df, preproc_df, summary_df,
    {"selected_configuration": {"preprocessing_method": best_preproc, "parameter_config": best_param},
     "baseline_summary": base_sum, "improved_summary": imp_sum},
)
plot_sample_results_gallery(gallery[:9], output_path=paths["reports_dir"] / "Sample_Results.png")
plot_analytics_suite(base_sum, imp_sum, param_df, preproc_df, imp_df, paths["outputs_dir"] / "visualizations")
generate_one_page_report(PROJECT_ROOT, config)
```

### Option B: Complete Standalone Python Implementation

Below is the complete, self-contained single-file implementation of the full image-processing, Haar Cascade detection, geometric filtering, IoU NMS, plate cropping, and enhancement pipeline:

```python
"""Standalone Advanced Vehicle License Plate Detection using OpenCV and Haar Cascade."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_haar_cascade(xml_path: Path) -> cv2.CascadeClassifier:
    """Load and validate the Haar Cascade classifier XML file."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"Haar Cascade XML not found: {xml_path}")
    cascade = cv2.CascadeClassifier(str(xml_path))
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar Cascade XML (empty classifier): {xml_path}")
    return cascade


def load_image_safe(image_path: Path) -> np.ndarray:
    """Safely load BGR image supporting Unicode/space paths on Windows."""
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Corrupted or unreadable image: {image_path}")
    return img


def analyze_quality(gray: np.ndarray) -> Dict[str, float]:
    """Compute brightness, contrast, Laplacian sharpness, and MAD noise estimate."""
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray.astype(np.float32) - blurred.astype(np.float32)
    mad = float(np.median(np.abs(residual - float(np.median(residual)))))
    noise_mad = float(mad / 0.6745) if mad > 0 else 0.0
    return {
        "brightness": mean_brightness,
        "contrast": contrast_std,
        "sharpness": sharpness,
        "noise_mad": noise_mad,
    }


def preprocess_variants(gray: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate all 7 digital image processing variants."""
    gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 75.0, 75.0)
    hist_eq = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    mean_b = float(np.mean(gray))
    gamma_val = 0.6 if mean_b < 75.0 else (1.6 if mean_b > 185.0 else 1.0)
    lut = np.array([((i / 255.0) ** gamma_val) * 255.0 for i in range(256)], dtype=np.uint8)
    gamma = cv2.LUT(gray, lut)

    sharpened = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0.0)
    return {
        "grayscale": gray,
        "gaussian": gaussian,
        "median": median,
        "bilateral": bilateral,
        "hist_eq": hist_eq,
        "clahe": clahe,
        "gamma": gamma,
        "sharpened": sharpened,
    }


def select_adaptive_method(quality: Dict[str, float]) -> str:
    """Select an appropriate preprocessing filter from measured image quality."""
    if quality["brightness"] < 75.0 or quality["brightness"] > 185.0:
        return "clahe" if quality["contrast"] < 35.0 else "gamma"
    if quality["contrast"] < 35.0:
        return "clahe"
    if quality["noise_mad"] > 8.0:
        return "bilateral"
    if quality["sharpness"] < 120.0:
        return "sharpened"
    return "grayscale"


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union between two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def filter_and_nms(
    boxes: List[Tuple[int, int, int, int, Optional[float]]],
    img_shape: Tuple[int, ...],
    min_ar: float = 1.5,
    max_ar: float = 6.5,
    nms_iou: float = 0.35,
) -> List[Tuple[int, int, int, int, Optional[float]]]:
    """Apply geometric aspect-ratio/area filtering followed by IoU-based NMS."""
    h, w = img_shape[:2]
    img_area = float(w * h)
    kept = []
    for x, y, bw, bh, weight in boxes:
        if bw < 25 or bh < 10:
            continue
        ar = bw / float(bh)
        area_ratio = (bw * bh) / img_area
        if min_ar <= ar <= max_ar and 0.0004 <= area_ratio <= 0.25:
            kept.append((x, y, bw, bh, weight))

    kept.sort(key=lambda item: (item[4] if item[4] is not None else 0.0, item[2] * item[3]), reverse=True)
    selected = []
    while kept:
        best = kept.pop(0)
        selected.append(best)
        kept = [c for c in kept if compute_iou(best[:4], c[:4]) < nms_iou]
    selected.sort(key=lambda item: (item[1], item[0]))
    return selected


def detect_plates(
    gray: np.ndarray,
    cascade: cv2.CascadeClassifier,
    scale_factor: float = 1.05,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (40, 15),
) -> List[Tuple[int, int, int, int, Optional[float]]]:
    """Run multi-scale Haar Cascade detection and return boxes with optional stage weights."""
    try:
        rects, _, weights = cascade.detectMultiScale3(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
            minSize=min_size, outputRejectLevels=True,
        )
        return [(int(x), int(y), int(w), int(h), float(wt)) for (x, y, w, h), wt in zip(rects, np.ravel(weights))]
    except (cv2.error, TypeError, AttributeError):
        rects = cascade.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
        )
        return [(int(x), int(y), int(w), int(h), None) for (x, y, w, h) in rects]


def enhance_crop(crop_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate enhanced grayscale, CLAHE, Otsu, adaptive threshold, and morphological crops."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    denoised = cv2.bilateralFilter(clahe, 5, 50.0, 50.0)
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5)
    opened = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return {"grayscale": gray, "clahe": clahe, "otsu": otsu, "adaptive": adaptive, "morph_close": closed}


def draw_boxes(
    bgr: np.ndarray,
    detections: List[Tuple[int, int, int, int, Optional[float]]],
    label_prefix: str,
    elapsed_ms: float,
) -> np.ndarray:
    """Render non-destructive bounding boxes with plate IDs, dimensions, and processing time."""
    out = bgr.copy()
    for idx, (x, y, w, h, _) in enumerate(detections, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 110), 3)
        cv2.putText(
            out, f"Plate #{idx} ({w}x{h})", (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 110), 2, cv2.LINE_AA,
        )
    cv2.putText(
        out, f"{label_prefix} | Plates: {len(detections)} | {elapsed_ms:.2f} ms",
        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 0), 2, cv2.LINE_AA,
    )
    return out


def run_standalone(input_dir: Path, xml_path: Path, outputs_dir: Path) -> None:
    """Process all supported images in input_dir and export Before/After outputs."""
    cascade = load_haar_cascade(xml_path)
    vis_dir = outputs_dir / "visualizations"
    crop_dir = outputs_dir / "cropped"
    enh_dir = outputs_dir / "enhanced"
    for d in (vis_dir, crop_dir, enh_dir):
        d.mkdir(parents=True, exist_ok=True)

    image_files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    showcase_done = False
    for img_path in image_files:
        bgr = load_image_safe(img_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Baseline (raw grayscale, default parameters, no filtering/NMS)
        t0 = time.perf_counter()
        raw_base = detect_plates(gray, cascade, scale_factor=1.10, min_neighbors=3, min_size=(30, 10))
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_vis = draw_boxes(bgr, raw_base, "Baseline", base_ms)

        # Improved (adaptive preprocessing + tuned parameters + geometric filter + NMS)
        t1 = time.perf_counter()
        variants = preprocess_variants(gray)
        chosen = select_adaptive_method(analyze_quality(gray))
        prep = variants[chosen]
        raw_imp = detect_plates(prep, cascade, scale_factor=1.05, min_neighbors=5, min_size=(40, 15))
        final_imp = filter_and_nms(raw_imp, bgr.shape)
        imp_ms = (time.perf_counter() - t1) * 1000.0
        imp_vis = draw_boxes(bgr, final_imp, f"Improved ({chosen})", imp_ms)

        cv2.imwrite(str(vis_dir / f"{img_path.stem}_improved.png"), imp_vis)
        h_img, w_img = bgr.shape[:2]
        for idx, (x, y, bw, bh, _) in enumerate(final_imp, start=1):
            x1, y1 = max(0, x - 4), max(0, y - 4)
            x2, y2 = min(w_img, x + bw + 4), min(h_img, y + bh + 4)
            crop = bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            cv2.imwrite(str(crop_dir / f"{img_path.stem}_plate_{idx}.png"), crop)
            enh = enhance_crop(crop)
            cv2.imwrite(str(enh_dir / f"{img_path.stem}_plate_{idx}_clahe.png"), enh["clahe"])

            if not showcase_done:
                cv2.imwrite(str(vis_dir / "sample_before_original.png"), bgr)
                cv2.imwrite(str(vis_dir / "sample_before_baseline.png"), base_vis)
                cv2.imwrite(str(vis_dir / "sample_after_preprocessed.png"), prep)
                cv2.imwrite(str(vis_dir / "sample_after_improved.png"), imp_vis)
                cv2.imwrite(str(vis_dir / "sample_after_cropped.png"), crop)
                cv2.imwrite(str(vis_dir / "sample_after_enhanced.png"), enh["clahe"])
                showcase_done = True

        print(f"{img_path.name}: Baseline={len(raw_base)} ({base_ms:.1f} ms) | Improved={len(final_imp)} ({imp_ms:.1f} ms)")


if __name__ == "__main__":
    run_standalone(
        input_dir=Path("input_images/test"),
        xml_path=Path("haarcascade_russian_plate_number.xml"),
        outputs_dir=Path("outputs"),
    )
```

---

## Detection Parameter Explanation & Initial Configurations

- `scaleFactor`: Pyramid downscaling factor per step (`> 1.0`). Smaller values inspect finer scales (higher recall on small/distant plates, slower execution).
- `minNeighbors`: Required overlapping candidate neighbors before retaining a detection (higher values suppress false positives).
- `minSize` / `maxSize`: Minimum and maximum candidate pixel dimensions `(width, height)`.

| Configuration | Scale Factor | Min Neighbors | Minimum Size |
|---|---:|---:|---|
| Baseline | 1.10 | 3 | (30, 10) |
| A | 1.03 | 3 | (30, 10) |
| B | 1.05 | 4 | (30, 10) |
| C | 1.05 | 5 | (40, 15) |
| D | 1.10 | 5 | (40, 15) |
| E | 1.15 | 6 | (50, 20) |
| F | 1.20 | 7 | (50, 20) |

---

## Preprocessing Methods

| Method | Purpose | Trade-off |
|---|---|---|
| **Gaussian Blur** | Reduces Gaussian sensor noise | Mildly softens sharp character edges |
| **Median Filter** | Removes salt-and-pepper impulse noise | Can blur thin strokes at large kernels |
| **Bilateral Filter** | Smooths flat regions while keeping plate borders sharp | Higher CPU cost than Gaussian |
| **Histogram Equalization** | Global contrast expansion | Can over-amplify background sky/road noise |
| **CLAHE** | Local tile-based contrast enhancement under uneven lighting | Needs clip-limit tuning to avoid noise boost |
| **Gamma Correction** | Nonlinear brightness correction for dark/bright scenes | Optimal gamma depends on scene exposure |
| **Unsharp Masking** | Enhances high-frequency plate borders & characters | Amplifies noise if image is already grainy |

---

## Sample Outputs (Before vs. After) & Evaluation Results

> **Note:** The embedded images below use portable relative paths and are automatically generated into `outputs/visualizations/` and `reports/` when you run `License_Plate_Detection.ipynb` (**Kernel -> Restart & Run All**) on your vehicle images. Because test images and `haarcascade_russian_plate_number.xml` are not yet present in this repository, the image files will render as soon as the notebook is executed locally.

### 1. All 3 Indian Vehicle Test Images (Original -> Green Box Detection -> Blurred Plate)

| Test Image | Original (Before) | Detected (Green Box) | Blurred Plate (Privacy) | Combined 3-Stage Stack |
|---|---|---|---|---|
| **1. Night Rear BH-Series Plate (`india_01_ciaz_bh_plate_night`)** | ![Before: Ciaz Night](outputs/visualizations/india_01_ciaz_bh_plate_night_before.png) | ![Detected: Ciaz Night](outputs/visualizations/india_01_ciaz_bh_plate_night_after.png) | ![Blurred: Ciaz Night](outputs/visualizations/india_01_ciaz_bh_plate_night_blurred.png) | ![3-Stage: Ciaz Night](outputs/visualizations/india_01_ciaz_bh_plate_night_3stage.png) |
| **2. Daylight Green EV Plate (`india_02_creta_ev_green_plate_daylight`)** | ![Before: Creta EV](outputs/visualizations/india_02_creta_ev_green_plate_daylight_before.png) | ![Detected: Creta EV](outputs/visualizations/india_02_creta_ev_green_plate_daylight_after.png) | ![Blurred: Creta EV](outputs/visualizations/india_02_creta_ev_green_plate_daylight_blurred.png) | ![3-Stage: Creta EV](outputs/visualizations/india_02_creta_ev_green_plate_daylight_3stage.png) |
| **3. Multi-Vehicle Indian Traffic (`india_03_multi_vehicle_traffic_daylight`)** | ![Before: Multi-Vehicle](outputs/visualizations/india_03_multi_vehicle_traffic_daylight_before.png) | ![Detected: Multi-Vehicle](outputs/visualizations/india_03_multi_vehicle_traffic_daylight_after.png) | ![Blurred: Multi-Vehicle](outputs/visualizations/india_03_multi_vehicle_traffic_daylight_blurred.png) | ![3-Stage: Multi-Vehicle](outputs/visualizations/india_03_multi_vehicle_traffic_daylight_3stage.png) |

### 2. Pipeline Stage Comparison: Input -> Preprocessed -> Detected

| Before (Original Vehicle Input) | Intermediate (Selected Preprocessing) | After (Improved Detection + Filtering + NMS) |
|---|---|---|
| ![Before: Original Vehicle Input](outputs/visualizations/sample_before_original.png) | ![Intermediate: Preprocessed Image](outputs/visualizations/sample_after_preprocessed.png) | ![After: Improved Haar Detection](outputs/visualizations/sample_after_improved.png) |

### 3. Baseline vs. Improved Detection Comparison

| Before (Baseline Haar Cascade) | After (Improved Pipeline: Preprocessing + Tuned Params + NMS) |
|---|---|
| ![Before: Baseline Detection](outputs/visualizations/sample_before_baseline.png) | ![After: Improved Detection](outputs/visualizations/sample_after_improved.png) |

### 4. License Plate Extraction & Enhancement (Before vs. After)

| Before Enhancement (Raw Cropped Plate) | After Enhancement (CLAHE / Contrast Normalized Plate) |
|---|---|
| ![Before: Raw Cropped License Plate](outputs/visualizations/sample_after_cropped.png) | ![After: Enhanced License Plate](outputs/visualizations/sample_after_enhanced.png) |

### 5. Preprocessing Grid, Sample Gallery & Analytics Charts

| 9-Panel Preprocessing Comparison | Final Multi-Image Sample Results Gallery |
|---|---|
| ![Preprocessing Technique Comparison Grid](outputs/visualizations/sample_preprocessing_grid.png) | ![Final Sample Results Gallery](reports/Sample_Results.png) |

| Parameter Comparison | Processing Time Comparison |
|---|---|
| ![Haar Cascade Parameter Comparison](outputs/visualizations/parameter_comparison.png) | ![Processing Time Comparison](outputs/visualizations/processing_time_comparison.png) |

### 6. Generated Evaluation & Report Files

- `reports/Sample_Results.png`
- `reports/Project_Report.pdf`
- `evaluation/performance_summary.csv`
- `evaluation/parameter_comparison.csv`
- `evaluation/preprocessing_comparison.csv`
- `evaluation/evaluation_report.json`

*(Quantitative Precision, Recall, F1-Score, Mean IoU, and timing benchmarks are intentionally not hardcoded here and will populate directly from actual test execution.)*

---

## Known Limitations

- **Regional Plate Format Mismatch:** `haarcascade_russian_plate_number.xml` was trained on Russian single-line plates and may miss Indian double-line plates, regional fonts, or yellow/green commercial plates.
- **Perspective & Rotation Sensitivity:** Haar features are axis-aligned and degrade under steep oblique camera angles or rotated plates.
- **No Calibrated Confidence Scores:** Cascade `levelWeights` are uncalibrated stage sums, not probability confidences.
- **Extreme Motion Blur & Occlusion:** Severely blurred or occluded plates break local intensity patterns needed by early cascade stages.

---

## Future Enhancements

- Train a dedicated Indian license plate cascade (or lightweight classical/modern hybrid verifier) on multi-line and single-line local datasets.
- Add perspective deskewing before optional downstream OCR character extraction.
- Extend batch processing to video files with temporal bounding-box smoothing.

---

## Original Repository & Privacy Attribution

- **Original Baseline Attribution:** Preserve the instructor's copyright, authorship, and GitHub repository reference from `baseline/License plate Detection.ipynb` and `haarcascade_russian_plate_number.xml` once added to the project.
- **Privacy & Responsible Usage:** This repository is strictly for authorized educational and Digital Image Processing research. Use only properly licensed or personally authorized images, and enable `visualization.anonymize_plates_for_public_report` in `config/detection_config.json` before publishing sensitive plates.
