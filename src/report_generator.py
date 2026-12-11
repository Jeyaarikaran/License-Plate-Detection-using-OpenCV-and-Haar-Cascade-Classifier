"""Single-page A4 academic PDF report generator grounded strictly in actual execution outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .acquisition import bgr_to_rgb


def _load_bgr_safe(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)


def generate_one_page_report(
    project_root: Path | str,
    config: Dict[str, Any],
    output_pdf_path: Path | str | None = None,
) -> Path:
    """Render an exact single-page A4 PDF academic report from genuine evaluation outputs.

    Raises RuntimeError if evaluation_report.json is missing so placeholder metrics are never emitted.
    """
    root = Path(project_root).resolve()
    eval_report_path = root / config["paths"]["evaluation_dir"] / "evaluation_report.json"
    if not eval_report_path.is_file():
        raise RuntimeError(
            f"Cannot generate Project_Report.pdf: {eval_report_path} not found. "
            "Run the complete notebook pipeline on genuine test images first."
        )

    with eval_report_path.open("r", encoding="utf-8") as fh:
        report: Dict[str, Any] = json.load(fh)

    pdf_path = (
        Path(output_pdf_path).resolve()
        if output_pdf_path
        else (root / config["paths"]["reports_dir"] / "Project_Report.pdf")
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    proj = config.get("project", {})
    baseline = report.get("baseline_summary", {})
    improved = report.get("improved_summary", {})
    selected = report.get("selected_configuration", {})

    # Locate genuine sample images (original, improved detected, cropped)
    test_dir = root / config["paths"]["test_images_dir"]
    det_dir = root / config["paths"]["outputs_dir"] / "improved_detected"
    crop_dir = root / config["paths"]["outputs_dir"] / "cropped"

    sample_orig = None
    sample_det = None
    sample_crop = None
    fallback_pair = None
    for det_file in sorted(det_dir.glob("*.*")):
        stem = det_file.stem.replace("_improved", "")
        orig_matches = list(test_dir.glob(f"{stem}.*"))
        crop_matches = sorted(crop_dir.glob(f"{stem}_plate_*.*"))
        if orig_matches and det_file.is_file():
            if fallback_pair is None:
                fallback_pair = (orig_matches[0], det_file)
            if crop_matches:
                sample_orig = _load_bgr_safe(orig_matches[0])
                sample_det = _load_bgr_safe(det_file)
                sample_crop = _load_bgr_safe(crop_matches[0])
                break

    if sample_orig is None and fallback_pair is not None:
        sample_orig = _load_bgr_safe(fallback_pair[0])
        sample_det = _load_bgr_safe(fallback_pair[1])

    # Exact A4 portrait figure (8.27 x 11.69 inches)
    fig = plt.figure(figsize=(8.27, 11.69), dpi=300, facecolor="white")

    # Header band
    fig.text(
        0.5,
        0.962,
        proj.get("title", "Advanced Vehicle License Plate Detection Using OpenCV and Haar Cascade"),
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.935,
        (
            f"Student: {proj.get('student_name', 'JEYAARIKARAN P')}  |  "
            f"Department: {proj.get('department', 'Artificial Intelligence and Machine Learning')}  |  "
            f"{proj.get('institution', 'Saveetha Engineering College')} ({proj.get('subject', 'Digital Image Processing')})"
        ),
        ha="center",
        va="top",
        fontsize=7.8,
        color="#334155",
    )

    # Divider line
    line_ax = fig.add_axes([0.05, 0.918, 0.90, 0.002])
    line_ax.axhline(0.5, color="#1e40af", linewidth=1.5)
    line_ax.axis("off")

    # Aim & Methodology (Top Left)
    aim_text = (
        "1. AIM & OBJECTIVE\n"
        "Develop a modular, reproducible Vehicle License Plate Detection system using OpenCV, "
        "Haar Cascade (haarcascade_russian_plate_number.xml), and digital image processing techniques "
        "that improves upon the baseline notebook without replacing Haar Cascade.\n\n"
        "2. SYSTEM PIPELINE & IMPROVEMENTS\n"
        "Input Validation -> Quality Analysis -> Grayscale -> Adaptive Preprocessing "
        "(Gaussian, Median, Bilateral, HistEq, CLAHE, Gamma, Sharpening) -> Multi-Scale Haar "
        "Detection -> Geometric Filtering (size/aspect-ratio/area) -> IoU NMS -> "
        "Cropping & Plate Enhancement (CLAHE, Otsu/Adaptive Threshold, Morphology).\n"
        f"Selected Config: {selected.get('parameter_config', 'N/A')} | "
        f"Preprocessing: {selected.get('preprocessing_method', 'N/A')}"
    )
    fig.text(0.05, 0.905, aim_text, ha="left", va="top", fontsize=7.6, color="#1e293b", wrap=True)

    # Metrics Table (Middle)
    def _fmt(val: Any) -> str:
        if val is None:
            return "N/A (Unannotated)"
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    table_ax = fig.add_axes([0.05, 0.56, 0.90, 0.16])
    table_ax.axis("off")
    table_ax.set_title("3. ACTUAL EXPERIMENTAL RESULTS (TEST SPLIT)", loc="left", fontsize=9, fontweight="bold", color="#0f172a")

    col_labels = ["Metric", "Baseline", "Improved"]
    rows_data: List[List[str]] = [
        ["Images Evaluated / Boxes Detected", f"{baseline.get('total_images', 0)} / {baseline.get('total_detected_boxes', 0)}", f"{improved.get('total_images', 0)} / {improved.get('total_detected_boxes', 0)}"],
        ["True Positives / False Positives / False Negatives", f"{_fmt(baseline.get('tp'))} / {_fmt(baseline.get('fp'))} / {_fmt(baseline.get('fn'))}", f"{_fmt(improved.get('tp'))} / {_fmt(improved.get('fp'))} / {_fmt(improved.get('fn'))}"],
        ["Precision / Recall / F1-Score", f"{_fmt(baseline.get('precision'))} / {_fmt(baseline.get('recall'))} / {_fmt(baseline.get('f1_score'))}", f"{_fmt(improved.get('precision'))} / {_fmt(improved.get('recall'))} / {_fmt(improved.get('f1_score'))}"],
        ["Mean IoU (Matched >= 0.50)", _fmt(baseline.get("mean_iou")), _fmt(improved.get("mean_iou"))],
        ["Mean Detection Time (ms)", _fmt(baseline.get("detection_timing", {}).get("mean_ms")), _fmt(improved.get("detection_timing", {}).get("mean_ms"))],
        ["Mean Total Time (ms)", _fmt(baseline.get("total_timing", {}).get("mean_ms")), _fmt(improved.get("total_timing", {}).get("mean_ms"))],
    ]
    tbl = table_ax.table(cellText=rows_data, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1.0, 1.35)

    # Sample Visuals (Lower-Middle)
    fig.text(0.05, 0.53, "4. SAMPLE PIPELINE OUTPUTS (ORIGINAL -> IMPROVED DETECTION -> CROPPED PLATE)", fontsize=9, fontweight="bold", color="#0f172a")
    panels = [
        ([0.05, 0.27, 0.28, 0.23], sample_orig, "Original Input"),
        ([0.36, 0.27, 0.28, 0.23], sample_det, "Improved Detection"),
        ([0.67, 0.27, 0.28, 0.23], sample_crop, "Cropped Plate"),
    ]
    for rect, img, title in panels:
        ax = fig.add_axes(rect)
        if img is not None:
            ax.imshow(bgr_to_rgb(img))
        else:
            ax.text(0.5, 0.5, "Image Unavailable", ha="center", va="center", fontsize=7.5)
        ax.set_title(title, fontsize=8, fontweight="bold")
        ax.axis("off")

    # Limitations & Conclusion (Bottom)
    footer_text = (
        "5. LIMITATIONS\n"
        "• haarcascade_russian_plate_number.xml is trained on Russian single-line plates and has lower generalization on "
        "multi-line Indian plates, extreme perspective tilt, heavy motion blur, and severe occlusion.\n"
        "• Haar cascades operate on axis-aligned rectangular features and do not output calibrated confidence probabilities.\n\n"
        "6. CONCLUSION\n"
        "Combining image quality analysis, targeted preprocessing, validation-driven parameter selection, geometric aspect-ratio "
        "filtering, and IoU-based NMS provides a transparent, CPU-efficient classical computer vision pipeline with measurable "
        "trade-offs between sensitivity, false positives, and execution latency."
    )
    fig.text(0.05, 0.23, footer_text, ha="left", va="top", fontsize=7.6, color="#1e293b", wrap=True)

    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, dpi=300)
    plt.close(fig)
    return pdf_path
