"""Professional Matplotlib visualizations, analytical charts, and interactive IPyWidgets dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .acquisition import ImageRecord, bgr_to_rgb, save_image_safe
from .detector import (
    BoundingBox,
    DetectionResult,
    crop_license_plates,
    enhance_license_plate,
    run_detection_pipeline,
)
from .preprocessing import PREPROCESSING_METHODS, apply_preprocessing_method, convert_to_grayscale


def save_figure_safe(fig: plt.Figure, output_path: Path | str, dpi: int = 300) -> Path:
    """Save a Matplotlib figure cleanly at high DPI and create parent directories."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    return target


def render_detections_image(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
    filename: str = "image",
    processing_time_ms: float = 0.0,
    config_name: str = "Baseline",
    thickness: int = 3,
    anonymize_plates: bool = False,
) -> np.ndarray:
    """Draw non-destructive bounding boxes, IDs, coordinates, and metadata banner."""
    canvas = bgr_image.copy()
    img_h, img_w = canvas.shape[:2]

    # Top metadata banner so image labels stay legible
    banner_h = max(32, int(round(img_h * 0.055)))
    annotated = np.zeros((img_h + banner_h, img_w, 3), dtype=np.uint8)
    annotated[:banner_h, :] = (28, 36, 48)
    annotated[banner_h:, :] = canvas

    header_text = (
        f"File: {filename}  |  Plates: {len(detections)}  |  "
        f"Config: {config_name}  |  Time: {processing_time_ms:.2f} ms"
    )
    font_scale = max(0.45, min(0.75, img_w / 1400.0))
    cv2.putText(
        annotated,
        header_text,
        (12, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )

    palette = [
        (0, 220, 110),
        (255, 180, 0),
        (0, 165, 255),
        (255, 90, 180),
    ]

    for idx, box in enumerate(detections, start=1):
        plate_id = box.plate_id if box.plate_id is not None else idx
        color = palette[(plate_id - 1) % len(palette)]
        x1 = max(0, box.x)
        y1 = max(0, box.y) + banner_h
        x2 = min(img_w - 1, box.x2)
        y2 = min(img_h - 1, box.y2) + banner_h

        if anonymize_plates and x2 > x1 and y2 > y1:
            roi = annotated[y1:y2, x1:x2]
            k_w = max(15, (roi.shape[1] // 4) | 1)
            k_h = max(15, (roi.shape[0] // 4) | 1)
            annotated[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k_w, k_h), 0)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(1, int(thickness)))
        label = f"Plate #{plate_id} | {box.w}x{box.h} | ({box.x},{box.y})"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        label_y = y1 - 6 if (y1 - th - 10) >= banner_h else min(annotated.shape[0] - 4, y2 + th + 6)
        bg_top = max(banner_h, label_y - th - 4)
        bg_bottom = min(annotated.shape[0], label_y + baseline + 2)
        bg_right = min(img_w, x1 + tw + 8)
        cv2.rectangle(annotated, (x1, bg_top), (bg_right, bg_bottom), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 20, 25),
            1,
            cv2.LINE_AA,
        )

    return annotated


def render_clean_red_box_image(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
    thickness: int = 5,
    anonymize_plates: bool = False,
) -> np.ndarray:
    """Draw clean, bold red bounding boxes on a copy of the original image without text clutter."""
    canvas = bgr_image.copy()
    img_h, img_w = canvas.shape[:2]
    red_bgr = (0, 0, 255)

    for box in detections:
        x1 = max(0, box.x)
        y1 = max(0, box.y)
        x2 = min(img_w - 1, box.x2)
        y2 = min(img_h - 1, box.y2)

        if anonymize_plates and x2 > x1 and y2 > y1:
            roi = canvas[y1:y2, x1:x2]
            k_w = max(15, (roi.shape[1] // 4) | 1)
            k_h = max(15, (roi.shape[0] // 4) | 1)
            canvas[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k_w, k_h), 0)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), red_bgr, max(2, int(thickness)))

    return canvas


def save_matplotlib_axes_figure(
    image: np.ndarray,
    output_path: Path | str,
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    dpi: int = 200,
) -> Path:
    """Render an image on crisp Matplotlib pixel coordinate axes (0, 100, 200, ...) and save."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    if image.ndim == 2:
        ax.imshow(image, cmap=cmap or "gray")
    else:
        ax.imshow(bgr_to_rgb(image))
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    saved = save_figure_safe(fig, output_path, dpi=dpi)
    plt.close(fig)
    return saved


def render_green_box_image(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
    thickness: int = 5,
) -> np.ndarray:
    """Draw clean, bold green (0, 255, 0) bounding boxes on a copy of the original image."""
    canvas = bgr_image.copy()
    img_h, img_w = canvas.shape[:2]
    green_bgr = (0, 255, 0)

    for box in detections:
        x1 = max(0, box.x)
        y1 = max(0, box.y)
        x2 = min(img_w - 1, box.x2)
        y2 = min(img_h - 1, box.y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), green_bgr, max(2, int(thickness)))

    return canvas


def render_blurred_plate_image(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
) -> np.ndarray:
    """Apply smooth Gaussian blur strictly inside detected plate regions for privacy."""
    canvas = bgr_image.copy()
    img_h, img_w = canvas.shape[:2]

    for box in detections:
        x1 = max(0, box.x)
        y1 = max(0, box.y)
        x2 = min(img_w, box.x2)
        y2 = min(img_h, box.y2)
        if x2 > x1 and y2 > y1:
            roi = canvas[y1:y2, x1:x2]
            k_w = max(25, (roi.shape[1] // 2) | 1)
            k_h = max(25, (roi.shape[0] // 2) | 1)
            canvas[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k_w, k_h), 15)

    return canvas


def save_three_stage_comparison(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
    output_path: Path | str,
    thickness: int = 5,
    dpi: int = 200,
) -> Path:
    """Save vertical 3-panel stack: Original -> Green-Box Detection -> Blurred Plate."""
    green_img = render_green_box_image(bgr_image, detections, thickness=thickness)
    blurred_img = render_blurred_plate_image(bgr_image, detections)

    img_h, img_w = bgr_image.shape[:2]
    aspect = float(img_h) / float(img_w) if img_w > 0 else 0.75
    fig_w = 6.2
    fig_h = max(6.0, min(14.0, fig_w * aspect * 3.05))

    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), facecolor="white")
    panels = [
        (bgr_image, "Original"),
        (green_img, "Detected (Green Box)"),
        (blurred_img, "Blurred Plate"),
    ]
    for ax, (img, _label) in zip(axes, panels):
        ax.imshow(bgr_to_rgb(img))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#111111")
            spine.set_linewidth(1.2)

    fig.subplots_adjust(hspace=0.04, left=0.02, right=0.98, top=0.99, bottom=0.01)
    saved = save_figure_safe(fig, output_path, dpi=dpi)
    plt.close(fig)
    return saved


def plot_original_and_grayscale(
    record: ImageRecord,
    gray: np.ndarray,
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Display original RGB image and grayscale image side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(bgr_to_rgb(record.image_bgr))
    axes[0].set_title(f"Original Image ({record.resolution_str}, {record.channels}ch)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title(f"Grayscale Conversion ({record.resolution_str}, 1ch)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(f"Stage: Grayscale Conversion — {record.filename}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_preprocessing_grid(
    record: ImageRecord,
    variants: Dict[str, np.ndarray],
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot original image alongside grayscale and all 7 preprocessing filters in a 3x3 grid."""
    titles = [
        ("original", "1. Original (RGB)"),
        ("grayscale", "2. Grayscale"),
        ("gaussian", "3. Gaussian Blur"),
        ("median", "4. Median Filter"),
        ("bilateral", "5. Bilateral Filter"),
        ("hist_eq", "6. Histogram Equalization"),
        ("clahe", "7. CLAHE"),
        ("gamma", "8. Gamma Correction"),
        ("sharpened", "9. Sharpened (Unsharp Mask)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, (key, title) in zip(axes.flat, titles):
        if key == "original":
            ax.imshow(bgr_to_rgb(record.image_bgr))
        else:
            img = variants.get(key)
            if img is not None:
                ax.imshow(img, cmap="gray")
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Preprocessing Technique Comparison — {record.filename}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_detection_comparison_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    left_title: str,
    right_title: str,
    suptitle: str,
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot two detection views side by side (Baseline vs Improved, or Raw vs Filtered)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].imshow(bgr_to_rgb(left_bgr))
    axes[0].set_title(left_title, fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(bgr_to_rgb(right_bgr))
    axes[1].set_title(right_title, fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_cropped_plates_gallery(
    crops: Sequence[Dict[str, Any]],
    filename: str,
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Display all cropped license plates from an image in an organized gallery."""
    if not crops:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.text(0.5, 0.5, f"No license plates cropped for {filename}", ha="center", va="center", fontsize=11)
        ax.axis("off")
        if output_path:
            save_figure_safe(fig, output_path, dpi=dpi)
        return fig

    n = len(crops)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 2.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, crop_info in zip(axes_arr, crops):
        ax.imshow(bgr_to_rgb(crop_info["crop_bgr"]))
        ax.set_title(
            f"Plate #{crop_info['plate_id']} ({crop_info['width']}x{crop_info['height']})",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    for ax in axes_arr[len(crops) :]:
        ax.axis("off")

    fig.suptitle(f"Extracted License Plates — {filename}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_plate_enhancement_variants(
    crop_bgr: np.ndarray,
    variants: Dict[str, np.ndarray],
    title_prefix: str = "Plate #1",
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Visualize the original crop alongside all 9 enhanced digital image processing variants."""
    ordered = [
        ("original", "Original Crop (RGB)"),
        ("grayscale", "Grayscale"),
        ("contrast_stretched", "Contrast Stretched"),
        ("clahe", "CLAHE"),
        ("denoised", "Bilateral Denoised"),
        ("sharpened", "Sharpened"),
        ("otsu_threshold", "Otsu Threshold"),
        ("adaptive_threshold", "Adaptive Threshold"),
        ("morph_open", "Morphological Opening"),
        ("morph_close", "Morphological Closing"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for ax, (key, label) in zip(axes.flat, ordered):
        if key == "original":
            ax.imshow(bgr_to_rgb(crop_bgr))
        else:
            ax.imshow(variants[key], cmap="gray")
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"License Plate Enhancement Pipeline — {title_prefix}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_sample_results_gallery(
    gallery_items: Sequence[Tuple[str, np.ndarray]],
    output_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Create a multi-image summary gallery (reports/Sample_Results.png)."""
    if not gallery_items:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No processed detection results available.", ha="center", va="center")
        ax.axis("off")
        if output_path:
            save_figure_safe(fig, output_path, dpi=dpi)
        return fig

    n = len(gallery_items)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.0 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (title, bgr_img) in zip(axes_arr, gallery_items):
        ax.imshow(bgr_to_rgb(bgr_img))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    for ax in axes_arr[n:]:
        ax.axis("off")

    fig.suptitle("Final License Plate Detection Sample Results Gallery", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if output_path:
        save_figure_safe(fig, output_path, dpi=dpi)
    return fig


def plot_analytics_suite(
    baseline_summary: Dict[str, Any],
    improved_summary: Dict[str, Any],
    param_df: pd.DataFrame,
    preproc_df: pd.DataFrame,
    improved_per_image_df: pd.DataFrame,
    output_dir: Path | str,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Generate analytical charts from genuine experimental results and save to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    # 1. Processing time comparison (always available)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["Baseline Prep", "Baseline Detect", "Improved Prep", "Improved Detect"]
    means = [
        baseline_summary["preprocessing_timing"]["mean_ms"],
        baseline_summary["detection_timing"]["mean_ms"],
        improved_summary["preprocessing_timing"]["mean_ms"],
        improved_summary["detection_timing"]["mean_ms"],
    ]
    bars = ax.bar(labels, means, color=["#64748b", "#3b82f6", "#10b981", "#059669"])
    ax.set_ylabel("Mean Time (ms)")
    ax.set_title("Processing Time Comparison: Baseline vs Improved", fontweight="bold")
    ax.bar_label(bars, fmt="%.2f")
    fig.tight_layout()
    saved["processing_time_comparison"] = save_figure_safe(fig, out / "processing_time_comparison.png", dpi=dpi)
    plt.close(fig)

    # 2. Parameter comparison chart
    if not param_df.empty:
        fig, ax1 = plt.subplots(figsize=(10, 5))
        x = np.arange(len(param_df))
        if param_df["f1_score"].notna().any():
            w = 0.25
            ax1.bar(x - w, param_df["precision"].fillna(0), w, label="Precision", color="#2563eb")
            ax1.bar(x, param_df["recall"].fillna(0), w, label="Recall", color="#16a34a")
            ax1.bar(x + w, param_df["f1_score"].fillna(0), w, label="F1-Score", color="#ea580c")
            ax1.set_ylabel("Score (0 - 1)")
            ax1.set_ylim(0, 1.1)
        else:
            ax1.bar(x, param_df["total_detected_boxes"], 0.45, label="Total Detections", color="#2563eb")
            ax1.set_ylabel("Detected Boxes")

        ax1.set_xticks(x)
        ax1.set_xticklabels(param_df["configuration"])
        ax1.set_title("Haar Cascade Parameter Configuration Comparison", fontweight="bold")
        ax2 = ax1.twinx()
        ax2.plot(x, param_df["avg_detection_ms"], color="#111827", marker="o", linewidth=2, label="Avg Time (ms)")
        ax2.set_ylabel("Avg Detection Time (ms)")
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")
        fig.tight_layout()
        saved["parameter_comparison"] = save_figure_safe(fig, out / "parameter_comparison.png", dpi=dpi)
        plt.close(fig)

    # 3. Preprocessing comparison chart
    if not preproc_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(preproc_df))
        if preproc_df["f1_score"].notna().any():
            ax.bar(x, preproc_df["f1_score"].fillna(0), color="#0ea5e9")
            ax.set_ylabel("F1-Score")
            ax.set_ylim(0, 1.1)
        else:
            ax.bar(x, preproc_df["total_detected_boxes"], color="#0ea5e9")
            ax.set_ylabel("Detected Boxes")
        ax.set_xticks(x)
        ax.set_xticklabels(preproc_df["preprocessing_method"], rotation=25, ha="right")
        ax.set_title("Preprocessing Method Comparison", fontweight="bold")
        fig.tight_layout()
        saved["preprocessing_comparison"] = save_figure_safe(fig, out / "preprocessing_comparison.png", dpi=dpi)
        plt.close(fig)

    # Supervised charts only when ground-truth annotations are available
    if baseline_summary.get("annotations_available") and improved_summary.get("annotations_available"):
        # 4. Baseline vs Improved Precision / Recall / F1
        fig, ax = plt.subplots(figsize=(8, 4.8))
        metrics = ["Precision", "Recall", "F1-Score", "Mean IoU"]
        b_vals = [
            baseline_summary["precision"],
            baseline_summary["recall"],
            baseline_summary["f1_score"],
            baseline_summary["mean_iou"],
        ]
        i_vals = [
            improved_summary["precision"],
            improved_summary["recall"],
            improved_summary["f1_score"],
            improved_summary["mean_iou"],
        ]
        x = np.arange(len(metrics))
        b1 = ax.bar(x - 0.18, b_vals, 0.35, label="Baseline", color="#64748b")
        b2 = ax.bar(x + 0.18, i_vals, 0.35, label="Improved", color="#16a34a")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.set_title("Baseline vs Improved Quantitative Metrics", fontweight="bold")
        ax.bar_label(b1, fmt="%.3f", fontsize=8)
        ax.bar_label(b2, fmt="%.3f", fontsize=8)
        ax.legend()
        fig.tight_layout()
        saved["baseline_vs_improved_metrics"] = save_figure_safe(fig, out / "baseline_vs_improved_metrics.png", dpi=dpi)
        plt.close(fig)

        # 5. TP / FP / FN comparison
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        cats = ["True Positives", "False Positives", "False Negatives"]
        b_cnt = [baseline_summary["tp"], baseline_summary["fp"], baseline_summary["fn"]]
        i_cnt = [improved_summary["tp"], improved_summary["fp"], improved_summary["fn"]]
        x = np.arange(len(cats))
        c1 = ax.bar(x - 0.18, b_cnt, 0.35, label="Baseline", color="#94a3b8")
        c2 = ax.bar(x + 0.18, i_cnt, 0.35, label="Improved", color="#0284c7")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel("Count")
        ax.set_title("TP, FP, and FN Comparison", fontweight="bold")
        ax.bar_label(c1)
        ax.bar_label(c2)
        ax.legend()
        fig.tight_layout()
        saved["tp_fp_fn_comparison"] = save_figure_safe(fig, out / "tp_fp_fn_comparison.png", dpi=dpi)
        plt.close(fig)

        # 6. IoU distribution
        ious = improved_summary.get("matched_ious", [])
        if ious:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            ax.hist(ious, bins=10, range=(0.5, 1.0), color="#10b981", edgecolor="black")
            ax.set_xlabel("Intersection over Union (IoU)")
            ax.set_ylabel("Matched Detections")
            ax.set_title("Matched Detection IoU Distribution (Improved)", fontweight="bold")
            fig.tight_layout()
            saved["iou_distribution"] = save_figure_safe(fig, out / "iou_distribution.png", dpi=dpi)
            plt.close(fig)

        # 7. Lighting condition breakdown & image-wise performance
        if not improved_per_image_df.empty and improved_per_image_df["tp"].notna().any():
            grouped = improved_per_image_df.groupby("lighting_condition")[["tp", "fp", "fn"]].sum()
            fig, ax = plt.subplots(figsize=(9, 4.5))
            grouped.plot(kind="bar", ax=ax, color=["#16a34a", "#ef4444", "#f59e0b"])
            ax.set_ylabel("Count")
            ax.set_title("Detection Performance by Lighting Condition", fontweight="bold")
            plt.xticks(rotation=25, ha="right")
            fig.tight_layout()
            saved["lighting_performance"] = save_figure_safe(fig, out / "lighting_performance.png", dpi=dpi)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(11, 4.8))
            ix = np.arange(len(improved_per_image_df))
            ax.bar(ix, improved_per_image_df["tp"].fillna(0), label="TP", color="#16a34a")
            ax.bar(ix, improved_per_image_df["fp"].fillna(0), bottom=improved_per_image_df["tp"].fillna(0), label="FP", color="#ef4444")
            ax.set_xticks(ix)
            ax.set_xticklabels(improved_per_image_df["image_filename"], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Box Count")
            ax.set_title("Image-Wise Detection Performance (TP vs FP)", fontweight="bold")
            ax.legend()
            fig.tight_layout()
            saved["image_wise_performance"] = save_figure_safe(fig, out / "image_wise_performance.png", dpi=dpi)
            plt.close(fig)

    return saved


def run_static_dashboard_fallback(
    image_records: Sequence[ImageRecord],
    cascade: cv2.CascadeClassifier,
    config: Dict[str, Any],
    preprocessing_method: str = "clahe",
    param_config_name: str = "Baseline",
) -> None:
    """Fallback static preview when IPyWidgets is not installed."""
    if not image_records:
        print("No input images available to preview.")
        return

    rec = image_records[0]
    res, _gray, prep = run_detection_pipeline(
        rec.image_bgr,
        cascade=cascade,
        config=config,
        filename=rec.filename,
        preprocessing_method=preprocessing_method,
        param_config_name=param_config_name,
        quality_metrics=rec.quality,
    )
    rendered = render_detections_image(
        rec.image_bgr,
        res.final_detections,
        filename=rec.filename,
        processing_time_ms=res.total_time_ms,
        config_name=f"{param_config_name}/{res.resolved_preprocessing}",
    )
    crops = crop_license_plates(rec.image_bgr, res.final_detections)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(bgr_to_rgb(rec.image_bgr))
    axes[0].set_title(f"Original: {rec.filename}")
    axes[0].axis("off")

    axes[1].imshow(prep, cmap="gray")
    axes[1].set_title(f"Preprocessed ({res.resolved_preprocessing})")
    axes[1].axis("off")

    axes[2].imshow(bgr_to_rgb(rendered))
    axes[2].set_title(f"Detected ({len(res.final_detections)} plates)")
    axes[2].axis("off")
    plt.tight_layout()
    plt.show()

    if crops:
        plot_cropped_plates_gallery(crops, rec.filename)
        plt.show()


def build_interactive_dashboard(
    image_records: Sequence[ImageRecord],
    cascade: Optional[cv2.CascadeClassifier],
    config: Dict[str, Any],
    outputs_dir: Path | str,
):
    """Create an interactive IPyWidgets control panel; fall back gracefully if unavailable."""
    if cascade is None or cascade.empty():
        print("Cannot launch interactive dashboard: Haar Cascade classifier is not loaded.")
        return None
    if not image_records:
        print("Cannot launch interactive dashboard: no input images loaded.")
        return None

    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError:
        print("ipywidgets is unavailable; running static dashboard fallback.")
        run_static_dashboard_fallback(image_records, cascade, config)
        return None

    rec_map = {rec.filename: rec for rec in image_records}
    out_root = Path(outputs_dir)

    img_dd = widgets.Dropdown(options=list(rec_map.keys()), description="Image:")
    prep_dd = widgets.Dropdown(options=list(PREPROCESSING_METHODS), value="clahe", description="Preproc:")
    sf_slider = widgets.FloatSlider(value=1.05, min=1.01, max=1.40, step=0.01, description="scaleFactor:")
    mn_slider = widgets.IntSlider(value=4, min=1, max=12, step=1, description="minNeighbors:")
    min_w_slider = widgets.IntSlider(value=30, min=10, max=150, step=5, description="minWidth:")
    min_h_slider = widgets.IntSlider(value=10, min=5, max=80, step=5, description="minHeight:")
    ar_chk = widgets.Checkbox(value=True, description="Aspect Ratio Filter")
    ar_range = widgets.FloatRangeSlider(value=[1.5, 6.5], min=1.0, max=10.0, step=0.1, description="AR Range:")
    nms_slider = widgets.FloatSlider(value=0.35, min=0.10, max=0.90, step=0.05, description="NMS IoU:")
    thick_slider = widgets.IntSlider(value=3, min=1, max=8, step=1, description="Box Thick:")
    detect_btn = widgets.Button(description="Run Detection", button_style="primary")
    save_btn = widgets.Button(description="Save Outputs", button_style="success")
    output_area = widgets.Output()

    last_state: Dict[str, Any] = {}

    def _run(_=None):
        with output_area:
            clear_output(wait=True)
            rec = rec_map[img_dd.value]
            custom_cfg = dict(config)
            custom_cfg["parameter_configurations"] = {
                "Interactive": {
                    "scale_factor": sf_slider.value,
                    "min_neighbors": mn_slider.value,
                    "min_size": [min_w_slider.value, min_h_slider.value],
                    "max_size": None,
                }
            }
            custom_cfg["geometric_filter"] = {
                **config.get("geometric_filter", {}),
                "enabled": ar_chk.value,
                "min_aspect_ratio": ar_range.value[0],
                "max_aspect_ratio": ar_range.value[1],
            }
            custom_cfg["nms"] = {"enabled": True, "iou_threshold": nms_slider.value}

            res, _g, prep = run_detection_pipeline(
                rec.image_bgr,
                cascade=cascade,
                config=custom_cfg,
                filename=rec.filename,
                preprocessing_method=prep_dd.value,
                param_config_name="Interactive",
                apply_geometric_filter=ar_chk.value,
                quality_metrics=rec.quality,
            )
            rendered = render_detections_image(
                rec.image_bgr,
                res.final_detections,
                filename=rec.filename,
                processing_time_ms=res.total_time_ms,
                config_name=f"Interactive/{res.resolved_preprocessing}",
                thickness=thick_slider.value,
            )
            crops = crop_license_plates(rec.image_bgr, res.final_detections)
            last_state.update({"rec": rec, "res": res, "prep": prep, "rendered": rendered, "crops": crops})

            fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
            axes[0].imshow(bgr_to_rgb(rec.image_bgr))
            axes[0].set_title(f"Original ({rec.resolution_str})")
            axes[0].axis("off")

            axes[1].imshow(prep, cmap="gray")
            axes[1].set_title(f"Preprocessed: {res.resolved_preprocessing}")
            axes[1].axis("off")

            axes[2].imshow(bgr_to_rgb(rendered))
            axes[2].set_title(f"Detections: {len(res.final_detections)} | {res.total_time_ms:.2f} ms")
            axes[2].axis("off")
            plt.tight_layout()
            plt.show()

            if crops:
                plot_cropped_plates_gallery(crops, rec.filename)
                plt.show()

    def _save(_=None):
        if not last_state:
            _run()
        rec: ImageRecord = last_state["rec"]
        save_image_safe(last_state["prep"], out_root / "preprocessed" / f"{rec.stem}_interactive.png")
        save_image_safe(last_state["rendered"], out_root / "improved_detected" / f"{rec.stem}_interactive.png")
        for c in last_state["crops"]:
            save_image_safe(c["crop_bgr"], out_root / "cropped" / f"{rec.stem}_interactive_plate_{c['plate_id']}.png")
        with output_area:
            print(f"Saved interactive outputs for {rec.filename} into {out_root}")

    detect_btn.on_click(_run)
    save_btn.on_click(_save)

    controls = widgets.VBox(
        [
            widgets.HBox([img_dd, prep_dd, sf_slider, mn_slider]),
            widgets.HBox([min_w_slider, min_h_slider, ar_chk, ar_range]),
            widgets.HBox([nms_slider, thick_slider, detect_btn, save_btn]),
            output_area,
        ]
    )
    display(controls)
    _run()
    return controls
