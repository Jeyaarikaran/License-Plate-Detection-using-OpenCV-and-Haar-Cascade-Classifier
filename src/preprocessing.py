"""Grayscale conversion and digital image preprocessing techniques."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .acquisition import ImageQualityMetrics, analyze_image_quality


PREPROCESSING_METHODS = (
    "grayscale",
    "gaussian",
    "median",
    "bilateral",
    "hist_eq",
    "clahe",
    "gamma",
    "sharpened",
    "adaptive",
)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to single-channel uint8 grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Cannot convert an empty image to grayscale.")
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def _ensure_odd_positive(value: int, name: str) -> int:
    k = int(value)
    if k < 1 or k % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {value}.")
    return k


def apply_gaussian_blur(
    gray: np.ndarray,
    kernel_size: Tuple[int, int] = (5, 5),
    sigma: float = 0.0,
) -> np.ndarray:
    """Smooth high-frequency noise using a Gaussian kernel."""
    kx = _ensure_odd_positive(kernel_size[0], "kernel_size[0]")
    ky = _ensure_odd_positive(kernel_size[1], "kernel_size[1]")
    return cv2.GaussianBlur(gray, (kx, ky), float(sigma))


def apply_median_filter(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Suppress salt-and-pepper / impulse noise while preserving step edges."""
    k = _ensure_odd_positive(kernel_size, "median kernel_size")
    if k < 3:
        k = 3
    return cv2.medianBlur(gray, k)


def apply_bilateral_filter(
    gray: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Smooth flat regions while preserving sharp character and plate borders."""
    if int(d) <= 0:
        raise ValueError(f"Bilateral filter diameter d must be > 0, got {d}.")
    return cv2.bilateralFilter(gray, int(d), float(sigma_color), float(sigma_space))


def apply_histogram_equalization(gray: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to stretch intensity dynamic range."""
    if gray.ndim != 2:
        gray = convert_to_grayscale(gray)
    return cv2.equalizeHist(gray)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization for uneven lighting."""
    if gray.ndim != 2:
        gray = convert_to_grayscale(gray)
    if float(clip_limit) <= 0:
        raise ValueError(f"CLAHE clip_limit must be > 0, got {clip_limit}.")
    tx, ty = int(tile_grid_size[0]), int(tile_grid_size[1])
    if tx <= 0 or ty <= 0:
        raise ValueError(f"CLAHE tile_grid_size must be positive, got {tile_grid_size}.")
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tx, ty))
    return clahe.apply(gray)


def apply_gamma_correction(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Adjust image luminance nonlinearly via power-law gamma mapping."""
    g = float(gamma)
    if g <= 0:
        raise ValueError(f"Gamma must be > 0, got {gamma}.")
    table = np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(gray, table)


def apply_sharpening(
    gray: np.ndarray,
    method: str = "unsharp_mask",
    alpha: float = 1.5,
    beta: float = -0.5,
    gaussian_kernel: Tuple[int, int] = (5, 5),
) -> np.ndarray:
    """Enhance plate boundaries via unsharp masking or a 3x3 sharpening kernel."""
    if method == "unsharp_mask":
        blurred = apply_gaussian_blur(gray, kernel_size=gaussian_kernel, sigma=0.0)
        return cv2.addWeighted(gray, float(alpha), blurred, float(beta), 0.0)
    if method == "kernel":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(gray, -1, kernel)
    raise ValueError(f"Unknown sharpening method '{method}'. Expected 'unsharp_mask' or 'kernel'.")


def propose_adaptive_preprocessing(
    quality: ImageQualityMetrics,
    config: Dict[str, Any] | None = None,
) -> Tuple[str, str]:
    """Select an appropriate preprocessing strategy from measured image properties.

    Returns:
        (recommended_method_name, human_readable_rationale)
    """
    if quality.brightness_label == "dark" or quality.brightness_label == "bright":
        if quality.contrast_label == "low_contrast":
            return (
                "clahe",
                f"{quality.brightness_label} exposure & low contrast -> CLAHE local contrast normalization",
            )
        return (
            "gamma",
            f"{quality.brightness_label} exposure (mean={quality.mean_brightness:.1f}) -> Gamma correction",
        )

    if quality.contrast_label == "low_contrast":
        return (
            "clahe",
            f"Low contrast (std={quality.contrast_std:.1f}) -> CLAHE contrast enhancement",
        )

    if quality.noise_label == "noisy":
        return (
            "bilateral",
            f"Elevated noise (MAD={quality.noise_estimate_mad:.1f}) -> Edge-preserving bilateral filter",
        )

    if quality.sharpness_label == "blurry":
        return (
            "sharpened",
            f"Soft edges (Laplacian var={quality.sharpness_laplacian_var:.1f}) -> Unsharp masking",
        )

    return (
        "grayscale",
        "Balanced exposure, contrast, and sharpness -> Raw grayscale (minimal distortion)",
    )


def apply_preprocessing_method(
    gray_image: np.ndarray,
    method_name: str,
    config: Dict[str, Any] | None = None,
    quality_metrics: Optional[ImageQualityMetrics] = None,
) -> Tuple[np.ndarray, str]:
    """Apply a named preprocessing method to a grayscale image.

    Returns:
        (processed_gray_image, resolved_method_label)
    """
    gray = convert_to_grayscale(gray_image)
    prep_cfg = (config or {}).get("preprocessing", {})
    key = method_name.strip().lower()

    if key == "grayscale":
        return gray, "grayscale"

    if key == "gaussian":
        k = tuple(prep_cfg.get("gaussian_kernel", [5, 5]))
        s = float(prep_cfg.get("gaussian_sigma", 0.0))
        return apply_gaussian_blur(gray, (k[0], k[1]), s), "gaussian"

    if key == "median":
        k = int(prep_cfg.get("median_kernel", 5))
        return apply_median_filter(gray, k), "median"

    if key == "bilateral":
        return (
            apply_bilateral_filter(
                gray,
                d=int(prep_cfg.get("bilateral_d", 9)),
                sigma_color=float(prep_cfg.get("bilateral_sigma_color", 75.0)),
                sigma_space=float(prep_cfg.get("bilateral_sigma_space", 75.0)),
            ),
            "bilateral",
        )

    if key == "hist_eq":
        return apply_histogram_equalization(gray), "hist_eq"

    if key == "clahe":
        grid = tuple(prep_cfg.get("clahe_tile_grid_size", [8, 8]))
        return (
            apply_clahe(
                gray,
                clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
                tile_grid_size=(grid[0], grid[1]),
            ),
            "clahe",
        )

    if key == "gamma":
        qm = quality_metrics or analyze_image_quality(gray, prep_cfg.get("quality_thresholds"))
        if qm.brightness_label == "bright":
            gamma_val = float(prep_cfg.get("gamma_bright", 1.6))
        elif qm.brightness_label == "dark":
            gamma_val = float(prep_cfg.get("gamma_dark", 0.6))
        else:
            gamma_val = 0.85 if qm.mean_brightness < 128.0 else 1.15
        return apply_gamma_correction(gray, gamma_val), f"gamma ({gamma_val:.2f})"

    if key == "sharpened":
        sharp_cfg = prep_cfg.get("sharpening", {})
        gk = tuple(sharp_cfg.get("gaussian_kernel", [5, 5]))
        return (
            apply_sharpening(
                gray,
                method=str(sharp_cfg.get("method", "unsharp_mask")),
                alpha=float(sharp_cfg.get("alpha", 1.5)),
                beta=float(sharp_cfg.get("beta", -0.5)),
                gaussian_kernel=(gk[0], gk[1]),
            ),
            "sharpened",
        )

    if key == "adaptive":
        qm = quality_metrics or analyze_image_quality(gray, prep_cfg.get("quality_thresholds"))
        chosen, _ = propose_adaptive_preprocessing(qm, config)
        processed, label = apply_preprocessing_method(gray, chosen, config, qm)
        return processed, f"adaptive->{label}"

    raise ValueError(
        f"Unsupported preprocessing method '{method_name}'. "
        f"Choose from: {PREPROCESSING_METHODS}"
    )


def generate_all_preprocessing_variants(
    gray_image: np.ndarray,
    config: Dict[str, Any] | None = None,
    quality_metrics: Optional[ImageQualityMetrics] = None,
) -> Dict[str, np.ndarray]:
    """Generate every preprocessing variant for side-by-side comparison."""
    gray = convert_to_grayscale(gray_image)
    variants: Dict[str, np.ndarray] = {}
    for method in PREPROCESSING_METHODS:
        if method == "adaptive":
            continue
        img, _ = apply_preprocessing_method(gray, method, config, quality_metrics)
        variants[method] = img
    return variants
