"""Image acquisition, validation, quality analysis, and safe I/O utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Quantitative image quality descriptors used for adaptive preprocessing."""

    mean_brightness: float
    contrast_std: float
    sharpness_laplacian_var: float
    noise_estimate_mad: float
    brightness_label: str
    contrast_label: str
    sharpness_label: str
    noise_label: str


@dataclass
class ImageRecord:
    """Validated input vehicle image and associated metadata."""

    path: Path
    filename: str
    stem: str
    image_bgr: np.ndarray
    width: int
    height: int
    channels: int
    resolution_str: str
    file_size_kb: float
    quality: Optional[ImageQualityMetrics] = None


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or BGRA/grayscale) image safely to RGB for Matplotlib display."""
    if image is None or image.size == 0:
        raise ValueError("Cannot convert an empty image to RGB.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def discover_images(
    directory: Path | str,
    supported_extensions: Iterable[str] = DEFAULT_SUPPORTED_EXTENSIONS,
) -> Tuple[List[Path], List[Path]]:
    """Discover supported image files and report unsupported files in a directory.

    Returns:
        (valid_extension_paths, unsupported_paths) sorted deterministically by filename.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {dir_path}")

    ext_set = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in supported_extensions}
    supported: List[Path] = []
    unsupported: List[Path] = []

    for entry in sorted(dir_path.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if entry.name.startswith(".") or entry.name.lower() == "readme.md":
            continue
        if entry.suffix.lower() in ext_set:
            supported.append(entry)
        else:
            unsupported.append(entry)

    return supported, unsupported


def analyze_image_quality(
    image: np.ndarray,
    thresholds: dict | None = None,
) -> ImageQualityMetrics:
    """Compute brightness, contrast, Laplacian sharpness, and MAD noise estimate."""
    if image is None or image.size == 0:
        raise ValueError("Cannot analyze quality of an empty image.")

    gray = (
        image
        if image.ndim == 2
        else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    )

    thresh = thresholds or {}
    low_bright = float(thresh.get("low_brightness_mean", 75.0))
    high_bright = float(thresh.get("high_brightness_mean", 185.0))
    low_contrast = float(thresh.get("low_contrast_std", 35.0))
    low_sharp = float(thresh.get("low_sharpness_laplacian_var", 120.0))
    high_noise = float(thresh.get("high_noise_mad", 8.0))

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    sharpness_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Median Absolute Deviation of high-pass residual approximates Gaussian noise sigma
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray.astype(np.float32) - blurred.astype(np.float32)
    median_res = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_res)))
    noise_estimate_mad = float(mad / 0.6745) if mad > 0 else 0.0

    if mean_brightness < low_bright:
        brightness_label = "dark"
    elif mean_brightness > high_bright:
        brightness_label = "bright"
    else:
        brightness_label = "normal"

    contrast_label = "low_contrast" if contrast_std < low_contrast else "normal_contrast"
    sharpness_label = "blurry" if sharpness_laplacian_var < low_sharp else "sharp"
    noise_label = "noisy" if noise_estimate_mad > high_noise else "clean"

    return ImageQualityMetrics(
        mean_brightness=mean_brightness,
        contrast_std=contrast_std,
        sharpness_laplacian_var=sharpness_laplacian_var,
        noise_estimate_mad=noise_estimate_mad,
        brightness_label=brightness_label,
        contrast_label=contrast_label,
        sharpness_label=sharpness_label,
        noise_label=noise_label,
    )


def load_image(
    image_path: Path | str,
    supported_extensions: Iterable[str] = DEFAULT_SUPPORTED_EXTENSIONS,
    quality_thresholds: dict | None = None,
) -> ImageRecord:
    """Validate and load a single image without altering the original file on disk."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    ext_set = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in supported_extensions}
    if path.suffix.lower() not in ext_set:
        raise ValueError(
            f"Unsupported image extension '{path.suffix}' for file {path.name}. "
            f"Supported: {sorted(ext_set)}"
        )

    # Read bytes via numpy + cv2.imdecode so Unicode/space-containing Windows paths work reliably
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    except OSError as exc:
        raise RuntimeError(f"Failed to read file {path}: {exc}") from exc

    if image is None or image.size == 0:
        raise ValueError(f"Corrupted or unreadable image file: {path}")

    if image.ndim == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        channels = 1
    elif image.shape[2] == 4:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        channels = 4
    elif image.shape[2] == 3:
        image_bgr = image
        channels = 3
    else:
        raise ValueError(f"Unsupported channel count ({image.shape}) in image: {path}")

    height, width = image_bgr.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions ({width}x{height}) in: {path}")

    file_size_kb = path.stat().st_size / 1024.0
    quality = analyze_image_quality(image_bgr, thresholds=quality_thresholds)

    return ImageRecord(
        path=path,
        filename=path.name,
        stem=path.stem,
        image_bgr=image_bgr.copy(),
        width=width,
        height=height,
        channels=channels,
        resolution_str=f"{width}x{height}",
        file_size_kb=round(file_size_kb, 2),
        quality=quality,
    )


def load_images_from_directory(
    directory: Path | str,
    supported_extensions: Iterable[str] = DEFAULT_SUPPORTED_EXTENSIONS,
    quality_thresholds: dict | None = None,
) -> Tuple[List[ImageRecord], List[Tuple[Path, str]]]:
    """Batch-load all valid images from a directory and collect non-fatal load warnings.

    Returns:
        (loaded_records, skipped_files_with_reasons)
    """
    skipped: List[Tuple[Path, str]] = []
    try:
        candidates, unsupported = discover_images(directory, supported_extensions)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return [], [(Path(directory), str(exc))]

    for bad_ext in unsupported:
        skipped.append((bad_ext, f"Unsupported file format '{bad_ext.suffix}'"))

    records: List[ImageRecord] = []
    for img_path in candidates:
        try:
            records.append(load_image(img_path, supported_extensions, quality_thresholds))
        except Exception as exc:
            skipped.append((img_path, str(exc)))

    return records, skipped


def save_image_safe(image: np.ndarray, output_path: Path | str) -> Path:
    """Save an image to disk safely, creating parent directories and checking write success."""
    if image is None or image.size == 0:
        raise ValueError(f"Cannot save an empty image to {output_path}")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = target.suffix if target.suffix else ".png"

    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise IOError(f"OpenCV failed to encode image for path: {target}")

    try:
        encoded.tofile(str(target))
    except OSError as exc:
        raise IOError(f"Failed writing image to {target}: {exc}") from exc

    return target
