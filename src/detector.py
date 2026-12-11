"""Haar Cascade loading, multi-scale detection, geometric filtering, NMS, cropping, and enhancement."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .acquisition import ImageQualityMetrics, analyze_image_quality, save_image_safe
from .config_loader import validate_detection_params
from .preprocessing import apply_clahe, apply_preprocessing_method, convert_to_grayscale


@dataclass
class BoundingBox:
    """License plate bounding box in original image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    weight: Optional[float] = None
    plate_id: Optional[int] = None

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def aspect_ratio(self) -> float:
        return float(self.w) / float(self.h) if self.h > 0 else 0.0

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class DetectionResult:
    """Complete output of a single-image detection run."""

    filename: str
    config_name: str
    preprocessing_method: str
    resolved_preprocessing: str
    raw_detections: List[BoundingBox] = field(default_factory=list)
    filtered_detections: List[BoundingBox] = field(default_factory=list)
    final_detections: List[BoundingBox] = field(default_factory=list)
    preprocessing_time_ms: float = 0.0
    detection_time_ms: float = 0.0
    total_time_ms: float = 0.0
    scale_applied: float = 1.0


def load_haar_cascade(
    xml_path: Path | str,
    allow_opencv_fallback: bool = False,
) -> cv2.CascadeClassifier:
    """Load and validate the Haar Cascade classifier XML file."""
    path = Path(xml_path)
    resolved_path: Optional[Path] = path if path.is_file() else None

    if resolved_path is None and allow_opencv_fallback:
        fallback = Path(cv2.data.haarcascades) / path.name
        if fallback.is_file():
            resolved_path = fallback

    if resolved_path is None:
        raise FileNotFoundError(
            f"Haar Cascade XML file not found at '{path}'. "
            "Place haarcascade_russian_plate_number.xml in the project root."
        )

    classifier = cv2.CascadeClassifier(str(resolved_path))
    if classifier.empty():
        raise RuntimeError(
            f"Failed to load Haar Cascade classifier from '{resolved_path}': "
            "classifier.empty() returned True (corrupted or invalid XML)."
        )
    return classifier


def validate_and_clamp_bbox(
    bbox: BoundingBox,
    img_width: int,
    img_height: int,
    padding: int = 0,
) -> Optional[BoundingBox]:
    """Clamp bounding box coordinates safely within image bounds; return None if empty."""
    if img_width <= 0 or img_height <= 0:
        return None
    pad = max(0, int(padding))
    x1 = max(0, int(bbox.x) - pad)
    y1 = max(0, int(bbox.y) - pad)
    x2 = min(img_width, int(bbox.x + bbox.w) + pad)
    y2 = min(img_height, int(bbox.y + bbox.h) + pad)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    return BoundingBox(x=x1, y=y1, w=w, h=h, weight=bbox.weight, plate_id=bbox.plate_id)


def compute_iou(box_a: BoundingBox | Tuple[int, int, int, int], box_b: BoundingBox | Tuple[int, int, int, int]) -> float:
    """Compute exact Intersection over Union (IoU) between two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a.as_tuple() if isinstance(box_a, BoundingBox) else box_a
    bx, by, bw, bh = box_b.as_tuple() if isinstance(box_b, BoundingBox) else box_b

    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = (aw * ah) + (bw * bh) - inter_area
    return float(inter_area) / float(union_area) if union_area > 0 else 0.0


def detect_multiscale_haar(
    gray_image: np.ndarray,
    cascade: cv2.CascadeClassifier,
    scale_factor: float = 1.10,
    min_neighbors: int = 3,
    min_size: Tuple[int, int] = (30, 10),
    max_size: Tuple[int, int] | None = None,
    resize_config: Dict[str, Any] | None = None,
) -> Tuple[List[BoundingBox], float]:
    """Run Haar Cascade detectMultiScale with optional resolution normalization.

    Note:
        When OpenCV's detectMultiScale3 is available, raw cascade stage weights are
        captured for ranking overlapping boxes during NMS. These weights are NOT
        calibrated confidence probabilities and must never be reported as percentages.
    """
    if cascade is None or cascade.empty():
        raise RuntimeError("Invalid or uninitialized Haar Cascade classifier.")
    if gray_image is None or gray_image.size == 0:
        raise ValueError("Cannot run detection on an empty image.")

    gray = convert_to_grayscale(gray_image)
    sf, mn, norm_min, norm_max = validate_detection_params(
        scale_factor, min_neighbors, min_size, max_size
    )

    orig_h, orig_w = gray.shape[:2]
    scale_applied = 1.0
    working = gray

    rcfg = resize_config or {}
    if rcfg.get("enable_resize", False):
        max_w = int(rcfg.get("max_detection_width", 1280))
        min_w = int(rcfg.get("min_detection_width", 480))
        if orig_w > max_w > 0:
            scale_applied = max_w / float(orig_w)
            new_h = max(1, int(round(orig_h * scale_applied)))
            working = cv2.resize(gray, (max_w, new_h), interpolation=cv2.INTER_AREA)
        elif 0 < orig_w < min_w:
            scale_applied = min_w / float(orig_w)
            new_h = max(1, int(round(orig_h * scale_applied)))
            working = cv2.resize(gray, (min_w, new_h), interpolation=cv2.INTER_CUBIC)

    detect_kwargs: Dict[str, Any] = {
        "scaleFactor": sf,
        "minNeighbors": mn,
        "minSize": norm_min,
    }
    if norm_max is not None:
        detect_kwargs["maxSize"] = norm_max

    raw_boxes: List[Tuple[int, int, int, int]] = []
    raw_weights: List[Optional[float]] = []

    try:
        rects, _reject_levels, level_weights = cascade.detectMultiScale3(
            working,
            outputRejectLevels=True,
            **detect_kwargs,
        )
        if len(rects) > 0:
            raw_boxes = [tuple(map(int, r)) for r in rects]
            raw_weights = [float(w) for w in np.ravel(level_weights)]
    except (cv2.error, TypeError, AttributeError):
        rects = cascade.detectMultiScale(working, **detect_kwargs)
        if len(rects) > 0:
            raw_boxes = [tuple(map(int, r)) for r in rects]
            raw_weights = [None] * len(raw_boxes)

    detections: List[BoundingBox] = []
    inv_scale = 1.0 / scale_applied if scale_applied != 1.0 else 1.0
    for idx, (rx, ry, rw, rh) in enumerate(raw_boxes):
        ox = int(round(rx * inv_scale))
        oy = int(round(ry * inv_scale))
        ow = int(round(rw * inv_scale))
        oh = int(round(rh * inv_scale))
        weight = raw_weights[idx] if idx < len(raw_weights) else None
        clamped = validate_and_clamp_bbox(BoundingBox(ox, oy, ow, oh, weight=weight), orig_w, orig_h)
        if clamped is not None:
            detections.append(clamped)

    return detections, scale_applied


def filter_detections_geometric(
    detections: Sequence[BoundingBox],
    img_shape: Tuple[int, ...],
    filter_config: Dict[str, Any] | None = None,
) -> List[BoundingBox]:
    """Filter candidate boxes by width, height, aspect ratio, relative area, and margins."""
    if not detections:
        return []

    cfg = filter_config or {}
    if not cfg.get("enabled", True):
        return list(detections)

    img_h, img_w = img_shape[:2]
    img_area = float(img_w * img_h) if img_w > 0 and img_h > 0 else 1.0

    min_w = int(cfg.get("min_width", 25))
    max_w = cfg.get("max_width")
    min_h = int(cfg.get("min_height", 10))
    max_h = cfg.get("max_height")
    min_ar = float(cfg.get("min_aspect_ratio", 1.5))
    max_ar = float(cfg.get("max_aspect_ratio", 6.5))
    min_area_ratio = float(cfg.get("min_area_ratio", 0.0004))
    max_area_ratio = float(cfg.get("max_area_ratio", 0.25))
    margin = int(cfg.get("border_margin_px", 0))

    kept: List[BoundingBox] = []
    for box in detections:
        if box.w < min_w or box.h < min_h:
            continue
        if max_w is not None and box.w > int(max_w):
            continue
        if max_h is not None and box.h > int(max_h):
            continue

        ar = box.aspect_ratio
        if ar < min_ar or ar > max_ar:
            continue

        area_ratio = float(box.area) / img_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        if margin > 0:
            if (
                box.x < margin
                or box.y < margin
                or box.x2 > (img_w - margin)
                or box.y2 > (img_h - margin)
            ):
                continue

        kept.append(box)

    return kept


def non_max_suppression(
    detections: Sequence[BoundingBox],
    iou_threshold: float = 0.35,
) -> List[BoundingBox]:
    """Suppress overlapping duplicate detections ranked by cascade weight or box area."""
    if not detections:
        return []
    thresh = float(iou_threshold)
    if thresh < 0.0 or thresh > 1.0:
        raise ValueError(f"NMS iou_threshold must be in [0.0, 1.0], got {iou_threshold}.")

    def _rank_key(box: BoundingBox) -> Tuple[float, int]:
        w = float(box.weight) if box.weight is not None else 0.0
        return (w, box.area)

    ordered = sorted(detections, key=_rank_key, reverse=True)
    selected: List[BoundingBox] = []

    while ordered:
        best = ordered.pop(0)
        selected.append(best)
        ordered = [cand for cand in ordered if compute_iou(best, cand) < thresh]

    # Sort deterministically left-to-right, top-to-bottom and assign unique 1-based IDs
    selected.sort(key=lambda b: (b.y, b.x))
    numbered: List[BoundingBox] = []
    for idx, box in enumerate(selected, start=1):
        numbered.append(
            BoundingBox(
                x=box.x,
                y=box.y,
                w=box.w,
                h=box.h,
                weight=box.weight,
                plate_id=idx,
            )
        )
    return numbered


def run_detection_pipeline(
    bgr_image: np.ndarray,
    cascade: cv2.CascadeClassifier,
    config: Dict[str, Any],
    filename: str = "image",
    preprocessing_method: str = "grayscale",
    param_config_name: str = "Baseline",
    apply_geometric_filter: bool = True,
    apply_nms: bool = True,
    use_multiscale_resize: bool = True,
    quality_metrics: Optional[ImageQualityMetrics] = None,
) -> Tuple[DetectionResult, np.ndarray, np.ndarray]:
    """Run grayscale conversion, preprocessing, Haar detection, filtering, and NMS.

    Returns:
        (DetectionResult, grayscale_image, preprocessed_image)
    """
    param_map = config.get("parameter_configurations", {})
    if param_config_name not in param_map or param_map[param_config_name] is None:
        raise ValueError(
            f"Parameter configuration '{param_config_name}' is not defined or is null."
        )

    p_cfg = param_map[param_config_name]
    t_total_start = time.perf_counter()

    t_prep_start = time.perf_counter()
    gray = convert_to_grayscale(bgr_image)
    qm = quality_metrics or analyze_image_quality(
        bgr_image, config.get("preprocessing", {}).get("quality_thresholds")
    )
    preprocessed, resolved_label = apply_preprocessing_method(
        gray, preprocessing_method, config, qm
    )
    t_prep_end = time.perf_counter()

    resize_cfg = config.get("multiscale", {}) if use_multiscale_resize else {"enable_resize": False}
    t_det_start = time.perf_counter()
    raw_dets, scale_applied = detect_multiscale_haar(
        preprocessed,
        cascade=cascade,
        scale_factor=float(p_cfg["scale_factor"]),
        min_neighbors=int(p_cfg["min_neighbors"]),
        min_size=tuple(p_cfg["min_size"]),
        max_size=tuple(p_cfg["max_size"]) if p_cfg.get("max_size") else None,
        resize_config=resize_cfg,
    )

    if apply_geometric_filter:
        geo_dets = filter_detections_geometric(
            raw_dets, bgr_image.shape, config.get("geometric_filter", {})
        )
    else:
        geo_dets = list(raw_dets)

    if apply_nms and config.get("nms", {}).get("enabled", True):
        nms_thresh = float(config.get("nms", {}).get("iou_threshold", 0.35))
        final_dets = non_max_suppression(geo_dets, iou_threshold=nms_thresh)
    else:
        final_dets = [
            BoundingBox(b.x, b.y, b.w, b.h, weight=b.weight, plate_id=i)
            for i, b in enumerate(geo_dets, start=1)
        ]
    t_det_end = time.perf_counter()

    result = DetectionResult(
        filename=filename,
        config_name=param_config_name,
        preprocessing_method=preprocessing_method,
        resolved_preprocessing=resolved_label,
        raw_detections=raw_dets,
        filtered_detections=geo_dets,
        final_detections=final_dets,
        preprocessing_time_ms=round((t_prep_end - t_prep_start) * 1000.0, 3),
        detection_time_ms=round((t_det_end - t_det_start) * 1000.0, 3),
        total_time_ms=round((t_det_end - t_total_start) * 1000.0, 3),
        scale_applied=scale_applied,
    )
    return result, gray, preprocessed


def crop_license_plates(
    bgr_image: np.ndarray,
    detections: Sequence[BoundingBox],
    padding: int = 0,
    output_dir: Path | str | None = None,
    stem: str = "image",
    save_format: str = "png",
) -> List[Dict[str, Any]]:
    """Extract plate regions from the unaltered original color image safely."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Cannot crop license plates from an empty image.")

    img_h, img_w = bgr_image.shape[:2]
    crops: List[Dict[str, Any]] = []

    for idx, box in enumerate(detections, start=1):
        plate_id = box.plate_id if box.plate_id is not None else idx
        clamped = validate_and_clamp_bbox(box, img_w, img_h, padding=padding)
        if clamped is None:
            continue

        crop_img = bgr_image[clamped.y : clamped.y2, clamped.x : clamped.x2].copy()
        if crop_img.size == 0:
            continue

        saved_path: Optional[Path] = None
        if output_dir is not None:
            ext = save_format.lstrip(".")
            out_file = Path(output_dir) / f"{stem}_plate_{plate_id}.{ext}"
            saved_path = save_image_safe(crop_img, out_file)

        crops.append(
            {
                "plate_id": plate_id,
                "bbox": clamped,
                "crop_bgr": crop_img,
                "width": crop_img.shape[1],
                "height": crop_img.shape[0],
                "saved_path": saved_path,
            }
        )

    return crops


def enhance_license_plate(
    crop_bgr: np.ndarray,
    config: Dict[str, Any] | None = None,
    output_dir: Path | str | None = None,
    stem: str = "plate",
    plate_id: int = 1,
    save_format: str = "png",
) -> Dict[str, np.ndarray]:
    """Generate enhanced grayscale, contrast, threshold, and morphological variants."""
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("Cannot enhance an empty license plate crop.")

    enh_cfg = (config or {}).get("plate_enhancement", {})
    gray = convert_to_grayscale(crop_bgr)

    # Min-max contrast stretching
    min_val, max_val = float(np.min(gray)), float(np.max(gray))
    if max_val > min_val:
        contrast_stretched = np.clip((gray - min_val) * (255.0 / (max_val - min_val)), 0, 255).astype(np.uint8)
    else:
        contrast_stretched = gray.copy()

    grid = tuple(enh_cfg.get("clahe_tile_grid_size", [4, 4]))
    clahe_img = apply_clahe(
        gray,
        clip_limit=float(enh_cfg.get("clahe_clip_limit", 2.5)),
        tile_grid_size=(grid[0], grid[1]),
    )

    denoise_k = int(enh_cfg.get("denoise_kernel", 3))
    if denoise_k % 2 == 0 or denoise_k < 3:
        denoise_k = 3
    denoised = cv2.bilateralFilter(clahe_img, 5, 50.0, 50.0)

    _, otsu_thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    block_size = int(enh_cfg.get("adaptive_block_size", 15))
    if block_size % 2 == 0 or block_size < 3:
        block_size = 15
    adaptive_c = int(enh_cfg.get("adaptive_c", 5))
    adaptive_thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        adaptive_c,
    )

    open_k = tuple(enh_cfg.get("morph_open_kernel", [2, 2]))
    close_k = tuple(enh_cfg.get("morph_close_kernel", [3, 3]))
    morph_open = cv2.morphologyEx(
        otsu_thresh, cv2.MORPH_OPEN, np.ones((int(open_k[0]), int(open_k[1])), np.uint8)
    )
    morph_close = cv2.morphologyEx(
        morph_open, cv2.MORPH_CLOSE, np.ones((int(close_k[0]), int(close_k[1])), np.uint8)
    )

    blurred_for_sharp = cv2.GaussianBlur(clahe_img, (3, 3), 0)
    sharpened = cv2.addWeighted(clahe_img, 1.5, blurred_for_sharp, -0.5, 0)

    variants = {
        "grayscale": gray,
        "contrast_stretched": contrast_stretched,
        "clahe": clahe_img,
        "denoised": denoised,
        "otsu_threshold": otsu_thresh,
        "adaptive_threshold": adaptive_thresh,
        "morph_open": morph_open,
        "morph_close": morph_close,
        "sharpened": sharpened,
    }

    if output_dir is not None:
        ext = save_format.lstrip(".")
        for variant_name in ("clahe", "otsu_threshold", "adaptive_threshold", "morph_close", "sharpened"):
            out_path = Path(output_dir) / f"{stem}_plate_{plate_id}_{variant_name}.{ext}"
            save_image_safe(variants[variant_name], out_path)

    return variants
