"""Automated unit and integration tests for the license plate detection pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acquisition import ImageRecord, load_image, load_images_from_directory, save_image_safe
from src.config_loader import load_config, validate_detection_params
from src.detector import (
    BoundingBox,
    DetectionResult,
    compute_iou,
    crop_license_plates,
    enhance_license_plate,
    filter_detections_geometric,
    load_haar_cascade,
    non_max_suppression,
    validate_and_clamp_bbox,
)
from src.evaluation import (
    GroundTruthBox,
    check_dataset_governance,
    evaluate_dataset_results,
    match_predictions_one_to_one,
)
from src.preprocessing import (
    apply_preprocessing_method,
    convert_to_grayscale,
    generate_all_preprocessing_variants,
)


def _synthetic_bgr(width: int = 320, height: int = 240) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


# 1. Haar Cascade classifier loading
def test_haar_cascade_missing_and_invalid(tmp_path: Path) -> None:
    missing_xml = tmp_path / "does_not_exist.xml"
    with pytest.raises(FileNotFoundError):
        load_haar_cascade(missing_xml, allow_opencv_fallback=False)

    corrupted_xml = tmp_path / "corrupted.xml"
    corrupted_xml.write_text("<not_a_valid_cascade>", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_haar_cascade(corrupted_xml, allow_opencv_fallback=False)


def test_haar_cascade_local_xml_if_present() -> None:
    xml_path = PROJECT_ROOT / "haarcascade_russian_plate_number.xml"
    if not xml_path.is_file():
        pytest.skip("haarcascade_russian_plate_number.xml not present in project root yet.")
    cascade = load_haar_cascade(xml_path, allow_opencv_fallback=False)
    assert not cascade.empty()


# 2. Input image validation
def test_input_image_validation_and_corrupted_handling(tmp_path: Path) -> None:
    img = _synthetic_bgr(160, 120)
    valid_path = tmp_path / "car.png"
    assert cv2.imwrite(str(valid_path), img)

    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not-an-image")

    unsupported_path = tmp_path / "notes.txt"
    unsupported_path.write_text("hello", encoding="utf-8")

    record = load_image(valid_path)
    assert record.width == 160
    assert record.height == 120
    assert record.channels == 3

    with pytest.raises(ValueError):
        load_image(corrupt_path)

    with pytest.raises(ValueError):
        load_image(unsupported_path)

    records, skipped = load_images_from_directory(tmp_path)
    assert len(records) == 1
    assert len(skipped) == 2


# 3. Grayscale conversion
def test_grayscale_conversion_dimensions_and_dtype() -> None:
    bgr = _synthetic_bgr(200, 100)
    gray = convert_to_grayscale(bgr)
    assert gray.shape == (100, 200)
    assert gray.dtype == np.uint8

    # Idempotent on existing 2D grayscale
    gray_again = convert_to_grayscale(gray)
    assert gray_again.shape == (100, 200)
    assert np.array_equal(gray, gray_again)


# 4. Preprocessing output dimensions
def test_preprocessing_output_dimensions() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "detection_config.json")
    bgr = _synthetic_bgr(240, 180)
    gray = convert_to_grayscale(bgr)
    variants = generate_all_preprocessing_variants(gray, cfg)

    expected_keys = {
        "grayscale",
        "gaussian",
        "median",
        "bilateral",
        "hist_eq",
        "clahe",
        "gamma",
        "sharpened",
    }
    assert expected_keys.issubset(variants.keys())
    for name, out_img in variants.items():
        assert out_img.shape == gray.shape, f"Dimension mismatch for {name}"
        assert out_img.dtype == np.uint8

    adaptive_img, resolved = apply_preprocessing_method(gray, "adaptive", cfg)
    assert adaptive_img.shape == gray.shape
    assert resolved.startswith("adaptive->")


# 5. Bounding box coordinate validation & parameter validation
def test_bbox_clamping_and_param_validation() -> None:
    clamped = validate_and_clamp_bbox(BoundingBox(-10, -5, 100, 50, plate_id=1), 80, 40)
    assert clamped is not None
    assert (clamped.x, clamped.y, clamped.w, clamped.h) == (0, 0, 80, 40)

    out_of_bounds = validate_and_clamp_bbox(BoundingBox(200, 200, 30, 10), 100, 100)
    assert out_of_bounds is None

    with pytest.raises(ValueError):
        validate_detection_params(1.0, 3, (30, 10))
    with pytest.raises(ValueError):
        validate_detection_params(1.1, 3, (50, 20), max_size=(30, 10))


# 6. Aspect-ratio & geometric filtering
def test_geometric_aspect_ratio_filtering() -> None:
    filter_cfg = {
        "enabled": True,
        "min_width": 25,
        "min_height": 10,
        "min_aspect_ratio": 1.5,
        "max_aspect_ratio": 6.5,
        "min_area_ratio": 0.0004,
        "max_area_ratio": 0.25,
        "border_margin_px": 0,
    }
    boxes = [
        BoundingBox(50, 50, 120, 30),   # AR = 4.0 -> KEEP
        BoundingBox(50, 50, 20, 20),    # too narrow + AR=1.0 -> DROP
        BoundingBox(50, 50, 40, 40),    # AR = 1.0 -> DROP
        BoundingBox(50, 50, 200, 20),   # AR = 10.0 -> DROP
    ]
    kept = filter_detections_geometric(boxes, (480, 640, 3), filter_cfg)
    assert len(kept) == 1
    assert kept[0].as_tuple() == (50, 50, 120, 30)


# 7. IoU calculation
def test_iou_calculation() -> None:
    box_a = BoundingBox(0, 0, 100, 50)
    assert compute_iou(box_a, box_a) == pytest.approx(1.0)

    box_disjoint = BoundingBox(200, 200, 100, 50)
    assert compute_iou(box_a, box_disjoint) == pytest.approx(0.0)

    # Half overlap horizontally: intersection = 50x50 = 2500, union = 5000+5000-2500 = 7500
    box_half = BoundingBox(50, 0, 100, 50)
    assert compute_iou(box_a, box_half) == pytest.approx(1.0 / 3.0)


# 8. Non-Maximum Suppression
def test_non_max_suppression_keeps_highest_weight() -> None:
    b1 = BoundingBox(100, 100, 120, 40, weight=2.5)
    b2 = BoundingBox(105, 102, 118, 38, weight=5.2)  # High overlap with b1, higher weight
    b3 = BoundingBox(300, 200, 100, 30, weight=3.1)  # Separate plate

    kept = non_max_suppression([b1, b2, b3], iou_threshold=0.35)
    assert len(kept) == 2
    assert kept[0].as_tuple() == (105, 102, 118, 38)
    assert kept[1].as_tuple() == (300, 200, 100, 30)
    assert [b.plate_id for b in kept] == [1, 2]


# 9. License plate cropping & enhancement
def test_license_plate_cropping_and_enhancement(tmp_path: Path) -> None:
    bgr = _synthetic_bgr(300, 200)
    detections = [
        BoundingBox(40, 60, 100, 30, plate_id=1),
        BoundingBox(250, 180, 100, 50, plate_id=2),  # Partially outside -> clamped to 50x20
    ]
    crops = crop_license_plates(bgr, detections, padding=0, output_dir=tmp_path, stem="sample")
    assert len(crops) == 2
    assert (crops[0]["width"], crops[0]["height"]) == (100, 30)
    assert (crops[1]["width"], crops[1]["height"]) == (50, 20)
    assert crops[0]["saved_path"].is_file()

    enhanced = enhance_license_plate(crops[0]["crop_bgr"])
    assert "clahe" in enhanced and "otsu_threshold" in enhanced and "morph_close" in enhanced
    assert enhanced["clahe"].shape == (30, 100)


# 10. Empty detection handling
def test_empty_detection_handling() -> None:
    bgr = _synthetic_bgr(300, 200)
    assert filter_detections_geometric([], bgr.shape, {"enabled": True}) == []
    assert non_max_suppression([], iou_threshold=0.35) == []
    assert crop_license_plates(bgr, []) == []


# 11. Output image saving
def test_output_image_saving(tmp_path: Path) -> None:
    bgr = _synthetic_bgr(120, 80)
    out_file = tmp_path / "nested" / "sub" / "saved_plate.png"
    written = save_image_safe(bgr, out_file)
    assert written.is_file()
    reloaded = cv2.imread(str(written))
    assert reloaded is not None
    assert reloaded.shape == bgr.shape


# 12. Evaluation metric calculations & split governance
def test_evaluation_metrics_and_governance() -> None:
    gt = [
        GroundTruthBox("img1.jpg", 1, BoundingBox(100, 100, 120, 40), "car", "daylight"),
        GroundTruthBox("img1.jpg", 2, BoundingBox(300, 120, 100, 35), "car", "daylight"),
    ]
    # 1 TP (matches gt[0]), 1 FP (far away), 1 FN (gt[1] missed)
    preds = [
        BoundingBox(102, 100, 118, 40),
        BoundingBox(10, 10, 80, 25),
    ]
    match = match_predictions_one_to_one(preds, gt, iou_threshold=0.5)
    assert match["tp"] == 1
    assert match["fp"] == 1
    assert match["fn"] == 1

    res = DetectionResult(
        filename="img1.jpg",
        config_name="Baseline",
        preprocessing_method="grayscale",
        resolved_preprocessing="grayscale",
        final_detections=preds,
        preprocessing_time_ms=1.5,
        detection_time_ms=10.0,
        total_time_ms=11.5,
    )
    summary, df = evaluate_dataset_results([res], {"img1.jpg": gt}, iou_threshold=0.5)
    assert summary["annotations_available"] is True
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5)
    assert summary["f1_score"] == pytest.approx(0.5)
    assert len(df) == 1

    # Unannotated mode must abstain from supervised metrics
    unann_summary, _ = evaluate_dataset_results([res], None, iou_threshold=0.5)
    assert unann_summary["annotations_available"] is False
    assert unann_summary["precision"] is None
    assert unann_summary["total_detected_boxes"] == 2

    # Governance duplicate check
    img = _synthetic_bgr(100, 80)
    r_val = ImageRecord(Path("a.jpg"), "a.jpg", "a", img, 100, 80, 3, "100x80", 1.0)
    r_test = ImageRecord(Path("a.jpg"), "a.jpg", "a", img, 100, 80, 3, "100x80", 1.0)
    gov = check_dataset_governance([r_val], [r_test])
    assert gov["governance_passed"] is False
    assert gov["duplicate_filenames_across_splits"] == ["a.jpg"]
