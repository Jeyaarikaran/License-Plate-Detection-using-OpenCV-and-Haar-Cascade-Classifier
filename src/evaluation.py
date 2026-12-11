"""Quantitative object-detection evaluation, governance checks, and parameter/preprocessing optimization."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .acquisition import ImageRecord
from .detector import BoundingBox, DetectionResult, compute_iou, run_detection_pipeline
from .preprocessing import PREPROCESSING_METHODS


REQUIRED_ANNOTATION_COLUMNS = (
    "image_filename",
    "plate_id",
    "x",
    "y",
    "width",
    "height",
    "category",
    "lighting_condition",
)


@dataclass(frozen=True)
class GroundTruthBox:
    """Verified ground-truth bounding box annotation for a single plate."""

    image_filename: str
    plate_id: int
    bbox: BoundingBox
    category: str
    lighting_condition: str
    difficulty_level: str = ""


def load_annotations_csv(csv_path: Path | str) -> Dict[str, List[GroundTruthBox]]:
    """Load verified ground-truth bounding boxes from CSV; return empty dict if no rows."""
    path = Path(csv_path)
    if not path.is_file():
        return {}

    df = pd.read_csv(path)
    if df.empty:
        return {}

    missing = [col for col in REQUIRED_ANNOTATION_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Annotation CSV '{path}' is missing required columns: {missing}"
        )

    annotations: Dict[str, List[GroundTruthBox]] = {}
    for row_idx, row in df.iterrows():
        filename = str(row["image_filename"]).strip()
        x = int(row["x"])
        y = int(row["y"])
        w = int(row["width"])
        h = int(row["height"])
        if w <= 0 or h <= 0:
            raise ValueError(
                f"Invalid ground-truth box dimensions in {path} row {row_idx}: w={w}, h={h}."
            )
        plate_id = int(row["plate_id"])
        category = str(row["category"]).strip()
        lighting = str(row["lighting_condition"]).strip()
        difficulty = (
            str(row["difficulty_level"]).strip()
            if "difficulty_level" in df.columns and pd.notna(row["difficulty_level"])
            else ""
        )
        gt = GroundTruthBox(
            image_filename=filename,
            plate_id=plate_id,
            bbox=BoundingBox(x=x, y=y, w=w, h=h, plate_id=plate_id),
            category=category,
            lighting_condition=lighting,
            difficulty_level=difficulty,
        )
        annotations.setdefault(filename, []).append(gt)

    return annotations


def check_dataset_governance(
    validation_records: Sequence[ImageRecord],
    test_records: Sequence[ImageRecord],
) -> Dict[str, Any]:
    """Verify split isolation so no duplicate filenames appear across validation and test sets."""
    val_names = {rec.filename for rec in validation_records}
    test_names = {rec.filename for rec in test_records}
    duplicates = sorted(val_names & test_names)
    return {
        "validation_count": len(validation_records),
        "test_count": len(test_records),
        "duplicate_filenames_across_splits": duplicates,
        "governance_passed": len(duplicates) == 0,
    }


def match_predictions_one_to_one(
    pred_boxes: Sequence[BoundingBox],
    gt_boxes: Sequence[BoundingBox | GroundTruthBox],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Perform greedy one-to-one matching ranked by highest IoU >= iou_threshold."""
    gt_bboxes = [g.bbox if isinstance(g, GroundTruthBox) else g for g in gt_boxes]

    if not pred_boxes and not gt_bboxes:
        return {"tp": 0, "fp": 0, "fn": 0, "matched_ious": [], "matches": []}
    if not pred_boxes:
        return {"tp": 0, "fp": 0, "fn": len(gt_bboxes), "matched_ious": [], "matches": []}
    if not gt_bboxes:
        return {"tp": 0, "fp": len(pred_boxes), "fn": 0, "matched_ious": [], "matches": []}

    candidate_pairs: List[Tuple[float, int, int]] = []
    for p_idx, p_box in enumerate(pred_boxes):
        for g_idx, g_box in enumerate(gt_bboxes):
            iou = compute_iou(p_box, g_box)
            if iou >= iou_threshold:
                candidate_pairs.append((iou, p_idx, g_idx))

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)

    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matched_ious: List[float] = []
    matches: List[Dict[str, Any]] = []

    for iou, p_idx, g_idx in candidate_pairs:
        if p_idx in matched_preds or g_idx in matched_gts:
            continue
        matched_preds.add(p_idx)
        matched_gts.add(g_idx)
        matched_ious.append(iou)
        matches.append({"pred_index": p_idx, "gt_index": g_idx, "iou": round(iou, 4)})

    tp = len(matches)
    fp = len(pred_boxes) - tp
    fn = len(gt_bboxes) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "matched_ious": matched_ious,
        "matches": matches,
    }


def _timing_stats(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "median_ms": 0.0}
    return {
        "mean_ms": round(float(statistics.mean(values)), 3),
        "min_ms": round(float(min(values)), 3),
        "max_ms": round(float(max(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
    }


def evaluate_dataset_results(
    results: Sequence[DetectionResult],
    annotations_map: Dict[str, List[GroundTruthBox]] | None = None,
    iou_threshold: float = 0.5,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute detection metrics & timing statistics; abstain from accuracy if unannotated."""
    has_annotations = bool(annotations_map)
    total_images = len(results)
    total_detected_boxes = sum(len(r.final_detections) for r in results)
    images_with_detections = sum(1 for r in results if len(r.final_detections) > 0)

    prep_times = [r.preprocessing_time_ms for r in results]
    det_times = [r.detection_time_ms for r in results]
    total_times = [r.total_time_ms for r in results]

    rows: List[Dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious: List[float] = []
    images_with_gt = 0
    images_with_gt_detected = 0

    for res in results:
        gt_list = annotations_map.get(res.filename, []) if has_annotations and annotations_map else []
        lighting = gt_list[0].lighting_condition if gt_list else "unannotated"
        category = gt_list[0].category if gt_list else "unannotated"

        if has_annotations and res.filename in (annotations_map or {}):
            match_out = match_predictions_one_to_one(res.final_detections, gt_list, iou_threshold)
            tp = match_out["tp"]
            fp = match_out["fp"]
            fn = match_out["fn"]
            ious = match_out["matched_ious"]
            total_tp += tp
            total_fp += fp
            total_fn += fn
            all_matched_ious.extend(ious)
            if len(gt_list) > 0:
                images_with_gt += 1
                if tp > 0:
                    images_with_gt_detected += 1
            mean_img_iou = round(float(np.mean(ious)), 4) if ious else 0.0
        else:
            tp = None
            fp = None
            fn = None
            mean_img_iou = None

        rows.append(
            {
                "image_filename": res.filename,
                "config_name": res.config_name,
                "preprocessing_method": res.resolved_preprocessing,
                "num_raw_detections": len(res.raw_detections),
                "num_filtered_detections": len(res.filtered_detections),
                "num_final_detections": len(res.final_detections),
                "num_ground_truth": len(gt_list) if has_annotations else None,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mean_iou": mean_img_iou,
                "lighting_condition": lighting,
                "category": category,
                "preprocessing_time_ms": res.preprocessing_time_ms,
                "detection_time_ms": res.detection_time_ms,
                "total_time_ms": res.total_time_ms,
            }
        )

    per_image_df = pd.DataFrame(rows)

    if has_annotations:
        precision = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
        recall = (total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_iou = float(np.mean(all_matched_ious)) if all_matched_ious else 0.0
        detection_success_rate = (
            (images_with_gt_detected / images_with_gt) if images_with_gt > 0 else 0.0
        )
        supervised_metrics = {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "mean_iou": round(mean_iou, 4),
            "matched_ious": [round(v, 4) for v in all_matched_ious],
            "detection_success_rate": round(detection_success_rate, 4),
        }
    else:
        supervised_metrics = {
            "tp": None,
            "fp": None,
            "fn": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "mean_iou": None,
            "matched_ious": [],
            "detection_success_rate": None,
        }

    summary = {
        "annotations_available": has_annotations,
        "iou_threshold": iou_threshold,
        "total_images": total_images,
        "images_with_detections": images_with_detections,
        "total_detected_boxes": total_detected_boxes,
        **supervised_metrics,
        "preprocessing_timing": _timing_stats(prep_times),
        "detection_timing": _timing_stats(det_times),
        "total_timing": _timing_stats(total_times),
    }
    return summary, per_image_df


def run_preprocessing_comparison(
    image_records: Sequence[ImageRecord],
    cascade: cv2.CascadeClassifier,
    config: Dict[str, Any],
    annotations_map: Dict[str, List[GroundTruthBox]] | None = None,
    param_config_name: str = "Baseline",
    methods: Iterable[str] = PREPROCESSING_METHODS,
) -> Tuple[pd.DataFrame, str]:
    """Compare all preprocessing options on validation images and select the winner."""
    if not image_records:
        return pd.DataFrame(), "grayscale"

    iou_thresh = float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    records_rows: List[Dict[str, Any]] = []

    for method in methods:
        method_results: List[DetectionResult] = []
        for rec in image_records:
            res, _, _ = run_detection_pipeline(
                rec.image_bgr,
                cascade=cascade,
                config=config,
                filename=rec.filename,
                preprocessing_method=method,
                param_config_name=param_config_name,
                quality_metrics=rec.quality,
            )
            method_results.append(res)

        summary, _ = evaluate_dataset_results(method_results, annotations_map, iou_thresh)
        records_rows.append(
            {
                "preprocessing_method": method,
                "total_images": summary["total_images"],
                "total_detected_boxes": summary["total_detected_boxes"],
                "tp": summary["tp"],
                "fp": summary["fp"],
                "fn": summary["fn"],
                "precision": summary["precision"],
                "recall": summary["recall"],
                "f1_score": summary["f1_score"],
                "mean_iou": summary["mean_iou"],
                "avg_preprocessing_ms": summary["preprocessing_timing"]["mean_ms"],
                "avg_detection_ms": summary["detection_timing"]["mean_ms"],
                "avg_total_ms": summary["total_timing"]["mean_ms"],
            }
        )

    df = pd.DataFrame(records_rows)
    if annotations_map:
        ranked = df.sort_values(
            by=["f1_score", "precision", "mean_iou", "avg_total_ms"],
            ascending=[False, False, False, True],
        )
        best_method = str(ranked.iloc[0]["preprocessing_method"])
    else:
        best_method = "clahe"
    return df, best_method


def run_parameter_optimization(
    image_records: Sequence[ImageRecord],
    cascade: cv2.CascadeClassifier,
    config: Dict[str, Any],
    preprocessing_method: str = "grayscale",
    annotations_map: Dict[str, List[GroundTruthBox]] | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Evaluate all configured Haar Cascade parameter sets on validation images."""
    if not image_records:
        return pd.DataFrame(), "Baseline"

    iou_thresh = float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    param_map = config.get("parameter_configurations", {})
    rows: List[Dict[str, Any]] = []

    for cfg_name, cfg_vals in param_map.items():
        if cfg_vals is None:
            continue
        cfg_results: List[DetectionResult] = []
        for rec in image_records:
            res, _, _ = run_detection_pipeline(
                rec.image_bgr,
                cascade=cascade,
                config=config,
                filename=rec.filename,
                preprocessing_method=preprocessing_method,
                param_config_name=cfg_name,
                quality_metrics=rec.quality,
            )
            cfg_results.append(res)

        summary, _ = evaluate_dataset_results(cfg_results, annotations_map, iou_thresh)
        rows.append(
            {
                "configuration": cfg_name,
                "scale_factor": cfg_vals["scale_factor"],
                "min_neighbors": cfg_vals["min_neighbors"],
                "min_size": str(tuple(cfg_vals["min_size"])),
                "total_images": summary["total_images"],
                "total_detected_boxes": summary["total_detected_boxes"],
                "tp": summary["tp"],
                "fp": summary["fp"],
                "fn": summary["fn"],
                "precision": summary["precision"],
                "recall": summary["recall"],
                "f1_score": summary["f1_score"],
                "mean_iou": summary["mean_iou"],
                "avg_detection_ms": summary["detection_timing"]["mean_ms"],
                "median_detection_ms": summary["detection_timing"]["median_ms"],
            }
        )

    df = pd.DataFrame(rows)
    if annotations_map and not df.empty:
        ranked = df.sort_values(
            by=["f1_score", "precision", "mean_iou", "avg_detection_ms"],
            ascending=[False, False, False, True],
        )
        best_config = str(ranked.iloc[0]["configuration"])
    else:
        best_config = "Baseline"
    return df, best_config


def export_evaluation_results(
    evaluation_dir: Path | str,
    detection_results_df: pd.DataFrame,
    parameter_comparison_df: pd.DataFrame,
    preprocessing_comparison_df: pd.DataFrame,
    performance_summary_df: pd.DataFrame,
    report_dict: Dict[str, Any],
) -> Dict[str, Path]:
    """Export all evaluation CSVs and JSON report cleanly to evaluation_dir."""
    out_dir = Path(evaluation_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "detection_results": out_dir / "detection_results.csv",
        "parameter_comparison": out_dir / "parameter_comparison.csv",
        "preprocessing_comparison": out_dir / "preprocessing_comparison.csv",
        "performance_summary": out_dir / "performance_summary.csv",
        "evaluation_report": out_dir / "evaluation_report.json",
    }

    detection_results_df.to_csv(paths["detection_results"], index=False)
    parameter_comparison_df.to_csv(paths["parameter_comparison"], index=False)
    preprocessing_comparison_df.to_csv(paths["preprocessing_comparison"], index=False)
    performance_summary_df.to_csv(paths["performance_summary"], index=False)

    with paths["evaluation_report"].open("w", encoding="utf-8") as fh:
        json.dump(report_dict, fh, indent=2)

    return paths
