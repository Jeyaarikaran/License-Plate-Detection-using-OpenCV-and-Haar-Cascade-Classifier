"""End-to-end headless pipeline runner to generate genuine outputs, visualizations, and PDF report."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

import cv2
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    check_dataset_governance,
    convert_to_grayscale,
    crop_license_plates,
    enhance_license_plate,
    ensure_project_directories,
    evaluate_dataset_results,
    export_evaluation_results,
    generate_all_preprocessing_variants,
    generate_one_page_report,
    load_annotations_csv,
    load_config,
    load_haar_cascade,
    load_images_from_directory,
    plot_analytics_suite,
    plot_preprocessing_grid,
    plot_sample_results_gallery,
    render_blurred_plate_image,
    render_green_box_image,
    resolve_project_paths,
    run_detection_pipeline,
    run_parameter_optimization,
    run_preprocessing_comparison,
    save_figure_safe,
    save_image_safe,
    save_matplotlib_axes_figure,
    save_three_stage_comparison,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Haar Cascade license plate detection pipeline."
    )
    parser.add_argument(
        "--copy-opencv-cascade",
        action="store_true",
        help="Copy OpenCV's bundled haarcascade_russian_plate_number.xml if missing locally.",
    )
    args = parser.parse_args()

    config = load_config(PROJECT_ROOT / "config" / "detection_config.json")
    paths = resolve_project_paths(config, PROJECT_ROOT)
    ensure_project_directories(paths)

    cascade_path = paths["cascade_xml"]
    if not cascade_path.is_file() and args.copy_opencv_cascade:
        bundled = Path(cv2.data.haarcascades) / cascade_path.name
        if bundled.is_file():
            shutil.copy2(bundled, cascade_path)
            print(f"[INFO] Copied OpenCV bundled cascade to {cascade_path}")
        else:
            official_url = (
                "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
                + cascade_path.name
            )
            print(f"[INFO] Downloading official OpenCV cascade from {official_url} ...")
            req = urllib.request.Request(official_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_bytes = resp.read()
            if not xml_bytes or b"<opencv_storage" not in xml_bytes:
                raise RuntimeError(f"Downloaded XML from {official_url} appears invalid or empty.")
            cascade_path.write_bytes(xml_bytes)
            print(f"[INFO] Saved {cascade_path.name} ({len(xml_bytes)} bytes) to {cascade_path}")

    cascade = load_haar_cascade(
        cascade_path,
        allow_opencv_fallback=bool(config.get("cascade", {}).get("allow_opencv_cascade_fallback", False)),
    )

    supported_exts = config["input"]["supported_extensions"]
    q_thresh = config["preprocessing"]["quality_thresholds"]

    val_records, val_skipped = load_images_from_directory(paths["validation_images_dir"], supported_exts, q_thresh)
    test_records, test_skipped = load_images_from_directory(paths["test_images_dir"], supported_exts, q_thresh)
    print(f"Loaded validation={len(val_records)} (skipped={len(val_skipped)}), test={len(test_records)} (skipped={len(test_skipped)})")

    eval_records = test_records if test_records else val_records
    if not eval_records:
        raise RuntimeError(
            "No input images found in input_images/validation or input_images/test. "
            "Run scripts/fetch_indian_sample_images.py first."
        )

    governance = check_dataset_governance(val_records, test_records)
    val_annotations = load_annotations_csv(paths["validation_annotations"])
    test_annotations = load_annotations_csv(paths["test_annotations"])
    eval_annotations = test_annotations if test_records else val_annotations

    opt_records = val_records if val_records else eval_records
    preproc_df, best_preproc = run_preprocessing_comparison(
        opt_records,
        cascade=cascade,
        config=config,
        annotations_map=val_annotations if val_annotations else None,
        param_config_name="Baseline",
    )
    param_df, best_param = run_parameter_optimization(
        opt_records,
        cascade=cascade,
        config=config,
        preprocessing_method=best_preproc,
        annotations_map=val_annotations if val_annotations else None,
    )
    print(f"Selected preprocessing='{best_preproc}', parameter_config='{best_param}'")

    vis_dir = paths["outputs_dir"] / "visualizations"
    dpi = int(config["visualization"]["dpi"])

    baseline_results = []
    improved_results = []
    gallery_items = []
    showcase_saved = False
    fallback_showcase = None

    for rec in eval_records:
        b_res, b_gray, _ = run_detection_pipeline(
            rec.image_bgr,
            cascade=cascade,
            config=config,
            filename=rec.filename,
            preprocessing_method="grayscale",
            param_config_name="Baseline",
            apply_geometric_filter=False,
            apply_nms=False,
            use_multiscale_resize=False,
        )
        baseline_results.append(b_res)
        b_green = render_green_box_image(
            rec.image_bgr,
            b_res.final_detections,
            thickness=max(4, int(config["visualization"]["bbox_thickness"])),
        )
        save_image_safe(b_gray, paths["outputs_dir"] / "grayscale" / f"{rec.stem}_gray.png")
        save_image_safe(b_green, paths["outputs_dir"] / "baseline_detected" / f"{rec.stem}_baseline.png")

        i_res, _g, i_prep = run_detection_pipeline(
            rec.image_bgr,
            cascade=cascade,
            config=config,
            filename=rec.filename,
            preprocessing_method=best_preproc,
            param_config_name=best_param,
            apply_geometric_filter=True,
            apply_nms=True,
            use_multiscale_resize=True,
            quality_metrics=rec.quality,
        )
        improved_results.append(i_res)
        box_thickness = max(4, int(config["visualization"]["bbox_thickness"]))
        i_green = render_green_box_image(
            rec.image_bgr,
            i_res.final_detections,
            thickness=box_thickness,
        )
        i_blurred = render_blurred_plate_image(rec.image_bgr, i_res.final_detections)
        save_image_safe(i_prep, paths["outputs_dir"] / "preprocessed" / f"{rec.stem}_{best_preproc}.png")
        save_image_safe(i_green, paths["outputs_dir"] / "improved_detected" / f"{rec.stem}_improved.png")

        # Save per-image Original, Green-Box Detected, Blurred, and 3-Stage vertical stack
        save_image_safe(rec.image_bgr, vis_dir / f"{rec.stem}_before.png")
        save_image_safe(i_green, vis_dir / f"{rec.stem}_after.png")
        save_image_safe(i_blurred, vis_dir / f"{rec.stem}_blurred.png")
        save_three_stage_comparison(
            rec.image_bgr,
            i_res.final_detections,
            vis_dir / f"{rec.stem}_3stage.png",
            thickness=box_thickness,
            dpi=dpi,
        )

        crops = crop_license_plates(
            rec.image_bgr,
            i_res.final_detections,
            padding=config["cropping"]["padding_px"],
            output_dir=paths["outputs_dir"] / "cropped",
            stem=rec.stem,
            save_format=config["cropping"]["save_format"],
        )
        first_enh = None
        for c in crops:
            enh = enhance_license_plate(
                c["crop_bgr"],
                config=config,
                output_dir=paths["outputs_dir"] / "enhanced",
                stem=rec.stem,
                plate_id=c["plate_id"],
                save_format=config["cropping"]["save_format"],
            )
            if first_enh is None:
                first_enh = enh

        if fallback_showcase is None:
            fallback_showcase = (rec, b_green, i_prep, i_green, i_blurred, crops, first_enh)
        if not showcase_saved and crops:
            save_image_safe(rec.image_bgr, vis_dir / "sample_before_original.png")
            save_image_safe(b_green, vis_dir / "sample_before_baseline.png")
            save_image_safe(i_prep, vis_dir / "sample_after_preprocessed.png")
            save_image_safe(i_green, vis_dir / "sample_after_improved.png")
            save_image_safe(i_blurred, vis_dir / "sample_after_blurred.png")
            save_image_safe(crops[0]["crop_bgr"], vis_dir / "sample_after_cropped.png")
            if first_enh is not None:
                save_image_safe(first_enh["clahe"], vis_dir / "sample_after_enhanced.png")

            variants = generate_all_preprocessing_variants(convert_to_grayscale(rec.image_bgr), config, rec.quality)
            fig = plot_preprocessing_grid(rec, variants, output_path=vis_dir / "sample_preprocessing_grid.png", dpi=dpi)
            plt.close(fig)
            showcase_saved = True

        gallery_items.append((f"{rec.filename} ({len(i_res.final_detections)} plates)", i_green))

    if not showcase_saved and fallback_showcase is not None:
        rec, b_green, i_prep, i_green, i_blurred, _, _ = fallback_showcase
        save_image_safe(rec.image_bgr, vis_dir / "sample_before_original.png")
        save_image_safe(b_green, vis_dir / "sample_before_baseline.png")
        save_image_safe(i_prep, vis_dir / "sample_after_preprocessed.png")
        save_image_safe(i_green, vis_dir / "sample_after_improved.png")
        save_image_safe(i_blurred, vis_dir / "sample_after_blurred.png")
        variants = generate_all_preprocessing_variants(convert_to_grayscale(rec.image_bgr), config, rec.quality)
        fig = plot_preprocessing_grid(rec, variants, output_path=vis_dir / "sample_preprocessing_grid.png", dpi=dpi)
        plt.close(fig)

    gal_fig = plot_sample_results_gallery(
        gallery_items[:9],
        output_path=paths["reports_dir"] / "Sample_Results.png",
        dpi=dpi,
    )
    plt.close(gal_fig)

    iou_thresh = float(config["evaluation"]["iou_threshold"])
    baseline_summary, _ = evaluate_dataset_results(
        baseline_results, eval_annotations if eval_annotations else None, iou_thresh
    )
    improved_summary, improved_per_img_df = evaluate_dataset_results(
        improved_results, eval_annotations if eval_annotations else None, iou_thresh
    )

    summary_df = pd.DataFrame([
        {
            "pipeline": "Baseline",
            "images": baseline_summary["total_images"],
            "detected_boxes": baseline_summary["total_detected_boxes"],
            "tp": baseline_summary["tp"],
            "fp": baseline_summary["fp"],
            "fn": baseline_summary["fn"],
            "precision": baseline_summary["precision"],
            "recall": baseline_summary["recall"],
            "f1_score": baseline_summary["f1_score"],
            "mean_iou": baseline_summary["mean_iou"],
            "avg_detect_ms": baseline_summary["detection_timing"]["mean_ms"],
            "avg_total_ms": baseline_summary["total_timing"]["mean_ms"],
        },
        {
            "pipeline": "Improved",
            "images": improved_summary["total_images"],
            "detected_boxes": improved_summary["total_detected_boxes"],
            "tp": improved_summary["tp"],
            "fp": improved_summary["fp"],
            "fn": improved_summary["fn"],
            "precision": improved_summary["precision"],
            "recall": improved_summary["recall"],
            "f1_score": improved_summary["f1_score"],
            "mean_iou": improved_summary["mean_iou"],
            "avg_detect_ms": improved_summary["detection_timing"]["mean_ms"],
            "avg_total_ms": improved_summary["total_timing"]["mean_ms"],
        },
    ])

    report_payload = {
        "selected_configuration": {
            "preprocessing_method": best_preproc,
            "parameter_config": best_param,
        },
        "dataset_governance": governance,
        "baseline_summary": baseline_summary,
        "improved_summary": improved_summary,
    }
    export_evaluation_results(
        paths["evaluation_dir"],
        improved_per_img_df,
        param_df,
        preproc_df,
        summary_df,
        report_payload,
    )
    plot_analytics_suite(
        baseline_summary,
        improved_summary,
        param_df,
        preproc_df,
        improved_per_img_df,
        output_dir=vis_dir,
        dpi=dpi,
    )
    pdf_path = generate_one_page_report(PROJECT_ROOT, config)
    print(f"Pipeline complete! Generated report: {pdf_path}")


if __name__ == "__main__":
    main()
