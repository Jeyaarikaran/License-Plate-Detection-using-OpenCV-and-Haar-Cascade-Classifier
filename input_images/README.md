# Input Images & Dataset Governance Guide

## Directory Layout

- `validation/` — Images used strictly for **preprocessing comparison** and **Haar Cascade parameter optimization**.
- `test/` — Independent held-out images used strictly for **final baseline vs. improved evaluation**.
- `dataset_sources.csv` — Provenance log recording source URLs/capture notes, license/permissions, and scenario tags for every image.

## Governance Rules

1. **Zero Data Leakage:** Never place the same image (or near-identical frame) in both `validation/` and `test/`. The evaluation module automatically checks for duplicate filenames across splits.
2. **Manual Ground Truth Only:** Annotate true license plate bounding boxes `(x, y, width, height)` in `../annotations/validation_annotations.csv` and `../annotations/test_annotations.csv`. Never treat detector predictions as ground truth.
3. **Supported Formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
4. **Privacy & Responsible Use:** Use only appropriately licensed or personally captured images with permission. Do not collect owner identities or build tracking/surveillance pipelines.

## Required 20+ Evaluation Scenarios

Collect genuine vehicle and negative-control images covering at least these 20 scenarios across `validation/` and `test/`:

1. Front-view vehicle
2. Rear-view vehicle
3. Indian vehicle license plate
4. Single-line license plate
5. Double-line license plate
6. Multiple vehicles in one image
7. Passenger cars
8. Motorcycles / two-wheelers
9. Commercial vehicles (trucks, vans, buses)
10. Bright daylight
11. Low-light / dusk / night conditions
12. Uneven illumination (harsh shadows / glare)
13. Low-contrast license plate
14. Slightly rotated / angled license plate
15. Distant vehicle
16. Small license plate
17. Partially obstructed plate
18. Motion-blurred or out-of-focus image
19. Negative control: image containing no vehicles
20. Negative control: vehicle without a clearly visible plate
